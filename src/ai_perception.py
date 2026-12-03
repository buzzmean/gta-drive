import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass, replace
from math import atan2, radians, tan
from pathlib import Path
from time import perf_counter
import warnings

import cv2
import numpy as np
import onnxruntime as ort

from .corridor import (hood_view_issue, third_person_issue, rear_body_profile, appearance_supported_pavement,
                      observed_access_body, parking_side_candidate, Corridor, RearViewContinuity, orange_front_hood, perspective_lane_tube, rear_landmarks, BodyBounds, delivery_roof)
from .config import DEFAULT_EGO_MASK
from .road_surface import surface_tensor, surface_mask, refine_road


CLASSES = {0: ("person", 1.7), 2: ("car", 1.5), 3: ("motorcycle", 1.2),
           5: ("bus", 3.2), 7: ("truck", 3.1), 9: ("traffic light", 0.9)}


def create_preview_window(window_name):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowW.restype = wintypes.HWND
        user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        hwnd = user32.FindWindowW(None, window_name)
        if hwnd:
            user32.SetWindowDisplayAffinity(hwnd, 0x00000011)  # WDA_EXCLUDEFROMCAPTURE
    except (AttributeError, OSError):
        pass


def blob(frame, size):
    return cv2.dnn.blobFromImage(frame, 1 / 255, size, swapRB=True)


def letterbox(frame, side=640):
    h, w = frame.shape[:2]
    scale = side / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (side - nw) // 2, (side - nh) // 2
    canvas = np.full((side, side, 3), 114, np.uint8)
    canvas[y:y+nh, x:x+nw] = cv2.resize(frame, (nw, nh))
    return blob(canvas, (side, side)), (nw / w, nh / h, x, y)


def mask(scores, size, *, road=False):
    if scores.ndim != 4 or scores.shape[:2] != (1, 2):
        raise ValueError(f"Unexpected segmentation shape {scores.shape}")
    if road:
        # For two logits, softmax(foreground) >= .25 iff their difference
        # is at least log(.25/.75). This avoids exponentiating a full frame.
        foreground = scores[0, 1] - scores[0, 0] >= np.float32(np.log(.25 / .75))
    else:
        foreground = scores[0, 1] > scores[0, 0]
    labels = foreground.astype(np.uint8)
    return cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)


@dataclass(frozen=True)
class Lane:
    center: tuple
    lane_offset: float  # target point relative to image centre; right is positive
    lane_heading: float  # radians, right is positive


def lane_geometry(road, lines, ego_box=None, *, bridge_ego=True):
    h, w = road.shape
    anchor = w // 2
    points = []
    ex1, ey1, ex2, ey2 = ego_box or (int(.28*w), int(.45*h), int(.72*w), int(.95*h))
    margin = max(2, round(.02*w))
    support = max(2, round(.01*w))
    for y in np.unique(np.linspace(int(.28*h), int(.78*h), 41, dtype=int))[::-1]:
        row = road[y].astype(bool)
        obscured = bridge_ego and ey1 <= y < ey2
        if obscured:
            left_pixels = np.flatnonzero(row[max(0, ex1-margin):ex1])
            right_pixels = np.flatnonzero(row[ex2:ex2+margin])
            if left_pixels.size >= support and right_pixels.size >= support:
                # Connect only the gap supported by road on both sides of the car.
                start = max(0, ex1-margin) + left_pixels[-1]
                row[start:ex2+right_pixels[0]] = True
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        spans = [(l, r) for l, r in edges.reshape(-1, 2)
                 if r-l >= max(2, .04*w) and l-.12*w <= anchor <= r+.12*w
                 and not (ego_box is not None and obscured and ex1 <= l and r <= ex2)]
        if not spans:
            continue
        l, r = min(spans, key=lambda span: abs(np.clip(anchor, *span) - anchor))
        marks = np.flatnonzero(lines[y, l:r]) + l
        if ego_box is not None and obscured:
            marks = marks[(marks < ex1) | (marks >= ex2)]
        left = marks[marks < anchor - 0.025*w]
        right = marks[marks > anchor + 0.025*w]
        if left.size or right.size:
            l = left[-1] if left.size else l
            r = right[0] if right.size else r-1
            anchor = int((l+r)//2)
        else:
            anchor = round(l + .65 * (r-1-l))
        points.append((anchor, y))
    if len(points) < 2 or points[0][1] - points[-1][1] < max(1, .045*h):
        return None
    near, far = points[0], points[-1]
    return Lane(far, (far[0]-w/2)/(w/2), atan2(far[0]-near[0], near[1]-far[1]))


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    box: tuple
    distance: float


def is_ego_vehicle(name, x1, y1, x2, y2, w, h):
    if name in ("person", "traffic light"):
        return False
    center_x = float(x1 + x2) / (2 * w)
    if .28 <= center_x <= .72 and float(y2) / h >= .58 and float(x2 - x1) / w >= .16:
        return True

    # A wide, off-center box can still cover most of the player's vehicle.
    left, right = .28 * w, .72 * w
    top, bottom = .45 * h, .95 * h
    overlap_w = max(0, min(x2, right) - max(x1, left))
    overlap_h = max(0, min(y2, bottom) - max(y1, top))
    return overlap_w * overlap_h >= .50 * (right - left) * (bottom - top)


def exclude_observed_body(objects, body):
    """Handle speed-dependent camera zoom without enlarging the fixed ego ROI.

    Call only after independent rear/axis confirmation. A smaller distant car
    above the measured body, pedestrians and traffic signals remain hazards.
    """
    if body is None:
        return objects
    left,top,right,bottom = body
    width,height = right-left,bottom-top
    def own(obj):
        if obj.name in ("person","traffic light"):
            return False
        x,y,w,h = obj.box
        overlap = max(0,min(x+w,right)-max(x,left))*max(0,min(y+h,bottom)-max(y,top))
        return (overlap >= .80*w*h and w*h >= .35*width*height
                and abs(x+w/2-(left+right)/2) <= .15*width
                and abs(y+h-bottom) <= .15*height)
    return [obj for obj in objects if not own(obj)]


def _decode_objects(raw, transform, size, fov, exclude_ego=True, ego_mask=None):
    w, h = size
    sx, sy, px, py = transform
    if raw.ndim != 3 or raw.shape[:2] != (1, 84):
        raise ValueError(f"Unexpected YOLO shape {raw.shape}")
    rows = raw[0].T
    ids = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + ids]
    focal = 0.5 * w / tan(radians(fov / 2))
    found = []
    ego_box, ego_score = None, 0.
    for label, (name, height) in CLASSES.items():
        boxes, confidences = [], []
        for row, score in zip(rows[(ids == label) & (scores > .35)], scores[(ids == label) & (scores > .35)]):
            cx, cy, bw, bh = row[:4]
            x1, x2 = np.clip((np.array([cx-bw/2, cx+bw/2])-px)/sx, 0, w)
            y1, y2 = np.clip((np.array([cy-bh/2, cy+bh/2])-py)/sy, 0, h)
            if x2-x1 >= 1 and y2-y1 >= 1:
                if is_ego_vehicle(name, x1, y1, x2, y2, w, h):
                    if score > ego_score:
                        ego_box = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
                        ego_score = score
                    if exclude_ego:
                        if ego_mask is None:
                            continue
                        left, top, right, bottom = ego_mask
                        overlap = (max(0, min(x2, right*w)-max(x1, left*w))
                                   * max(0, min(y2, bottom*h)-max(y1, top*h)))
                        large_centered_body = ((x2-x1) >= .30*w and (y2-y1) >= .22*h
                                               and abs((x1+x2)/2-w/2) <= .15*w and y2 >= .65*h)
                        if overlap >= (.55 if large_centered_body else .80)*(x2-x1)*(y2-y1):
                            continue
                boxes.append([int(x1), int(y1), int(x2-x1), int(y2-y1)])
                confidences.append(float(score))
        for i in np.asarray(cv2.dnn.NMSBoxes(boxes, confidences, .35, .45)).flatten():
            box = tuple(boxes[i])
            found.append(Detection(name, confidences[i], box, focal*height/box[3]))
    return found, ego_box


def detections(raw, transform, size, fov=75):
    objects, _ = _decode_objects(raw, transform, size, fov)
    return objects


class Model:
    def __init__(self, path, cpu):
        self.path = str(path)
        self.options = ort.SessionOptions()
        self.options.enable_mem_pattern = False
        self.options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.options.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if not cpu and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        try:
            self.open(providers)
        except Exception as exc:
            if len(providers) == 1:
                raise
            warnings.warn(f"DirectML initialization: {exc}")
            self.open(["CPUExecutionProvider"])

    def open(self, providers):
        self.session = ort.InferenceSession(self.path, self.options, providers=providers)
        self.input = self.session.get_inputs()[0].name

    @property
    def provider(self):
        return "DirectML" if "DmlExecutionProvider" in self.session.get_providers() else "CPU"

    def run(self, tensor, outputs=None):
        try:
            return self.session.run(outputs, {self.input: tensor})
        except Exception as exc:
            if self.provider == "CPU":
                raise
            warnings.warn(f"DirectML inference: {exc}")
            self.open(["CPUExecutionProvider"])
            return self.session.run(outputs, {self.input: tensor})


@dataclass
class Scene:
    drivable_area: np.ndarray
    lane_lines: np.ndarray
    lane: Lane | None
    objects: list
    provider: str
    milliseconds: float
    visual_motion: float | None = None
    camera_issue: str | None = None
    ego_box: tuple | None = None
    ego_tracked: bool = False
    camera_mode: str = "third_person"
    ego_mask: tuple = DEFAULT_EGO_MASK
    rear_grass: tuple[bool, bool] = (False, False)
    access_road: np.ndarray | None = None
    access_ego_mask: tuple | None = None
    camera_raw_issue: str | None = None
    rear_view_tracked: bool = False
    rear_tracking_inliers: int = 0
    camera_axis_error: float | None = None
    refined_road_ratio: float = 0.
    rear_lamps_confirmed: bool = False
    camera_body_aspect: float | None = None
    rear_orientation_held: bool = False
    rear_orientation_verified: bool = False
    camera_axis_locked: bool = False
    lane_geometry_held: bool = False
    observed_body: tuple | None = None
    view_roof: float | None = None
    camera_axis_source: str = "body"
    camera_box_corrected: bool = False
    forward_access_road: np.ndarray | None = None

    @property
    def camera_misaligned(self):
        return self.camera_issue is not None

    @property
    def camera_near_axis(self):
        """Only a cue to slow the search; never evidence that driving is safe."""
        if self.camera_axis_error is not None:
            return abs(self.camera_axis_error) <= .06
        if self.ego_box is None:
            return False
        x1, y1, x2, y2 = self.ego_box
        w = self.drivable_area.shape[1]
        return bool(abs((x1+x2)/2-w/2) <= .08*w
                    and .6 <= (x2-x1)/max(1, y2-y1) <= 1.8)


class Perception:
    surface = None
    axial_profile = None
    axial_tolerance = .025
    axial_release_tolerance = .035
    max_body_aspect = 1.65
    allow_rear_tracking = False
    auto_align = False
    require_taillights = False
    camera_mode = "third_person"
    ego_mask = DEFAULT_EGO_MASK

    def __init__(self, directory, cpu=False, fov=75, surface=False, warmup=False):
        self.segment = Model(Path(directory) / "twinlitenet.onnx", cpu)
        self.detect = Model(Path(directory) / "yolov8n.onnx", cpu)
        self.surface = Model(Path(directory) / "segformer_b0_cityscapes.onnx", cpu) if surface else None
        if warmup:
            self.warm_up()
        self.previous_view = None
        self.rear_view = RearViewContinuity()
        self.rear_orientation_verified = False
        self.rear_axis_locked = False
        self.rear_landmark_reference = None
        self.previous_lane = None
        self.previous_lane_stamp = float("-inf")
        self.fov = fov

    def warm_up(self):
        # DirectML compiles kernels lazily. Do this before creating Control /
        # announcing Pause, never on the first ACTIVE frame's input lease.
        self.segment.run(np.zeros((1,3,360,640),np.float32),["da","ll"])
        self.detect.run(np.zeros((1,3,640,640),np.float32))
        if self.surface is not None:
            self.surface.run(np.zeros((1,3,288,512),np.float32))

    def analyze(self, frame):
        size = frame.shape[1::-1]
        seg = blob(frame, (640, 360))
        det, transform = letterbox(frame)
        start = perf_counter()
        da, ll = self.segment.run(seg, ["da", "ll"])
        raw, = self.detect.run(det)
        ms = 1000 * (perf_counter()-start)
        road, lines = mask(da, size, road=True), mask(ll, size)
        hood = self.camera_mode == "hood"
        objects, ego_box = _decode_objects(raw, transform, size, self.fov, exclude_ego=not hood, ego_mask=self.ego_mask)
        provider = "/".join(dict.fromkeys((self.segment.provider, self.detect.provider)))
        # Sparse optical flow on forward scenery; ignore sky, HUD and ego body.
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, 108))[32:63].copy()
        motion = None
        if self.previous_view is not None:
            points = cv2.goodFeaturesToTrack(self.previous_view, 60, .02, 4)
            if points is not None and len(points) >= 8:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous_view, gray, points, None)
                valid = status.ravel().astype(bool)
                if valid.sum() >= 8:
                    motion = float(np.median(np.linalg.norm((moved-points)[valid, 0], axis=1)))
        self.previous_view = gray
        if hood:
            return Scene(road, lines, lane_geometry(road, lines, bridge_ego=False), objects,
                         provider, ms, motion, hood_view_issue(road, ego_box), ego_box,
                         camera_mode="hood")
        w, h = size
        left, top, right, bottom = self.ego_mask
        body = int(left*w), int(top*h), int(right*w), int(bottom*h)
        # Third-person view exposes a short patch immediately behind each rear wheel.
        # Grass can be traversed during a short retreat from a wall.
        ground = []
        for lo, hi in ((.34, .54), (.46, .66)):
            patch = frame[int(bottom*h):int(min(.98, bottom+.12)*h), int(lo*w):int(hi*w)]
            if not patch.size:
                ground.append(False)
                continue
            hsv = cv2.cvtColor(cv2.resize(patch, (32, 16)), cv2.COLOR_BGR2HSV)
            grass = cv2.inRange(hsv, (25, 45, 28), (85, 255, 220))
            ground.append(bool(np.all((grass > 0).mean(axis=1) >= .55)))
        axis, observed_body = (rear_body_profile(frame) if self.auto_align and self.axial_profile == "dark_body" else (None,None))
        issue = third_person_issue(road, ego_box, self.ego_mask, frame,
                                   self.require_taillights, warm=self.allow_rear_tracking) if self.auto_align else None
        box_corrected=False
        roof_geometry=delivery_roof(frame) if self.auto_align else None
        if (issue=="oblique_ego_view" and self.allow_rear_tracking and self.rear_orientation_verified
                and ego_box is not None and axis is not None and abs(axis)<=.015
                and roof_geometry is not None and abs(roof_geometry[0])<=self.axial_tolerance):
            x1,y1,x2,y2=ego_box
            roof_y=round(roof_geometry[1]*h)
            if x1<(.5+roof_geometry[0])*w<x2 and 0<y1-roof_y<=.04*h:
                # YOLO can clip the roof and turn a normal rear box into >2:1.
                # Expand CAMERA geometry only; objects keep their original boxes.
                corrected=third_person_issue(road,(x1,roof_y,x2,y2),self.ego_mask,frame,
                                             self.require_taillights,warm=self.allow_rear_tracking)
                if corrected in (None,"rear_lights_unconfirmed"):
                    issue=corrected
                    box_corrected=True
        # Positive front evidence vetoes orientation memory for this vehicle profile.
        if (self.auto_align and self.axial_profile == "dark_body"
                and issue in (None, "rear_lights_unconfirmed") and orange_front_hood(frame)):
            issue = "front_ego_view"
        rear_confirmed = bool(self.auto_align and self.require_taillights and issue is None)
        axis_source="body"
        if not self.allow_rear_tracking:
            self.rear_landmark_reference=None
        landmarks=rear_landmarks(frame) if self.auto_align and self.axial_profile=="dark_body" else None
        if (rear_confirmed and axis is not None and abs(axis)<=self.axial_tolerance
                and landmarks is not None):
            self.rear_landmark_reference=landmarks[0]
        if (self.allow_rear_tracking and self.rear_orientation_verified
                and issue in (None,"rear_lights_unconfirmed") and landmarks is not None
                and self.rear_landmark_reference is not None
                and axis is None):
            pose,roof_axis,roof=landmarks
            old=self.rear_landmark_reference
            if (abs(pose[0]-old[0])<=.035 and abs(pose[1]-old[1])<=.12
                    and .70<=pose[2]/old[2]<=1.4 and abs(roof_axis)<=self.axial_tolerance):
                axis=roof_axis
                bounds=(round((pose[0]-pose[2]/2-.04)*w),round(roof*h),
                        round((pose[0]+pose[2]/2+.04)*w),round(min(.95,pose[1]+.10)*h))
                observed_body=BodyBounds(bounds,complete_silhouette=False)
                observed_body.view_roof=roof
                axis_source="rear_landmarks"
        aspect = ((observed_body[2]-observed_body[0])/max(1,observed_body[3]-observed_body[1])
                  if observed_body is not None and getattr(observed_body,"complete_silhouette",True) else None)
        front = road[int((top-.12)*h):int(top*h), int(.405*w):int(.595*w)]
        low_pitch = bool(aspect is not None and aspect > self.max_body_aspect
                         and front.size and front.mean() < .15)
        if issue is None and self.axial_profile == "dark_body":
            if axis is None:
                issue = "rear_axis_unconfirmed"
            elif abs(axis) > self.axial_tolerance:
                issue = "rear_axis_left" if axis > 0 else "rear_axis_right"
            elif low_pitch:
                issue = "camera_pitch_low"
        raw_issue = issue
        if not self.allow_rear_tracking:
            self.rear_orientation_verified = self.rear_axis_locked = False
        centered = axis is not None and abs(axis) <= self.axial_tolerance
        # An offset is not evidence that the rear became the front. Keep the
        # hemisphere separate from the operational axis, which has hysteresis.
        positive_rejection = issue not in (None, "rear_lights_unconfirmed", "rear_axis_unconfirmed",
                                           "camera_pitch_low", "rear_axis_left", "rear_axis_right")
        if positive_rejection:
            self.rear_orientation_verified = self.rear_axis_locked = False
            self.rear_landmark_reference = None
        if rear_confirmed and centered and not positive_rejection:
            self.rear_orientation_verified = True
        if centered and self.rear_orientation_verified:
            self.rear_axis_locked = True
        elif axis is not None and abs(axis) > self.axial_release_tolerance:
            self.rear_axis_locked = False
        axis_allowed = bool(centered or (self.allow_rear_tracking and self.rear_orientation_verified
                                         and self.rear_axis_locked and axis is not None
                                         and abs(axis) <= self.axial_release_tolerance))
        if axis_allowed and issue in ("rear_axis_left", "rear_axis_right"):
            issue = "camera_pitch_low" if low_pitch else None
        held = bool(self.allow_rear_tracking and self.rear_orientation_verified and axis_allowed
                    and issue == "rear_lights_unconfirmed")
        # Missing lamp colour is not a camera rotation. A held orientation still
        # requires a measured body and all normal road / obstacle checks below.
        if held:
            issue = "camera_pitch_low" if low_pitch else None
            self.rear_view.tracked = False
            self.rear_view.inliers = 0
        if self.auto_align and self.require_taillights and not held:
            issue = self.rear_view.update(frame, issue, self.ego_mask, self.allow_rear_tracking,
                                          rear_confirmed=rear_confirmed)
        if issue is None and self.axial_profile == "dark_body":
            # Tracking smoke over the lamps cannot waive the axial check.
            if axis is None and not self.rear_view.tracked:
                issue = "rear_axis_unconfirmed"
            elif axis is not None and not axis_allowed:
                issue = "rear_axis_left" if axis > 0 else "rear_axis_right"
            if issue is None:
                objects = exclude_observed_body(objects, observed_body)
                if low_pitch:
                    issue = "camera_pitch_low"
                    self.rear_view.reference = None
        if issue == "camera_pitch_low" and rear_confirmed:
            objects = exclude_observed_body(objects, observed_body)
        refined_ratio = 0.
        if self.surface is not None and issue is None:
            front = road[int((top-.12)*h):int(top*h), int(.405*w):int(.595*w)]
            if front.size and front.mean() < .30:
                semantic, = self.surface.run(surface_tensor(frame))
                road, refined_ratio = refine_road(frame, road, surface_mask(semantic), self.ego_mask, lines)
                provider = "/".join(dict.fromkeys((self.segment.provider,self.detect.provider,self.surface.provider)))
                ms = 1000*(perf_counter()-start)
        scene = Scene(road, lines, lane_geometry(road, lines, body), objects, provider, ms,
                      motion, issue, ego_box, ego_mask=self.ego_mask, rear_grass=tuple(ground))
        if observed_body is not None and not getattr(observed_body,"complete_silhouette",True):
            scene.view_roof = getattr(observed_body,"view_roof",observed_body[1]/h-.03)
        roof_measurement=delivery_roof(frame) if self.auto_align else None
        if roof_measurement is not None and self.rear_orientation_verified and not issue:
            scene.view_roof=roof_measurement[1]
        # A segmentation island must not replace the established lane for one
        # frame. Reuse its target only if this CURRENT road mask confirms every
        # row of the perspective tube, in the same active camera epoch.
        now = self.rear_view.clock() if self.auto_align else perf_counter()
        if not self.allow_rear_tracking:
            self.previous_lane = None
        if (self.allow_rear_tracking and self.previous_lane is not None
                and 0 <= now-self.previous_lane_stamp <= .6
                and not perspective_lane_tube(scene)
                and perspective_lane_tube(replace(scene,lane=self.previous_lane))):
            scene.lane = self.previous_lane
            scene.lane_geometry_held = True
        if not scene.camera_issue and perspective_lane_tube(scene):
            self.previous_lane = scene.lane
            self.previous_lane_stamp = now
        scene.observed_body = observed_body
        scene.camera_axis_source = axis_source
        scene.camera_box_corrected = box_corrected
        scene.camera_raw_issue = raw_issue
        scene.camera_axis_error = axis
        scene.refined_road_ratio = refined_ratio
        scene.rear_lamps_confirmed = rear_confirmed
        scene.camera_body_aspect = aspect
        scene.rear_orientation_held = held
        scene.rear_orientation_verified = self.rear_orientation_verified
        scene.camera_axis_locked = self.rear_axis_locked
        if self.auto_align and self.require_taillights:
            scene.rear_view_tracked = self.rear_view.tracked
            scene.rear_tracking_inliers = self.rear_view.inliers
        if self.auto_align and self.require_taillights and issue is None:
            front = road[int((top-.12)*h):int(top*h), int(.405*w):int(.595*w)]
            # Preserve established connected model paths before considering
            # appearance evidence. This fallback must not override a side exit.
            model_path = any(parking_side_candidate(scene, d).state == Corridor.CONFIRMED
                             for d in (-1, 1))
            if front.size and front.mean() < .30 and not model_path:
                scene.access_ego_mask = observed_access_body(frame, self.ego_mask)
                if scene.view_roof is not None and .38<=scene.view_roof<=.52:
                    scene.access_ego_mask=(self.ego_mask[0],scene.view_roof,self.ego_mask[2],self.ego_mask[3])
                scene.access_road = appearance_supported_pavement(frame, road, scene.access_ego_mask)
            elif (front.size and front.mean()<.30 and self.allow_rear_tracking
                  and scene.view_roof is not None and .38<=scene.view_roof<=.52):
                # Retain this alternative for the planner. A side-model path
                # must not suppress forward evidence on an acquired straight.
                access_mask=(self.ego_mask[0],scene.view_roof,self.ego_mask[2],self.ego_mask[3])
                scene.forward_access_road=appearance_supported_pavement(frame,road,access_mask)
        return scene


def overlay(frame, scene, status=""):
    out = frame.copy()
    road = scene.drivable_area.astype(bool)
    out[road] = out[road]*.65 + np.array([0, 255, 0])*.35
    out[scene.lane_lines.astype(bool)] = (0, 230, 255)
    text = f"{scene.provider}  {scene.milliseconds:.1f} ms"
    if scene.lane:
        h, w = frame.shape[:2]
        cv2.arrowedLine(out, (w//2, int(.9*h)), scene.lane.center, (255, 160, 0), 3)
    else:
        text += "   lane unavailable"
    for obj in scene.objects:
        x, y, w, h = obj.box
        cv2.rectangle(out, (x, y), (x+w, y+h), (255, 110, 30), 2)
        cv2.putText(out, f"{obj.name} ~{obj.distance:.0f}m", (x, max(15, y-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    rows = [text, status] if status else [text]
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = max(cv2.getTextSize(row, font, .7, 2)[0][0] for row in rows)
    panel = out[:len(rows)*27+9, :width+20]
    cv2.addWeighted(panel, .28, panel, 0, 8, dst=panel)
    for i, row in enumerate(rows):
        cv2.putText(out, row, (10, 27+i*27), font, .7, (255,255,255), 2, cv2.LINE_AA)
    return out
