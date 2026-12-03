"""Short image-space paths. All dimensions are fractions of the front-camera image."""
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_EGO_MASK


class Corridor(StrEnum):
    CONFIRMED = "CONFIRMED"
    BLOCKED = "BLOCKED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Candidate:
    direction: int
    state: Corridor
    reason: str


def hood_view_issue(road, ego_box):
    h, w = road.shape
    if ego_box is not None:
        x1, _, x2, y2 = ego_box
        if x1 < .60*w and x2 > .40*w and y2 >= .65*h:
            return "hood_view_occupied"
    # Check near pavement even when the detector misses the player's body.
    near = road[int(.57*h):int(.86*h), int(.40*w):int(.60*w)]
    if not near.size or not np.all(near.mean(axis=1) >= .75):
        return "hood_view_unconfirmed"
    return None


def third_person_rows(height, mask):
    near = int(mask[1]*height)-max(1, round(.015*height))
    return min(int(.38*height), near-max(1, round(.12*height))), near


def paired_tail_lights(frame, box, *, warm=False):
    """Match two separated red lenses, including unlit dark-red lenses at night."""
    x1, y1, x2, y2 = box
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if not crop.size:
        return False
    # Keep dim, thin lenses at sufficient resolution. Downsampling to 128px
    # erased one lens on the real rear-view DVR as the camera zoomed out.
    body = cv2.resize(crop, (256, 160), interpolation=cv2.INTER_AREA)[72:152]
    h, s, v = cv2.split(cv2.cvtColor(body, cv2.COLOR_BGR2HSV))
    b, g, r = cv2.split(body.astype(np.float32))
    red = (((h <= (15 if warm else 9)) | (h >= 170)) & (s >= 60) & (v >= 20)
           & (r > 1.30*g) & (r > 1.22*b))
    if red.mean() > .25:
        return False
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(red)[2][1:]
    lenses = [(x+w/2, y+h/2, area) for x, y, w, h, area in stats
              if 16 <= area <= 1600 and w >= 10 and w >= h and w <= 90]
    return any(lx < 134 and rx > 128 and 78 <= rx-lx <= 224
               and abs((lx+rx)/2-128) < 48 and abs(ly-ry) <= 26
               and .33 < la/ra < 3
               for lx, ly, la in lenses for rx, ry, ra in lenses)


class RearViewContinuity:
    """Briefly bridge smoke over red lenses using an already verified rear body.

    Never establishes calibration or refreshes its lease from tracking alone.
    Direct rear-lamp evidence may renew the lease after geometry is verified;
    the reference itself stays fixed until a fully confirmed pose returns.
    Raw oblique evidence invalidates the reference immediately.
    """
    def __init__(self):
        from time import monotonic
        self.clock = monotonic
        self.reference = None
        self.stamp = float("-inf")
        self.tracked = False
        self.inliers = 0
        self.orb = cv2.ORB_create(nfeatures=1200, edgeThreshold=8, fastThreshold=8)

    def update(self, frame, issue, mask, enabled=False, *, rear_confirmed=False):
        now = self.clock()
        self.tracked, self.inliers = False, 0
        if issue not in (None, "rear_lights_unconfirmed", "rear_axis_unconfirmed"):
            self.reference = None
            return issue
        if issue and (not enabled or self.reference is None or not 0 <= now-self.stamp <= 2.):
            return issue
        gray = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2GRAY)
        roi = np.zeros_like(gray)
        left, top, right, bottom = mask
        roi[int((top+.04)*540):int((bottom-.03)*540), int(left*960):int(right*960)] = 255
        points, descriptors = self.orb.detectAndCompute(gray, roi)
        if issue is None:
            self.reference = (points, descriptors) if descriptors is not None else None
            self.stamp = now
            return None
        old_points, old_descriptors = self.reference
        if descriptors is None or len(descriptors) < 2:
            return issue
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(old_descriptors, descriptors, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .75*pair[1].distance]
        if len(matches) < 20:
            return issue
        source = np.float32([old_points[m.queryIdx].pt for m in matches])
        dest = np.float32([points[m.trainIdx].pt for m in matches])
        transform, votes = cv2.estimateAffinePartial2D(source, dest, method=cv2.RANSAC,
                                                      ransacReprojThreshold=2.)
        if transform is None or votes is None:
            return issue
        valid = votes.ravel() > 0
        self.inliers = int(valid.sum())
        if self.inliers < 20 or valid.mean() < .35:
            return issue
        spread = np.ptp(source[valid], axis=0)
        scale = np.hypot(transform[0, 0], transform[1, 0])
        angle = abs(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
        if (spread[0] < 96 or spread[1] < 32 or not .95 <= scale <= 1.05
                or angle > 3 or np.max(np.abs(transform[:, 2])) > 15):
            return issue
        self.tracked = True
        if issue == "rear_axis_unconfirmed" and rear_confirmed:
            self.stamp = now
        return None


def wide_rear_visible(frame, box):
    """Corroborate a wide box using bilateral body texture and paired red lamps."""
    if frame is None:
        return False
    x1, y1, x2, y2 = box
    body = cv2.resize(frame[y1:y2, x1:x2], (64, 40), interpolation=cv2.INTER_AREA)
    patch = body[6:35, 6:-6].astype(np.float32)
    contrast = patch.std(axis=(0, 1)).mean()
    if contrast < 10 or np.abs(patch-patch[:, ::-1]).mean() > .75*contrast:
        return False
    return paired_tail_lights(frame, box)


class BodyBounds(tuple):
    """Image bounds with provenance: a paint patch is not a full silhouette."""
    def __new__(cls, coordinates, *, complete_silhouette=True):
        value = super().__new__(cls, coordinates)
        value.complete_silhouette = complete_silhouette
        return value


def rear_body_profile(frame):
    """Measure a stable dark OR light body, independently of rear orientation.

    Bright paint may join a similarly coloured kerb through a narrow bridge.
    Its axis is the median of densely occupied body rows, not the extrema of
    that entire component. Both polarities require agreement across cuts.
    Lamps/front/side evidence remains a separate mandatory camera check.
    """
    image = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
    split,_ = cv2.threshold(value[113:227,168:322],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    dark_cuts = sorted({20,25,30,40,55,70,*[max(8,min(180,round(split*g))) for g in (.9,1.,1.1)]})
    light_cuts = sorted({160,170,180,190,200,210,
                         *[int(x) for x in np.percentile(value[113:227,168:322],(65,68,71,74,77,80,83))],
                         *[max(90,min(230,round(split+d))) for d in (20,35,50,65)]})
    def overlap(a,b):
        intersection = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
        return intersection/max(1,union)
    for bright, thresholds in ((False,dark_cuts),(True,light_cuts)):
        offsets, boxes = [], []
        for threshold in thresholds:
            pixels = ((value > threshold) if bright else (value < threshold)).astype(np.uint8)
            pixels[:81] = pixels[248:] = 0
            pixels[:, :120] = pixels[:, 360:] = 0
            count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
            votes = np.bincount(labels[145:190,222:258].ravel(),minlength=count)
            votes[0] = 0
            selected = int(votes.argmax())
            x,y,width,height,area = stats[selected]
            if (votes[selected] <= 100 or not 120 < x < x+width < 360
                    or not 81 < y < y+height < 248 or not 40 < width < 190
                    or not 35 < height < 145 or area <= .35*width*height):
                continue
            axis = x+width/2
            if bright:
                rows = []
                for row in range(y,y+height):
                    xs = np.flatnonzero(labels[row] == selected)
                    if len(xs) > 30 and xs[-1]-xs[0] >= 45 and len(xs) > .5*(xs[-1]-xs[0]+1):
                        rows.append((row,int(xs[0]),int(xs[-1])))
                if len(rows) < 25:
                    continue
                rows = np.asarray(rows)
                axis = float(np.median((rows[:,1]+rows[:,2])/2))
                # Reject silhouettes whose centre drifts across the body rows.
                if np.percentile(np.abs((rows[:,1]+rows[:,2])/2-axis),75) > 8:
                    continue
            offsets.append((axis-240)/480)
            boxes.append((int(x),int(y),int(x+width),int(y+height)))
        if len(boxes) < 2:
            continue
        groups = [[i for i,b in enumerate(boxes) if overlap(anchor,b) >= .80] for anchor in boxes]
        stable = max(groups,key=len)
        if len(stable) < 2:
            continue
        axes = [offsets[i] for i in stable]
        if bright and np.ptp(axes) > .015:
            continue
        box = tuple(np.median(np.asarray([boxes[i] for i in stable]),axis=0))
        h,w = frame.shape[:2]
        return float(np.median(axes)), BodyBounds(
            (round(v*scale) for v,scale in zip(box,(w/480,h/270,w/480,h/270))),
            complete_silhouette=not bright)
    return None,None


def rear_axis_error(frame):
    return rear_body_profile(frame)[0]


def third_person_issue(road, box, mask=DEFAULT_EGO_MASK, frame=None, require_taillights=True, *, warm=False):
    h, w = road.shape
    if box:
        x1, y1, x2, y2 = box
        offset = abs((x1+x2)/2-w/2)/w
        # A visible flank already stretches the body past 2:1. Paired red
        # lenses alone also occur in this oblique rear view; require symmetry.
        wide = x2-x1 > 2.0*(y2-y1)
        if offset > .12 or (wide and not (
                offset <= .06 and y2 >= .70*h and x2-x1 <= 3*(y2-y1)
                and (not require_taillights or wide_rear_visible(frame, box)))):
            return "oblique_ego_view"
    if require_taillights and frame is not None and (not box or not wide):
        # Without a YOLO box allow for third-person camera perspective either
        # side of the configured mask while still requiring both rear lenses.
        bodies = [box] if box else [
            (int((.5+shift-width/2)*w), int(mask[1]*h),
             int((.5+shift+width/2)*w), int(mask[3]*h))
            for width in (mask[2]-mask[0]+.20, .36, .26, .18)
            for shift in (0., -.04, .04, .08)]
        if not any(paired_tail_lights(frame, body, warm=warm) for body in bodies):
            return "rear_lights_unconfirmed"
    if require_taillights and frame is not None:
        # Rear orientation is now visually confirmed (including the wide-box
        # symmetry check above). Missing pavement is a route/corridor problem,
        # not a reason to orbit the camera away from the back of the vehicle.
        # evaluate/forward_candidate still gate every motion on actual pavement.
        return None
    # Conservative fallback when no visual orientation evidence is supplied.
    far, near = third_person_rows(h, mask)
    front = road[far:near+1, int(.43*w):int(.57*w)]
    # Dark asphalt can split the centre stripe. Require a continuous parallel
    # strip above a shoulder as well as near pavement on that same side.
    left, roof, right, bottom = mask
    supported = False
    for inner, outer in ((left+.035, left-.025), (right-.035, right+.025),
                         (left-.025, left-.025), (right+.025, right+.025)):
        strip = road[far:near+1, int((inner-.025)*w):int((inner+.025)*w)]
        shoulder = road[int(roof*h):int(min(bottom, roof+.14)*h),
                        int((outer-.025)*w):int((outer+.025)*w)]
        if (strip.size and shoulder.size and np.all(strip.mean(axis=1) >= .75)
                and np.all(shoulder.mean(axis=1) >= .65)):
            supported = True
    if not supported and (not front.size or not np.all(front.mean(axis=1) >= .8)):
        return "forward_pavement_unconfirmed"
    left, roof, right, bottom = mask
    side_rows = road[int(roof*h):int(min(bottom, roof+.14)*h)]
    margin = max(1, round(.08*w))
    edges = [side_rows[:, max(0, int(left*w)-margin):int(left*w)],
             side_rows[:, int(right*w):int(right*w)+margin]]
    if not any(edge.size and edge.mean() >= .65 for edge in edges):
        return "side_pavement_unconfirmed"
    return None


def visible_road_rows(scene):
    h = scene.drivable_area.shape[0]
    if scene.camera_mode == "third_person":
        return third_person_rows(h, scene.ego_mask)
    return int(.38*h), int(.74*h)


def evaluate(scene, direction):
    candidate = _evaluate(scene, direction, False)
    if (scene.camera_mode == "third_person" and direction and candidate.reason in
            ("pavement_gap_or_width", "boundaries_unseen")):
        return _evaluate(scene, direction, True)
    return candidate


def _evaluate(scene, direction, shoulder_path):
    if scene.camera_issue:
        return Candidate(direction, Corridor.UNKNOWN, scene.camera_issue)
    road = scene.drivable_area
    h, w = road.shape
    # Inspect every row including the far stopping margin. Width includes
    # lateral margin for the turn. No depth or stopping distance is inferred.
    far, near = visible_road_rows(scene)
    if far < .22*h or near <= far:
        return Candidate(direction, Corridor.UNKNOWN, "insufficient_visible_road")
    if scene.camera_mode == "third_person":
        # A visible exit must stay connected to pavement beside the masked body.
        left, roof, right, bottom = scene.ego_mask
        apron = road[int(roof*h):int(min(bottom, .74)*h)]
        side_width = max(1, round(.06*w))
        edges = [apron[:, max(0, int(left*w)-side_width):int(left*w)],
                 apron[:, int(right*w):int(right*w)+side_width]]
        required = edges if direction == 0 else [edges[0 if direction < 0 else 1]]
        if any(not edge.size or not np.all(edge.mean(axis=1) >= .7) for edge in required):
            return Candidate(direction, Corridor.UNKNOWN, "disconnected_near_pavement")
    near_x = .5
    far_x = .5 + direction*.28
    if shoulder_path:
        near_x = (scene.ego_mask[0]-.035 if direction < 0 else scene.ego_mask[2]+.035)
        far_x = near_x+direction*.06
    bounded_rows = 0
    for obj in scene.objects:
        if obj.name == "traffic light":
            continue
        x, y, width, height = obj.box
        foot = (y+height)/h
        if direction and scene.camera_mode == "third_person":
            left, roof, right, bottom = scene.ego_mask
            side = (left-.06, left) if direction < 0 else (right, right+.06)
            if foot >= roof and y/h < bottom and x/w < side[1] and (x+width)/w > side[0]:
                return Candidate(direction, Corridor.BLOCKED, obj.name)
        if foot < min(.32, far/h) or y/h > .84:
            continue
        fraction = float(np.clip((near-foot*h)/(near-far), 0, 1))
        center = near_x + (far_x-near_x)*fraction
        margin = .08 if direction else .07
        if x/w <= center+margin and (x+width)/w >= center-margin:
            return Candidate(direction, Corridor.BLOCKED, obj.name)
    for y in range(far, near+1):
        fraction = (near-y)/max(1, near-far)
        center = near_x + (far_x-near_x)*fraction
        half = .075 - .025*fraction + abs(direction)*.015
        lo, hi = int((center-half)*w), int((center+half)*w)+1
        if lo < 0 or hi > w:
            return Candidate(direction, Corridor.UNKNOWN, 'outside_visible_road')
        strip = road[y, lo:hi]
        if strip.size < 3 or np.count_nonzero(strip) < .96*strip.size:
            return Candidate(direction, Corridor.UNKNOWN, "pavement_gap_or_width")
        # Require lateral boundary evidence on both sides; a featureless
        # all-road segmentation offers no evidence of where a yard ends.
        left = road[y, :lo]
        right = road[y, hi:]
        left_boundary = np.count_nonzero(left == 0) >= .02*w
        right_boundary = np.count_nonzero(right == 0) >= .02*w
        if (left_boundary and right_boundary) or (shoulder_path and (left_boundary or right_boundary)):
            bounded_rows += 1
        if direction and fraction > .25 and scene.lane_lines[y, lo:hi].any():
            return Candidate(direction, Corridor.UNKNOWN, "line_crossing")
    if bounded_rows < .6*(near-far+1):
        return Candidate(direction, Corridor.UNKNOWN, "boundaries_unseen")
    return Candidate(direction, Corridor.CONFIRMED, "continuous_width_and_margin")

def curved_pavement(scene, direction, reach=1.):
    """Check successive cross sections of a turn from the roof toward the horizon."""
    road = scene.drivable_area
    h, w = road.shape
    roof = scene.ego_mask[1]
    # The strips overlap, so a separated shoulder patch cannot authorize a turn.
    shoulder = scene.ego_mask[0 if direction < 0 else 2] + direction*.035
    paths = [(.5+direction*.03, .5+direction*.16)]
    if direction:
        paths.append((shoulder, shoulder+direction*.04))
    for start, end in paths:
        for i in range(5):
            fraction = reach*i/4
            x = start + (end-start)*fraction
            y = roof-.02-.08*fraction
            strip = road[int((y-.012)*h):int((y+.012)*h), int((x-.045)*w):int((x+.045)*w)]
            if not strip.size or np.any(strip.mean(axis=1) < .55):
                break
        else:
            return True
    return False


def observed_access_body(frame, fallback=DEFAULT_EGO_MASK):
    """Locate the dark roof/body core to adjust the near access search height.

    This does NOT establish rear orientation. The caller must verify it first.
    Reject components touching the search boundary (night scenery/road) and
    fall back to the configured mask when body evidence is ambiguous.
    """
    image = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    dark = (cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2] < 55).astype(np.uint8)
    dark[:81] = dark[248:] = 0
    dark[:, :120] = dark[:, 360:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    votes = np.bincount(labels[162:194, 211:269].ravel(), minlength=count)
    votes[0] = 0
    selected = int(votes.argmax())
    x, y, width, height, area = stats[selected]
    if (votes[selected] < 200 or x <= 120 or x+width >= 360 or y <= 81 or y+height >= 248
            or not 60 <= width <= 180 or not 45 <= height <= 140
            or area < .40*width*height or abs(x+width/2-240) > 40):
        return fallback
    left, _, right, bottom = fallback
    # Keep conservative full width and bottom; only move the roof to actual
    # evidence. The body narrows toward the roof rather than forming a box.
    return min(left, x/480), y/270, max(right, (x+width)/480), max(bottom, (y+height)/270)


def appearance_supported_pavement(frame, road, mask=DEFAULT_EGO_MASK):
    """Extend neutral asphalt seeds by connected colour, only for slow access.

    This is auxiliary image evidence, not a replacement semantic road mask.
    Require substantial model seeds beside the car, reject grass/bright walls,
    and keep only their connected component. Call only with verified rear view.
    """
    image = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    raw = cv2.resize(road, (480, 270), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    neutral = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 45) & (hsv[:, :, 2] < 160)
    domain = np.zeros(raw.shape, bool)
    domain[round(.36*270):round(.96*270), round(.16*480):round(.83*480)] = True
    left, top, right, bottom = mask
    domain[round(top*270):round(bottom*270), round(left*480):round(right*480)] = False
    seeds = (raw > 0) & neutral & domain
    if seeds.sum() < .008*raw.size:
        return None
    colour = np.median(lab[seeds], axis=0)
    similar = (np.abs(lab.astype(np.float32)-colour) < (35, 6, 6)).all(axis=2) & neutral
    # HUD and the ego body cannot connect separated patches.
    similar[:round(.24*270)] = False
    similar[:, :round(.16*480)] = False
    similar[:, round(.83*480):] = False
    similar[round(.96*270):] = False
    inset = .25*(right-left)
    shoulder = top+.33*(bottom-top)
    body = np.array([(left+inset, top), (right-inset, top),
                     (right, shoulder), (right, bottom),
                     (left, bottom), (left, shoulder)])
    body = np.ceil(body*np.array([480, 270])).astype(np.int32)
    # A rectangle severs real pavement beside a tapered roof at low pitch.
    # The colour test still rejects dark body pixels outside this exclusion.
    similar = similar.astype(np.uint8)
    cv2.fillPoly(similar, [body], 0)
    count, labels, _, _ = cv2.connectedComponentsWithStats(similar.astype(np.uint8))
    if count <= 1:
        return None
    votes = np.bincount(labels[seeds], minlength=count)
    votes[0] = 0
    chosen = int(votes.argmax())
    if votes[chosen] < .006*raw.size:
        return None
    supported = labels == chosen
    return cv2.resize(supported.astype(np.uint8), road.shape[::-1], interpolation=cv2.INTER_NEAREST)


def perspective_lane_tube(scene):
    """Check every row of a near lane tube, narrowing toward its vanishing end."""
    if (scene.camera_issue or scene.camera_mode != "third_person" or scene.lane is None
            or abs(scene.lane.lane_offset) > .25):
        return False
    road=scene.drivable_area
    h,w=road.shape
    roof=scene.view_roof if scene.view_roof is not None else scene.ego_mask[1]
    far=round(max(roof-.10,min(roof-.04,scene.lane.center[1]/h))*h)
    near=round((roof-.012)*h)
    if near-far < .025*h:
        return False
    for y in range(far,near+1):
        fraction=(near-y)/(near-far)
        center=(1-fraction)*.5+fraction*scene.lane.center[0]/w
        half=.04*(1-fraction)+.018*fraction
        row=road[y,int((center-half)*w):int((center+half)*w)]
        if not row.size or row.mean() < .6:
            return False
    return True


def forward_candidate(scene, direction, lookahead_m=35.):
    """Sample visible pavement above the configured body mask."""
    road = scene.drivable_area
    h, w = road.shape
    roof = scene.ego_mask[1]
    center = .5 + direction*.19
    left, right = center-.095, center+.095
    for obj in scene.objects:
        x, y, width, height = obj.box
        if (obj.name != "traffic light" and obj.distance <= lookahead_m and y/h < .82 and (y+height)/h >= roof-.12
                and x/w < right and (x+width)/w > left):
            return Candidate(direction, Corridor.BLOCKED, obj.name)
    visible = road[int((roof-.12)*h):int(roof*h), int(left*w):int(right*w)]
    if visible.size and visible.mean() >= .30:
        return Candidate(direction, Corridor.CONFIRMED, "visible_asphalt")
    if (direction == 0 and scene.access_road is not None
            and np.count_nonzero((road > 0) & (scene.access_road > 0)) >= .006*road.size):
        access_roof = (scene.access_ego_mask or scene.ego_mask)[1]
        # A low camera has a short visible road band below distant buildings.
        # Search backward from the observed roof, not from a fixed horizon.
        # Every row of the near tube must be supported; never skip a gap.
        near = max(0, int((access_roof-.012)*h))
        far = max(0, int((access_roof-.20)*h))
        strip = scene.access_road[far:near, int(.43*w):int(.57*w)]
        valid = strip.mean(axis=1) >= .85 if strip.size else np.array([], bool)
        run = 0
        for supported in valid[::-1]:
            if not supported:
                break
            run += 1
        # A nearer patch must not hide a gap with pavement visible beyond it.
        interrupted = run > 0 and np.any(valid[:max(0, len(valid)-run-1)])
        # Beyond the straight near tube, a bend may leave the centre column,
        # but the same component must still provide a vehicle-width opening
        # on EVERY row. A transverse wall/grass gap cannot become a horizon.
        opening = True
        # Align the far edge to the source mask grid rather than testing a
        # fractional first row introduced by nearest-neighbour upsampling.
        approach_far = max(0, int(np.ceil((access_roof-.10)*270)*h/270))
        approach = scene.access_road[approach_far:near,
                                     int(.28*w):int(.72*w)]
        for i, row in enumerate(approach):
            edges = np.flatnonzero(np.diff(np.r_[False, row > 0, False])).reshape(-1, 2)
            if not len(edges) or np.max(edges[:, 1]-edges[:, 0]) < (.04+.04*i/max(1, len(approach)-1))*w:
                opening = False
                break
        if run >= max(2, round(.04*h)) and not interrupted and opening:
            return Candidate(0, Corridor.CONFIRMED, "appearance_supported_asphalt")
    if direction == 0 and scene.lane and abs(scene.lane.lane_offset) <= .25:
        # The hood can hide the bottom of the rectangular search band. Check
        # overlapping slices of the lane still visible immediately above it.
        lane_x = scene.lane.center[0]/w
        for fraction in np.linspace(.5, 1., 5):
            x = .5 + fraction*(lane_x-.5)
            y = (1-fraction)*(roof-.025) + fraction*np.clip(scene.lane.center[1]/h, roof-.08, roof-.04)
            strip = road[int((y-.005)*h):int((y+.005)*h), int((x-.04)*w):int((x+.04)*w)]
            if not strip.size or np.any(strip.mean(axis=1) < .6):
                break
        else:
            return Candidate(0, Corridor.CONFIRMED, "centered_lane_asphalt")
    if direction == 0 and connected_forward_access(scene) is not None:
        return Candidate(0,Corridor.CONFIRMED,"connected_forward_access")
    if direction == 0 and perspective_lane_tube(scene):
        return Candidate(0, Corridor.CONFIRMED, "perspective_lane_asphalt")
    if direction and scene.lane and direction*scene.lane.lane_offset > 0:
        edge = scene.ego_mask[0 if direction < 0 else 2]
        lo, hi = sorted((edge, edge + direction*.08))
        shoulder = road[int(roof*h):int((roof+.21)*h), int(lo*w):int(hi*w)]
        if shoulder.size and (shoulder.mean(axis=1) >= .5).mean() >= .45:
            return Candidate(direction, Corridor.CONFIRMED, "lane_side_asphalt")
    return Candidate(direction, Corridor.UNKNOWN, "pavement_unseen")

def wide_turn_surface(scene, direction):
    """Require a paved sweep from the car into the side of the junction."""
    road = scene.drivable_area
    h, w = road.shape
    roof = scene.ego_mask[1]
    for i in range(6):
        x = .5 + direction*(.03+.067*i)
        y = roof-.02-.012*i
        patch = road[int((y-.02)*h):int((y+.02)*h), int((x-.065)*w):int((x+.065)*w)]
        if not patch.size or np.any(patch.mean(axis=1) < .85):
            return False
    return True


def parking_side_candidate(scene, direction):
    candidate = _parking_side_candidate(scene, direction)
    if (candidate.reason != "parking_path_gap" or scene.camera_issue
            or scene.access_road is None or scene.camera_mode != "third_person"):
        return candidate
    # Appearance extends only model-seeded connected asphalt. Keep the same
    # row-by-row width, object veto and reach checks; never bridge an unseen gap.
    if (np.count_nonzero((scene.drivable_area > 0) & (scene.access_road > 0))
            < .006*scene.drivable_area.size):
        return candidate
    # When no geometric road trace exists, retain the original independent
    # forward witness. A neutral courtyard patch alone cannot open a passage.
    if scene.lane is None and forward_candidate(scene, direction).state != Corridor.CONFIRMED:
        return candidate
    h, w = scene.drivable_area.shape
    roof = (scene.access_ego_mask or scene.ego_mask)[1]
    front = scene.access_road[int((roof-.025)*h):int((roof-.012)*h), int(.46*w):int(.54*w)]
    if not front.size or np.any(front.mean(axis=1) < .6):
        return candidate
    from dataclasses import replace
    combined = np.maximum(scene.drivable_area, scene.access_road)
    # Close only narrow lateral seams; never fill a missing cross-section.
    small = cv2.resize(combined, (480, 270), interpolation=cv2.INTER_NEAREST)
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8))
    combined = cv2.resize(small, combined.shape[::-1], interpolation=cv2.INTER_NEAREST)
    supported = _parking_side_candidate(replace(scene, drivable_area=combined, ego_mask=scene.access_ego_mask or scene.ego_mask), direction, reach=0.)
    if supported.state == Corridor.CONFIRMED:
        return Candidate(direction, Corridor.CONFIRMED, "appearance_supported_side_tube")
    return supported if supported.state == Corridor.BLOCKED else candidate


def _parking_side_candidate(scene, direction, reach=.06):
    fixed = _fixed_parking_side_candidate(scene, direction)
    if fixed.reason != "parking_path_gap":
        return fixed
    # Keep a continuous tube beside the body, but let its centre follow the
    # observed road instead of requiring a single image-space straight line.
    road = cv2.resize(scene.drivable_area, (480, 270), interpolation=cv2.INTER_NEAREST)
    left, roof, right, bottom = scene.ego_mask
    edge = left if direction < 0 else right
    far, near = int((roof-reach)*270), int(min(.82, bottom-.04)*270)
    if near <= far:
        return fixed
    lo, hi = ((.18, left) if direction < 0 else (right, .82))
    h, w = scene.drivable_area.shape
    for obj in scene.objects:
        x, y, width, height = obj.box
        if (obj.name != "traffic light" and y/h < bottom and (y+height)/h >= roof-.06
                and x/w < hi+.04 and (x+width)/w > lo-.04):
            return Candidate(direction, Corridor.BLOCKED, obj.name)
        if obj.name != "traffic light":
            road[max(0, int(y/h*270)):min(270, int(np.ceil((y+height)/h*270))),
                 max(0, int(x/w*480)):min(480, int(np.ceil((x+width)/w*480)))] = 0
    xs = np.arange(480)
    allowed = (xs >= lo*480) & (xs <= hi*480)
    reachable = allowed & (np.abs(xs-(edge+direction*.08)*480) <= .05*480)
    half = round(.04*480)
    for y in range(near, far-1, -1):
        fraction = (y-far)/(near-far)
        # Above the roof the path can converge toward the image centre.
        # Every cross-section still requires observed vehicle-width pavement.
        low = .08+.10*fraction if direction < 0 else lo - max(0., (roof-y/270)/.06)*.15
        high = .92-.10*fraction if direction > 0 else hi + max(0., (roof-y/270)/.06)*.15
        # Follow the same tapered body envelope used by appearance evidence.
        # A rectangular lateral limit clips real ground beside the narrowing
        # roof, especially when the car is offset or seen under perspective.
        shoulder = roof + .33*(bottom-roof)
        taper = .25*(right-left)*np.clip((shoulder-y/270)/max(.001, shoulder-roof), 0., 1.)
        if direction < 0:
            high += taper
        else:
            low -= taper
        allowed = (xs >= low*480) & (xs <= high*480)
        coverage = np.convolve(road[y].astype(float), np.ones(2*half+1)/(2*half+1), mode="same")
        # At most two source pixels lateral travel per row; no jump between
        # disconnected patches and no grace through actual missing pavement.
        reachable = (np.convolve(reachable.astype(np.uint8), np.ones(5, np.uint8), mode="same") > 0) & allowed & (coverage >= .85)
        if not reachable.any():
            return fixed
    return Candidate(direction, Corridor.CONFIRMED, "connected_side_tube")


def _fixed_parking_side_candidate(scene, direction):
    """Connected near-ground path beside the body, not a distant side patch.

    The centre above the roof can be unsegmented in a courtyard. Check a
    continuous vehicle-width strip from the adjacent near ground to the
    visible apron. Parking-bay paint does not invalidate this access path.
    """
    if scene.camera_issue or scene.camera_mode != "third_person":
        return Candidate(direction, Corridor.UNKNOWN, scene.camera_issue or "parking_view_unknown")
    road = scene.drivable_area
    h, w = road.shape
    left, roof, right, bottom = scene.ego_mask
    edge = left if direction < 0 else right
    far, near = int((roof-.06)*h), int(min(.82, bottom-.04)*h)
    if far < 0 or near <= far:
        return Candidate(direction, Corridor.UNKNOWN, "parking_path_unseen")
    for y in range(far, near+1):
        fraction = (y-far)/(near-far)
        center = edge + direction*(.04+.08*fraction)
        lo, hi = int((center-.04)*w), int((center+.04)*w)
        if lo < 0 or hi > w or hi <= lo or road[y, lo:hi].mean() < .70:
            return Candidate(direction, Corridor.UNKNOWN, "parking_path_gap")
        for obj in scene.objects:
            x, top, width, height = obj.box
            if obj.name != "traffic light" and top <= y <= top+height and x < hi and x+width > lo:
                return Candidate(direction, Corridor.BLOCKED, obj.name)
    return Candidate(direction, Corridor.CONFIRMED, "connected_parking_apron")


def orange_front_hood(frame):
    """Positive front veto for the current dark-body/orange-hood vehicle profile.

    This is not a general rear classifier: absence of orange proves nothing.
    """
    h, w = frame.shape[:2]
    patch = frame[int(.56*h):int(.76*h), int(.42*w):int(.58*w)]
    if not patch.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return bool((cv2.inRange(hsv, (10,100,70), (40,255,255)) > 0).mean() > .20)


def junction_side_candidate(scene, direction):
    """A near T-junction: ending forward asphalt and continuous cross-road.

    Use a freshly measured body roof; the configured roof can be above the
    cross-road after the chase camera zooms. No colour-only or cached ground.
    """
    if scene.camera_issue or scene.observed_body is None or scene.camera_mode != "third_person":
        return Candidate(direction,Corridor.UNKNOWN,"junction_view_unknown")
    h,w=scene.drivable_area.shape
    roof=scene.view_roof if scene.view_roof is not None else scene.observed_body[1]/h-.03
    if not .38 <= roof <= .52:
        return Candidate(direction,Corridor.UNKNOWN,"junction_roof_unknown")
    road=scene.drivable_area
    ahead=road[int((roof-.10)*h):int((roof-.03)*h),int(.43*w):int(.57*w)]
    sides=[road[int((roof+.01)*h):int((roof+.055)*h),int(lo*w):int(hi*w)]
           for lo,hi in ((.20,.36),(.65,.80))]
    if (not ahead.size or ahead.mean() > .45
            or any(not side.size or side.mean()<.80 for side in sides)):
        return Candidate(direction,Corridor.UNKNOWN,"cross_road_unconfirmed")
    from dataclasses import replace
    mask=(scene.ego_mask[0],roof,scene.ego_mask[2],scene.ego_mask[3])
    candidate=_parking_side_candidate(replace(scene,ego_mask=mask),direction,reach=0.)
    if candidate.state==Corridor.CONFIRMED:
        return Candidate(direction,Corridor.CONFIRMED,"junction_side_tube")
    return candidate


def rear_landmarks(frame):
    """Strict bilateral red lenses plus the bounded dark roof sign.

    This is auxiliary geometry for an already calibrated delivery vehicle,
    never an independent cold-start or front/back authorization.
    """
    h,w=frame.shape[:2]
    pairs=[]
    for width in (.48,.36,.26):
        for shift in (0.,-.04,.04,.08):
            x1,x2=int((.5+shift-width/2)*w),int((.5+shift+width/2)*w)
            y1,y2=int(.42*h),int(.84*h)
            crop=cv2.resize(frame[y1:y2,x1:x2],(256,160))[72:152]
            hue,sat,val=cv2.split(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV))
            b,g,r=cv2.split(crop.astype(np.float32))
            red=(((hue<=9)|(hue>=170))&(sat>=60)&(val>=20)&(r>1.3*g)&(r>1.22*b)).astype(np.uint8)
            red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))
            stats=cv2.connectedComponentsWithStats(red)[2][1:]
            lenses=[(x+ww/2,y+hh/2,a,ww) for x,y,ww,hh,a in stats
                    if 16<=a<=1600 and 10<=ww<=90 and ww>=hh]
            for lx,ly,la,lw in lenses:
                for rx,ry,ra,rw in lenses:
                    span=(rx-lx)/256*(x2-x1)/w
                    if (lx<134 and rx>128 and .14<=span<=.28 and abs(ly-ry)<=4
                            and .65<la/ra<1.6 and .65<lw/rw<1.6):
                        pairs.append(((x1+(lx+rx)/512*(x2-x1))/w,
                                      (y1+(72+(ly+ry)/2)/160*(y2-y1))/h,span))
    if not pairs:
        return None
    pose=np.median(pairs,axis=0)
    sign=delivery_roof(frame)
    if sign is None or abs(sign[0]+.5-pose[0])>=.06 or not .08<pose[1]-sign[1]<.30:
        return None
    return tuple(float(v) for v in pose), sign[0], sign[1]


@lru_cache(maxsize=1)
def roof_template():
    return cv2.imread(str(Path(__file__).with_name("assets")/"delivery"/"roof_sign.png"),0)


def matched_roof(frame):
    # Normalized contrast survives exhaust/exposure changes that move black
    # pixels above V=55. Matching the sign does not establish front/back.
    image=cv2.cvtColor(cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    region=image[190:290,360:600]
    template=roof_template()
    if template is None:
        return None
    best=None
    for scale in (.85,1.,1.15,1.30):
        sample=cv2.resize(template,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(region,sample,cv2.TM_CCOEFF_NORMED))
        if best is None or score>best[0]:
            best=(score,(360+x+sample.shape[1]/2)/960-.5,(190+y+2*scale)/540)
    return (float(best[1]),float(best[2])) if best[0]>=.85 and abs(best[1])<=.06 else None


def delivery_roof(frame):
    """Measure the bounded roof sign; this alone NEVER confirms orientation."""
    matched=matched_roof(frame)
    if matched is not None:
        return matched
    image=cv2.resize(frame,(480,270),interpolation=cv2.INTER_AREA)
    value=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,2]
    dark=(value<55).astype(np.uint8)
    dark[:95]=dark[155:]=0
    dark[:,:160]=dark[:,330:]=0
    signs=[]
    _,labels,stats,_=cv2.connectedComponentsWithStats(dark)
    for label,(x,y,ww,hh,area) in enumerate(stats[1:],1):
        if (160<x<x+ww<330 and 95<y<y+hh<155 and 25<ww<100 and 4<hh<25
                and 2<ww/hh<6 and area>.5*ww*hh and abs(x+ww/2-240)<29):
            dense=(labels[y:y+hh,x:x+ww]==label).sum(axis=1)>=.6*ww
            starts=[i for i in range(max(0,len(dense)-2)) if dense[i:i+3].all()]
            if starts:
                signs.append((x,y+starts[0],ww,hh-starts[0]))
    if not signs:
        return None
    x,y,ww,hh=min(signs,key=lambda box:abs(box[0]+box[2]/2-240))
    return float((x+ww/2)/480-.5),float(y/270)


def connected_forward_access(scene):
    """Trace current model-seeded asphalt above the observed vehicle roof.

    Search only the small roof occlusion margin for a start, then require
    every cross-section; stop at the first gap, never jump between islands.
    """
    if (scene.camera_issue or scene.access_road is None or scene.view_roof is None
            or not .38<=scene.view_roof<=.52
            or np.count_nonzero((scene.drivable_area>0)&(scene.access_road>0))<.006*scene.drivable_area.size):
        return None
    road=cv2.resize(np.maximum(scene.drivable_area,scene.access_road),(480,270),interpolation=cv2.INTER_NEAREST)
    nearest=round((scene.view_roof-.012)*270)
    far=round((scene.view_roof-.120)*270)
    xs=np.arange(480)
    shifts=np.arange(-2,3)
    for near in range(nearest,nearest-7,-1):
        costs=np.full(480,np.inf)
        costs[230:251]=(xs[230:251]-240.)**2
        parents=[]
        for y in range(near,far-1,-1):
            half=round(max(.010,.035-.0025*(near-y))*480)
            coverage=np.convolve(road[y].astype(float),np.ones(2*half+1)/(2*half+1),mode="same")
            valid=(coverage>=.85)&(xs>=.32*480)&(xs<=.68*480)
            alternatives=np.stack([np.roll(costs,int(shift))+shift**2 for shift in shifts])
            choice=np.argmin(alternatives,axis=0)
            new=alternatives[choice,xs]+.05*(xs-240)**2
            new[~valid]=np.inf
            if not np.isfinite(new).any():
                break
            parents.append(xs-shifts[choice])
            costs=new
        if len(parents)<8:
            continue
        x=int(np.argmin(costs))
        path=[]
        for j in range(len(parents)-1,-1,-1):
            path.append((x,near-j))
            x=int(parents[j][x])
        return tuple(reversed(path))
    return None


def short_forward_ground(scene):
    """Short near-ground witness at a crest, not a long clear-road claim."""
    if (scene.camera_issue or scene.view_roof is None or not .38<=scene.view_roof<=.52
            or scene.camera_mode!="third_person"):
        return False
    road=scene.drivable_area
    if scene.access_road is not None:
        road=np.maximum(road,scene.access_road)
    h,w=road.shape
    roof=scene.view_roof
    ahead=road[int((roof-.012)*h):int((roof-.004)*h),int(.46*w):int(.54*w)]
    if not ahead.size or np.any(ahead.mean(axis=1)<.80):
        return False
    for lo,hi in ((.28,.36),(.66,.74)):
        side=road[int((roof+.04)*h):int((roof+.17)*h),int(lo*w):int(hi*w)]
        if not side.size or np.any(side.mean(axis=1)<.65):
            return False
    return True
