"""Short-range visual landmarks for the observed porch handoff."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class FootView:
    porch: bool = False
    car_x: float | None = None
    car_close: bool = False
    pedestrian: bool = False
    vehicle_hud: bool = False
    car_saved: bool = False


class DeliveryLandmarks:
    def __init__(self):
        self.features = cv2.SIFT_create(nfeatures=1800)
        folder = Path(__file__).with_name("assets")/"delivery"
        self.unit = cv2.imread(str(folder/"speed_unit.png"), 0)
        self.views = {p.stem: self.describe(cv2.resize(cv2.imread(str(p), 0), None, fx=.5, fy=.5))
                      for p in folder.glob("*.jpg")}
        self.car = self.order = None
        self.reference_car = False

    def describe(self, image):
        points, vectors = self.features.detectAndCompute(image, None)
        return np.float32([p.pt for p in points]), vectors

    def locate(self, reference, scene):
        if reference is None or reference[1] is None or scene[1] is None or len(scene[1]) < 2:
            return None
        pairs = cv2.BFMatcher().knnMatch(reference[1], scene[1], k=2)
        good = [a for a,b in pairs if a.distance < .72*b.distance]
        if len(good) < 7:
            return None
        a = reference[0][[m.queryIdx for m in good]]
        b = scene[0][[m.trainIdx for m in good]]
        affine, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
        if affine is None or mask.sum() < 7:
            return None
        matched = b[mask.ravel().astype(bool)]
        if np.ptp(matched[:,0]) < 24 or np.ptp(matched[:,1]) < 6:
            return None
        return float(np.median(matched[:,0])), float(np.median(matched[:,1]))

    def read(self, frame, scene, hud, speed, mission):
        if self.order != mission.order_id:
            self.order, self.car = mission.order_id, None
            self.reference_car = False
        target = hud.destination
        close = target and target.leg == "recipient" and target.metres in (1, 2, 3)
        h, w = frame.shape[:2]
        cluster = frame[round(h*.898):round(h*.925), round(w*.902):round(w*.935)]
        cluster = cv2.cvtColor(cv2.resize(cluster, (64, 30)), cv2.COLOR_BGR2GRAY)
        gauge = cv2.matchTemplate(cluster, self.unit, cv2.TM_CCOEFF_NORMED).max() >= .65
        driving = bool(gauge) and speed is not None and hud.health is not None and hud.fuel is not None
        if not (close and speed == 0 or mission.foot_active):
            return FootView(vehicle_hud=driving)
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (960,540))
        gray[:100] = 0
        gray[380:, :180] = 0
        gray[380:, 760:] = 0
        points = self.describe(gray)
        porch = self.locate(self.views["porch"], points) or self.locate(self.views["porch_side"], points)
        if close and driving and not mission.foot_active and porch is not None:
            # At the verified porch, retain only the central body panel under
            # the camera. Background and porch features would identify a place.
            body = gray[273:342, 340:574]
            self.car = self.describe(body)
            self.reference_car |= self.locate(self.views["car_side"], points) is not None
        car = self.locate(self.car, points)
        # Limit the reference views to the originally identified taxi, a
        # single-car scene, and the same porch during this bounded handoff.
        other_cars = sum(o.name in ("car", "bus", "truck") for o in scene.objects)
        if mission.foot_active and self.reference_car and other_cars <= 1 and car is None:
            car = self.locate(self.views["car_roof"], points) or self.locate(self.views["car_door"], points)
        if other_cars > 1:
            car = None
        h, w = frame.shape[:2]
        person = any(o.name == "person" and .33 < (o.box[0]+o.box[2]/2)/w < .67
                     and o.box[3]/h > .19 for o in scene.objects)
        return FootView(porch is not None, car[0]/960 if car else None,
                        bool(car and car[1] > 290), person, driving,
                        self.reference_car and self.car is not None and self.car[1] is not None)

