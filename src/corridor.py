"""Short image-space paths. All dimensions are fractions of the front-camera image."""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class Corridor(StrEnum):
    CONFIRMED = "CONFIRMED"
    BLOCKED = "BLOCKED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Candidate:
    direction: int
    state: Corridor
    reason: str


def evaluate(scene, direction):
    if scene.camera_issue:
        return Candidate(direction, Corridor.UNKNOWN, scene.camera_issue)
    road = scene.drivable_area
    h, w = road.shape
    # Inspect every row including the far stopping margin. Width includes
    # lateral margin for the turn. No depth or stopping distance is inferred.
    near, far = int(.74*h), int(.38*h)
    bounded_rows = 0
    for obj in scene.objects:
        if obj.name == "traffic light":
            continue
        x, y, width, height = obj.box
        foot = (y+height)/h
        if foot < .32 or y/h > .84:
            continue
        fraction = float(np.clip((.74-foot)/.36, 0, 1))
        center = .5 + direction*.28*fraction
        margin = .08 if direction else .07
        if x/w <= center+margin and (x+width)/w >= center-margin:
            return Candidate(direction, Corridor.BLOCKED, obj.name)
    for y in range(far, near+1):
        fraction = (near-y)/max(1, near-far)
        center = .5 + direction*.28*fraction
        half = .075 - .025*fraction + abs(direction)*.015
        lo, hi = int((center-half)*w), int((center+half)*w)+1
        strip = road[y, lo:hi]
        if strip.size < 3 or np.count_nonzero(strip) < .96*strip.size:
            return Candidate(direction, Corridor.UNKNOWN, "pavement_gap_or_width")
        # Require lateral boundary evidence on both sides; a featureless
        # all-road segmentation offers no evidence of where a yard ends.
        left = road[y, :lo]
        right = road[y, hi:]
        if np.count_nonzero(left == 0) >= .02*w and np.count_nonzero(right == 0) >= .02*w:
            bounded_rows += 1
        if direction and fraction > .25 and scene.lane_lines[y, lo:hi].any():
            return Candidate(direction, Corridor.UNKNOWN, "line_crossing")
    if bounded_rows < .6*(near-far+1):
        return Candidate(direction, Corridor.UNKNOWN, "boundaries_unseen")
    return Candidate(direction, Corridor.CONFIRMED, "continuous_width_and_margin")
