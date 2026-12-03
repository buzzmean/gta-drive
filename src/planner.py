from dataclasses import dataclass

import cv2
import numpy as np

from .corridor import Corridor, evaluate, forward_candidate, visible_road_rows
from .control import STEER_DEAD_ZONE


def red_signal(frame, box):
    x, y, w, h = box
    hue, saturation, value = cv2.split(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV))
    bright = (saturation >= 110) & (value >= 150)
    red = bright & ((hue <= 10) | (hue >= 170))
    green = bright & (hue >= 36) & (hue <= 90)
    count = np.count_nonzero(red)
    return count >= max(3, .025*w*h) and count > 2*np.count_nonzero(green)


def plan(scene, cruise, match, speed, frame=None):
    lane = scene.lane
    steer = lane.lane_offset + .7*lane.lane_heading if lane else 0.
    if match and not match.finishing and match.index is not None:
        steer += .6*match.steering
    if lane and abs(lane.lane_offset) < STEER_DEAD_ZONE:
        steer = 0.
    steer = float(np.clip(steer, -1, 1)) if lane else 0.
    if match and match.finishing:
        return 0., steer, "route_finish"
    if match and match.index is None:
        return 0., steer, "route_lost"
    if cruise == 0:
        return 0., steer, "target_zero"
    w = scene.drivable_area.shape[1]
    center = lane.center[0] if lane else w/2
    excess = max(0., abs(lane.lane_offset) - .20) if lane else 0.
    target = cruise / (1 + excess)
    reason = "follow_lane"
    for obj in scene.objects:
        x, _, bw, _ = obj.box
        if obj.name == "traffic light":
            if (frame is not None and obj.distance <= 35 and abs(x+bw/2-center) <= .30*w
                    and red_signal(frame, obj.box)):
                return 0., steer, "red_light"
            continue
        if x < center+.09*w and x+bw > center-.09*w:
            limit = max(0., (obj.distance-5)*2)
            if speed == 0 or limit == 0:
                return 0., steer, "obstacle_stop"
            if limit < target:
                target, reason = limit, "obstacle_limit"
    if lane is None:
        return 0., 0., "lane_lost"
    path = evaluate(scene, int(np.sign(steer)) if abs(steer) > .35 else 0)
    if path.state != Corridor.CONFIRMED:
        return 0., 0., path.reason
    return target, steer, reason


@dataclass(frozen=True)
class Motion:
    target: float = 0.
    steer: float = 0.
    reason: str = "mission_stop"
    clear_corridor: bool = False
    reverse_until: float = 0.
    action: str | None = None


class TaxiPlanner:
    def __init__(self, config):
        self.auto_align = config["camera"]["auto_align"]
        self.d = config["driving"]
        self.reset()

    def reset(self):
        self.choice = self.pending = None
        self.confirmations = 0
        self.failed = set()
        self.stall_since = self.progress_since = None
        self.pulses = 0
        self.progress_unobserved = False
        self.diagnostics = {}

    def road_steering(self, scene, gps, branch):
        lane = scene.lane
        offset = lane.lane_offset
        correction = self.d["offset_weight"]*offset
        heading = self.d["heading_weight"]*lane.lane_heading
        if abs(offset) > .25 and offset*gps < 0:
            return correction + (heading if heading*offset > 0 else 0.)

        weight = self.d["gps_weight"] if branch else min(.18, self.d["gps_weight"])
        if not branch and abs(gps) >= .85:
            weight = 0.
        return correction + heading + weight*gps

    @staticmethod
    def on_road(scene):
        road = scene.drivable_area
        h, w = road.shape
        far, near = visible_road_rows(scene) if scene.camera_mode == "third_person" else (int(.50*h), int(.72*h))
        front = road[max(0, far):max(0, near), int(.38*w):int(.62*w)]
        return (scene.lane is not None and abs(scene.lane.lane_offset) <= .55
                and np.count_nonzero(road) >= .12 * road.size
                and front.size > 0 and np.count_nonzero(front) >= .30*front.size)

    @staticmethod
    def branch_ahead(road, gps):
        # A branch opens out on the requested side ahead of the car.
        h, w = road.shape
        side = slice(0, w//2) if gps < 0 else slice(w//2, w)
        ahead = road[int(.38*h):int(.54*h), side]
        near = road[int(.56*h):int(.72*h), side]
        return (ahead.size and near.size and np.count_nonzero(road) >= .30*road.size
                and np.count_nonzero(ahead)/ahead.size >= max(.65, np.count_nonzero(near)/near.size + .20))

    def decide(self, scene, hud, intent, speed, now, red=False, *, recovery_enabled=True,
               speed_estimated=False, throttle_applied=False):
        route_exit = intent.motion == "join_road" and hud.nav.has_route_line and hud.nav.gps_angle is not None
        candidates = [(evaluate(scene, d) if self.auto_align else forward_candidate(scene, d, route_exit))
                      for d in (0, -1, 1)]
        available = {c.direction for c in candidates if c.state == Corridor.CONFIRMED}
        self.diagnostics = dict(state="UNKNOWN", candidates=[vars(c) for c in candidates],
                                failed=sorted(self.failed), reason="pending")
        def stop(reason, state=Corridor.UNKNOWN):
            self.choice = self.pending = None
            self.confirmations = self.pulses = 0
            self.stall_since = self.progress_since = None
            self.diagnostics.update(state=state, reason=reason)
            return Motion(reason=reason)

        if intent.motion in ("low_hp", "damage_stop", "fuel_critical", "fuel_low_after_order",
                             "window_lost", "stuck_unrecoverable", "no_progress_timeout", "camera_align", "camera_misaligned", "input_pending", "calibrate"):
            return stop(intent.motion)
        if self.auto_align and scene.camera_misaligned and intent.motion != "stop":
            return stop("camera_misaligned")
        if intent.motion == "stop" or speed is None:
            return stop("mission_stop" if intent.motion == "stop" else "ocr_timeout")
        if red:
            return stop("red_light", Corridor.BLOCKED)
        if any(c.reason == "person" for c in candidates):
            return stop("pedestrian", Corridor.BLOCKED)
        if any(o.name != "traffic light" and o.distance <= self.d["stop_distance_m"]
               and o.box[0] < .65*scene.drivable_area.shape[1]
               and o.box[0]+o.box[2] > .35*scene.drivable_area.shape[1] for o in scene.objects):
            return stop("close_obstacle", Corridor.BLOCKED)

        nav = hud.nav
        desired = 0.
        if intent.motion == "uturn":
            if speed >= 15 or not nav.has_route_line:
                return stop("uturn_wait")
            desired = intent.turn_direction
            available.intersection_update({intent.turn_direction})
        elif intent.motion == "pump":
            desired = 2*intent.pump_x-1
        elif nav.has_route_line and nav.gps_angle is not None:
            desired = nav.gps_angle
        elif self.auto_align and intent.motion == "drive" and nav.gps_angle is None:
            return stop("gps_lost")

        # A failed corridor remains excluded through missing observations,
        # stops and OCR dropouts. Only sustained observed travel clears it.
        moving = scene.visual_motion
        if speed >= 5 and not speed_estimated and moving is not None and moving >= 1:
            if self.progress_since is None:
                self.progress_since = now
            elif now-self.progress_since >= 2.:
                self.failed.clear()
        else:
            self.progress_since = None
        if self.progress_unobserved:
            return stop("progress_unobserved")
        if self.choice is not None and self.choice in available and recovery_enabled:
            if speed < 3 and (moving is None or moving < 1) and not speed_estimated:
                if throttle_applied:
                    if self.stall_since is None:
                        self.stall_since = now
                    self.pulses += 1
                if self.pulses >= 2 and now-self.stall_since > self.d["stuck_seconds"]:
                    if moving is None:
                        self.progress_unobserved = True
                        return stop("progress_unobserved")
                    self.failed.add(self.choice)
                    self.diagnostics["failed"] = sorted(self.failed)
                    return stop("no_progress")
            elif not speed_estimated:
                self.stall_since = None
                self.pulses = 0
        confirmed_failed = bool(available & self.failed)
        available -= self.failed
        if len(self.failed) >= 2 or not available:
            blocked = any(c.state == Corridor.BLOCKED for c in candidates)
            return stop("stuck_unrecoverable" if len(self.failed) >= 2 or confirmed_failed else "no_confirmed_exit",
                        Corridor.BLOCKED if blocked else Corridor.UNKNOWN)

        # Keep a confirmed choice while it remains feasible. GPS only ranks
        # admissible alternatives; a checkpoint bearing never opens a corridor.
        fork = (scene.lane is not None and abs(scene.lane.lane_offset) <= .25 and nav.has_route_line
                and abs(desired) >= .35 and self.branch_ahead(scene.drivable_area, desired))
        route_side = int(np.sign(desired))
        if fork and route_side in available and (self.choice == 0 or self.choice not in available):
            available.intersection_update({route_side})
        if not self.auto_align and 0 in available and not fork and intent.motion == "drive":
            self.choice = 0
        if self.choice not in available:
            preferred = 0 if 0 in available else min(available, key=lambda d: (abs(d-desired), d))
            if self.pending != preferred:
                self.pending = preferred
                self.confirmations = 0
                self.pulses = 0
                self.stall_since = None
            self.choice = None
            self.confirmations += 1
            if self.auto_align and self.confirmations < 3:
                self.diagnostics["reason"] = "confirming_exit"
                return Motion(reason="confirming_exit")
            self.choice = preferred

        direction = self.choice
        steer = direction*.65
        reason = "join_road"
        target = min(self.d["yard_speed"], 14 if direction else 16)
        if intent.motion == "uturn":
            reason, target = "uturn_forward", 12
        elif intent.motion == "pump":
            reason, target = "pump_approach", self.d["pump_speed"]
        elif intent.motion == "drive" and scene.lane:
            reason = "pass" if direction else "navigate"
            if not direction:
                gps = nav.gps_angle if nav.has_route_line and nav.gps_angle is not None else 0.
                branch = self.branch_ahead(scene.drivable_area, gps)
                steer = self.road_steering(scene, gps, branch)
                # The confirmed central tube constrains lateral deflection.
                steer = float(np.clip(steer, -.25, .25))
                severity = abs(scene.lane.lane_offset) if abs(scene.lane.lane_offset) > .35 else 0.
                target = min(60., self.d["max_speed"])*(1-self.d["turn_slowdown"]*max(severity, .5 if branch else 0))
        if not self.auto_align and direction == 0 and intent.motion in ("join_road", "drive") and (intent.motion == "join_road" or scene.lane is None):
            steer = float(np.clip(.4*desired, -.35, .35)) if nav.has_route_line else (
                float(np.clip(scene.lane.lane_offset, -.35, .35)) if scene.lane else 0.)
        if not nav.has_route_line:
            target = min(target, self.d["yard_speed"])
        if nav.near_checkpoint:
            target = min(target, self.d["approach_speed"])
        target = min(target, self.d["max_speed"], 14 if speed_estimated else target)
        self.diagnostics.update(state="CONFIRMED", reason=reason, selected=direction)
        return Motion(target, steer, reason, True)
