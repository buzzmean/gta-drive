from dataclasses import dataclass

import cv2
import numpy as np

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
        self.d = config["driving"]
        self.reset()

    def reset(self):
        self.unbraked_at = None
        self.slow_since = None
        self.restart_pending = False
        self.reverse_until = self.retry_after = 0.
        self.reverse_steer = 0.
        self.exit_steer = None
        self.exit_until = 0.
        self.turn_stalled_since = None
        self.turn_reverse_until = None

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
        front = road[int(.50*h):int(.72*h), int(.38*w):int(.62*w)]
        return (scene.lane is not None and abs(scene.lane.lane_offset) <= .55
                and np.count_nonzero(road) >= .12 * road.size
                and front.size > 0 and np.count_nonzero(front) >= .30*front.size)

    def join_road(self, scene, now):
        road = scene.drivable_area
        h, w = road.shape
        band = road[int(.28*h):max(int(.28*h)+1, int(.78*h))]
        _, labels, stats, centers = cv2.connectedComponentsWithStats((band != 0).astype(np.uint8))
        # A usable component must also reach the near approach, not just
        # occupy space in the distance or at the very edge of the frame.
        approach = labels[int(.56*h)-int(.28*h):, int(.25*w):max(int(.25*w)+1, int(.75*w))]
        counts = np.bincount(approach.ravel(), minlength=len(stats))
        usable = np.flatnonzero((counts >= max(4, .07*approach.size))
                                & (stats[:, cv2.CC_STAT_AREA] >= .065*band.size))
        usable = usable[usable != 0]
        if usable.size:
            best = usable[np.argmax(stats[usable, cv2.CC_STAT_AREA])]
            x = centers[best, 0]
            if now < self.retry_after:
                # Choose a different point on the visible pavement after backing up.
                _, columns = np.nonzero(labels == best)
                x = np.percentile(columns, 30 if self.reverse_steer > 0 else 70)
            steer = float(np.clip(2*(x+.5)/w-1, -.75, .75))
            limit = min(12., self.d["yard_speed"]) if abs(steer) > .20 else self.d["yard_speed"]
            return Motion(min(limit, self.d["max_speed"]), steer, "join_road")
        return Motion(reason="join_road_search")

    def reverse_direction(self, road, nearby):
        h, w = road.shape
        band = road[int(.4*h):int(.78*h)]
        scores = []
        for left, right in ((0, w//2), (w//2, w)):
            side = band[:, left:right]
            score = np.count_nonzero(side)/max(1, side.size)
            for obj in nearby:
                x, _, width, _ = obj.box
                overlap = max(0, min(right, x+width)-max(left, x))
                score -= overlap/max(1, width) * self.d["stop_distance_m"]/max(1., obj.distance)
            scores.append(score)
        if abs(scores[1]-scores[0]) < .02:
            return -.8 if self.reverse_steer >= 0 else .8
        return .8 if scores[1] > scores[0] else -.8

    @staticmethod
    def branch_ahead(road, gps):
        # A branch opens out on the requested side ahead of the car.
        h, w = road.shape
        side = slice(0, w//2) if gps < 0 else slice(w//2, w)
        ahead = road[int(.38*h):int(.54*h), side]
        near = road[int(.56*h):int(.72*h), side]
        return (ahead.size and near.size and np.count_nonzero(road) >= .30*road.size
                and np.count_nonzero(ahead)/ahead.size >= max(.65, np.count_nonzero(near)/near.size + .20))

    def uturn(self, scene, direction, speed, now, gps):
        width = scene.drivable_area.shape[1]
        blocked = any(obj.name != "traffic light" and obj.distance <= self.d["stop_distance_m"]
                      and obj.box[0] < .65*width and obj.box[0]+obj.box[2] > .35*width
                      for obj in scene.objects)
        if gps is None or speed is None or speed >= 15 or blocked:
            self.turn_stalled_since = None
            if self.turn_reverse_until is not None:
                self.turn_reverse_until = min(now, self.turn_reverse_until)
            return Motion(reason="uturn_wait" if blocked or gps is None or speed is None else "uturn_slow")
        if self.turn_reverse_until is None:
            if speed >= 2:
                self.turn_stalled_since = None
            elif self.turn_stalled_since is None:
                self.turn_stalled_since = now
            elif now - self.turn_stalled_since > 1.5:
                self.turn_reverse_until = now + .9
        if self.turn_reverse_until is not None and now < self.turn_reverse_until:
            if speed < self.d["reverse_limit"]:
                return Motion(0, -direction, "uturn_reverse", True, self.turn_reverse_until)
            self.turn_reverse_until = now
        return Motion(min(14., self.d["max_speed"]), direction, "uturn_forward", True)

    def decide(self, scene, hud, intent, speed, now, red=False, *, recovery_enabled=True, speed_estimated=False):
        if intent.motion == "uturn":
            self.exit_until = 0.
            self.unbraked_at = None
            self.slow_since = None
            self.restart_pending = False
            self.reverse_until = 0.
            return self.uturn(scene, intent.turn_direction, speed, now, hud.nav.gps_angle)
        self.turn_stalled_since = self.turn_reverse_until = None
        if intent.motion == "stop" or speed is None:
            self.exit_until = 0.
            self.unbraked_at = None
            self.slow_since = None
            self.restart_pending = False
            self.reverse_until = 0.
            return Motion()
        if intent.motion == "pump":
            motion = Motion(self.d["pump_speed"], float(np.clip(2*(intent.pump_x-.5), -1, 1)), "pump_approach")
        elif intent.motion == "join_road" or scene.lane is None:
            motion = self.join_road(scene, now)
            if intent.motion == "drive" and motion.target == 0:
                motion = Motion(reason="lane_lost")
        elif hud.nav.gps_angle is None:
            self.reset()
            return Motion(reason="gps_lost")
        else:
            lane = scene.lane
            branch = self.branch_ahead(scene.drivable_area, hud.nav.gps_angle)
            steer = self.road_steering(scene, hud.nav.gps_angle, branch)
            cruise = min(60., self.d["max_speed"])
            severity = abs(lane.lane_offset) if abs(lane.lane_offset) > .35 else 0.
            if branch:
                severity = max(.5, severity)
            target = cruise * (1-self.d["turn_slowdown"]*min(severity, 1.))
            if hud.nav.near_checkpoint:
                target = min(target, self.d["approach_speed"])
            if self.reverse_until <= now < self.retry_after and abs(lane.lane_offset) <= .25:
                # Straighten out of the reverse arc along visible pavement.
                h, w = scene.drivable_area.shape
                side = slice(int(.32*w), w//2) if self.reverse_steer > 0 else slice(w//2, int(.68*w))
                exit_path = scene.drivable_area[int(.50*h):int(.72*h), side]
                if exit_path.size and np.count_nonzero(exit_path) >= .65*exit_path.size:
                    steer -= .25*self.reverse_steer
                    target = min(20., target)
            motion = Motion(target, float(np.clip(steer, -1, 1)), "navigate")

        road = scene.drivable_area
        h, w = road.shape
        nearby = [obj for obj in scene.objects if obj.name != "traffic light"
                  and obj.distance <= self.d["lookahead_m"]]
        if (intent.motion in ("join_road", "drive") and self.reverse_until <= now < self.retry_after
                and motion.target > 0 and recovery_enabled):
            if self.exit_steer is None and speed < 3:
                # Only pick a side with pavement on the near approach. A confirmed
                # route breaks the tie when either side is accessible.
                options = []
                for sign, side in ((-1, slice(int(.18*w), w//2)), (1, slice(w//2, int(.82*w)))):
                    patch = road[int(.50*h):int(.75*h), side]
                    coverage = np.count_nonzero(patch)/max(1, patch.size)
                    obstructed = any(obj.distance <= self.d["stop_distance_m"]
                                     and obj.box[0] < side.stop and obj.box[0]+obj.box[2] > side.start
                                     for obj in nearby)
                    if coverage >= .25 and not obstructed:
                        gps = hud.nav.gps_angle if hud.nav.has_route_line else None
                        preference = gps if gps is not None and abs(gps) >= .35 else -self.reverse_steer
                        options.append((coverage + .12*sign*preference, sign))
                if options:
                    self.exit_steer = .75 * max(options)[1]
                    self.exit_until = now + self.d["exit_turn_seconds"]
            if now < self.exit_until and self.exit_steer is not None:
                side = slice(int(.18*w), w//2) if self.exit_steer < 0 else slice(w//2, int(.82*w))
                patch = road[int(.50*h):int(.75*h), side]
                if patch.size and np.count_nonzero(patch) >= .25*patch.size:
                    motion = Motion(min(12., motion.target), self.exit_steer, "exit_forward")
                else:
                    motion = Motion(reason="exit_wait")
        center = intent.pump_x if intent.motion == "pump" else (scene.lane.center[0]/w if scene.lane else .5)
        def in_path(obj, x):
            left, _, width, _ = obj.box
            return left/w < x+self.d["corridor_half_width"] and (left+width)/w > x-self.d["corridor_half_width"]

        blockers = [obj for obj in nearby if in_path(obj, center)]
        if motion.reason in ("join_road", "exit_forward") or (motion.reason == "navigate" and now < self.retry_after):
            destination = .5 + motion.steer/2
            blockers = [obj for obj in nearby
                        if obj.box[0]/w < max(.5, destination)+self.d["corridor_half_width"]
                        and (obj.box[0]+obj.box[2])/w > min(.5, destination)-self.d["corridor_half_width"]]
        clear = not blockers
        may_cross = self.d["allow_rule_violations_when_clear"] and not nearby
        def road_band(start, end):
            a, b = sorted(np.clip([start, end], 0, 1))
            y1, y2 = self.d["pass_y_band"]
            return np.s_[int(y1*h):max(int(y1*h)+1, int(y2*h)), int(a*w):max(int(a*w)+1, int(b*w))]

        def solid_between(start, end):
            band = scene.lane_lines[road_band(start, end)]
            return band.size > 0 and band.any(axis=1).mean() >= self.d["solid_row_fraction"]

        if scene.lane and not may_cross and intent.motion == "drive" and solid_between(center, center+motion.steer*self.d["pass_offset"]):
            motion = Motion(motion.target, float(np.clip(scene.lane.lane_offset, -1, 1)), "hold_lane")
        if red and not may_cross:
            motion = Motion(reason="red_light")
        elif blockers:
            nearest = min(blockers, key=lambda o: o.distance)
            speed_limit = max(0., 2*(nearest.distance-self.d["stop_distance_m"]))
            motion = Motion(min(motion.target, speed_limit), motion.steer, "obstacle")
            if (now >= self.exit_until and scene.lane and intent.motion == "drive" and all(o.name != "person" for o in nearby)
                    and nearest.distance > self.d["stop_distance_m"]):
                for direction in (1, -1):
                    alt = center + direction*self.d["pass_offset"]
                    if not .1 <= alt <= .9 or any(in_path(o, alt) for o in nearby):
                        continue
                    a, b = sorted((center, alt))
                    region = road_band(a, b)
                    if road[region].mean() < self.d["min_pass_road"]:
                        continue
                    if solid_between(a, b):
                        continue
                    motion = Motion(min(motion.target, self.d["approach_speed"]), direction*.65, "pass")
                    break

        waiting = motion.reason == "red_light" or any(o.name == "person" for o in nearby)
        impact = self.unbraked_at is not None and now-self.unbraked_at <= .8 and speed < 3
        if speed >= 10 and motion.target > 0 and speed <= motion.target+10:
            self.unbraked_at = now
        elif speed < 3 or motion.target <= 0 or speed > motion.target+10:
            self.unbraked_at = None
        if not recovery_enabled or intent.motion not in ("drive", "join_road") or waiting:
            self.unbraked_at = None
            self.slow_since = None
            self.reverse_until = 0.
            self.restart_pending = False
        elif self.restart_pending:
            self.restart_pending = False
            if speed < 3:
                self.reverse_until = now+self.d["reverse_seconds"]
                self.retry_after = self.reverse_until+self.d["recovery_cooldown"]
                return Motion(0, self.reverse_steer, "stuck_reverse", clear, self.reverse_until)
        elif now < self.reverse_until:
            if speed < self.d["reverse_limit"]:
                return Motion(0, self.reverse_steer, "stuck_reverse", clear, self.reverse_until)
            self.reverse_until = 0.
        elif speed >= 3 or now < self.retry_after:
            self.slow_since = None
        else:
            wants_gas = motion.target-speed > 5
            if not wants_gas:
                self.slow_since = None
            elif self.slow_since is None:
                self.slow_since = now
            stalled = self.slow_since is not None and now-self.slow_since > self.d["stuck_seconds"]
            blocked = any(o.distance <= self.d["stop_distance_m"] for o in blockers)
            if impact or stalled or blocked or motion.reason in ("join_road_search", "lane_lost"):
                self.exit_steer = None
                self.exit_until = 0.
                self.reverse_steer = self.reverse_direction(road, nearby)
                self.slow_since = None
                if stalled or impact:
                    self.restart_pending = True
                    return Motion(reason="stuck_recovery", action="engine")
                self.reverse_until = now+self.d["reverse_seconds"]
                self.retry_after = self.reverse_until+self.d["recovery_cooldown"]
                return Motion(0, self.reverse_steer, "stuck_reverse", clear, self.reverse_until)
        target = min(14., motion.target) if speed_estimated else motion.target
        return Motion(target, motion.steer, motion.reason, clear)
