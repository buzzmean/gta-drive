from dataclasses import dataclass, replace

import cv2
import numpy as np

from .corridor import Corridor, curved_pavement, evaluate, forward_candidate, wide_turn_surface, visible_road_rows, parking_side_candidate, junction_side_candidate, connected_forward_access, short_forward_ground
from .control import STEER_DEAD_ZONE


def red_signal(frame, box):
    x, y, w, h = box
    hue, saturation, value = cv2.split(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV))
    bright = (saturation >= 110) & (value >= 150)
    red = bright & ((hue <= 10) | (hue >= 170))
    green = bright & (hue >= 36) & (hue <= 90)
    count = np.count_nonzero(red)
    return count >= max(3, .025*w*h) and count > 2*np.count_nonzero(green)


def junction_ahead(scene):
    """A distant cross-road widens against the usual perspective taper.

    This is only a reason to slow down; it never authorizes a turn.
    """
    road = cv2.resize(scene.drivable_area, (480,270), interpolation=cv2.INTER_NEAREST)
    roof = scene.ego_mask[1]
    def width(y):
        row = road[y] > 0
        edges = np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
        return max((right-left for left,right in edges if left <= .52*480 and right >= .48*480),default=0)/480
    near = [width(y) for y in range(int((roof-.10)*270),int((roof-.04)*270))]
    far = [width(y) for y in range(int(.12*270),int((roof-.14)*270))]
    if not near or not far:
        return False
    base = float(np.median(near))
    return base >= .12 and max(far) >= max(.40,1.35*base)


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
    rear_confirmed: bool = False
    stall_recovery: bool = False


class TaxiPlanner:
    def __init__(self, config):
        self.strict_corridor = config["camera"].get("strict_corridor", False)
        self.d = config["driving"]
        self.reset()

    def reset(self):
        self.choice = self.pending = None
        self.confirmations = 0
        self.access_frames = 0
        self.center_acquired = False
        self.failed = set()
        self.stall_since = self.progress_since = None
        self.pulses = 0
        self.reverse_until = 0.
        self.reverse_from_demand = False
        self.reverse_steer = 0.
        self.behind_until = float("-inf")
        self.junction_until = float("-inf")
        self.junction_side = self.junction_pending = None
        self.junction_frames = self.junction_exit_frames = 0
        self.junction_started = None
        self.demand_since = self.last_decision = None
        self.forward_progress_m = 0.
        self.last_progress_speed = None
        self.forward_progress_allowed = True
        self.had_forward_motion = False
        self.unknown_exit_since = None
        self.exhausted = False
        self.reverse_attempts = 0
        self.last_throttle = None
        self.road_side = 0
        self.reassess_at = None
        self.diagnostics = {}

    def junction_motion(self, scene, nav, speed, now, following, candidates, estimated):
        if not following or self.strict_corridor:
            self.junction_side = self.junction_pending = None
            self.junction_frames = self.junction_exit_frames = 0
            return None
        bearing=nav.gps_angle if nav.has_route_line else None
        self.diagnostics.update(junction_route_bearing=bearing,junction_route_curve=nav.curvature)
        if self.junction_side is not None:
            if now-self.junction_started > self.d["junction_turn_timeout_s"]:
                return Motion(reason="junction_turn_timeout")
            straight=(bearing is not None and abs(bearing)<.18
                      and candidates[0].state==Corridor.CONFIRMED)
            self.junction_exit_frames=self.junction_exit_frames+1 if straight else 0
            if self.junction_exit_frames>=3:
                self.junction_side=self.junction_pending=None
                self.junction_frames=0
                return None
            witness=junction_side_candidate(scene,self.junction_side)
            self.diagnostics["junction_candidate"]=vars(witness)
            # After the cross-road rotates into the forward view, a continuous
            # paved curve can take over; the GPS sign cannot flip a live turn.
            paved=(witness.state!=Corridor.BLOCKED and (witness.state==Corridor.CONFIRMED or
                   (candidates[0].state==Corridor.CONFIRMED and curved_pavement(scene,self.junction_side))))
            if bearing is None or not paved:
                return Motion(reason="junction_path_lost")
        else:
            side=int(np.sign(bearing)) if bearing is not None and abs(bearing)>=.15 and nav.curvature>=.30 else 0
            witness=junction_side_candidate(scene,side) if side else None
            self.diagnostics["junction_candidate"]=vars(witness) if witness is not None else None
            if not side or witness.state!=Corridor.CONFIRMED:
                self.junction_pending=None
                self.junction_frames=0
                return None
            self.junction_frames=self.junction_frames+1 if side==self.junction_pending else 1
            self.junction_pending=side
            if self.junction_frames<3:
                return Motion(reason="junction_confirming")
            self.junction_side=side
            self.junction_started=now
        if speed is None or estimated:
            return Motion(reason="junction_speed_unknown")
        # Brake/coast down before applying a committed, low-speed turn.
        target=min(self.d["junction_turn_speed"],self.d["max_speed"])
        if speed>12:
            return Motion(0.,0.,"junction_approach",True)
        return Motion(target,self.junction_side*.65,"junction_turn",True)

    def road_steering(self, scene, gps, branch):
        lane = scene.lane
        offset = lane.lane_offset
        centered = not branch and abs(offset) < STEER_DEAD_ZONE
        if centered and all(forward_candidate(scene,d).state == Corridor.CONFIRMED for d in (-1,1)):
            return 0.
        correction = self.d["offset_weight"]*offset
        heading = 0. if centered else self.d["heading_weight"]*lane.lane_heading
        if abs(offset) > .15 or offset*gps < 0 or (not branch and offset*heading < 0):
            return correction + (heading if heading*offset > 0 else 0.)

        weight = self.d["gps_weight"] if branch and offset*gps >= 0 else 0.
        return correction + heading + weight*gps

    @staticmethod
    def on_road(scene, *, joining=False):
        road = scene.drivable_area
        h, w = road.shape
        far, near = visible_road_rows(scene) if scene.camera_mode == "third_person" else (int(.50*h), int(.72*h))
        front = road[max(0, far):max(0, near), int(.38*w):int(.62*w)]
        if scene.lane is None:
            return False
        if joining:
            return bool(not scene.camera_misaligned and abs(scene.lane.lane_offset) <= .25
                        and forward_candidate(scene, 0).state == Corridor.CONFIRMED)
        return bool((front.size and front.mean() >= .30)
                    or forward_candidate(scene, int(np.sign(scene.lane.lane_offset))).state == Corridor.CONFIRMED)


    @staticmethod
    def branch_ahead(road, gps):
        # A branch opens out on the requested side ahead of the car.
        h, w = road.shape
        side = slice(0, w//2) if gps < 0 else slice(w//2, w)
        ahead = road[int(.38*h):int(.54*h), side]
        near = road[int(.56*h):int(.72*h), side]
        if (not ahead.size or not near.size or np.count_nonzero(road) < .30*road.size
                or ahead.mean() < max(.65, near.mean()+.20)):
            return False
        # Both endpoints must belong to one asphalt patch across the junction.
        _, labels = cv2.connectedComponents((ahead != 0).astype(np.uint8))
        inner = labels[:, :max(1, w//20)] if gps > 0 else labels[:, -max(1, w//20):]
        side_x = int((.38 if gps > 0 else .62)*labels.shape[1])
        outer = labels[:, side_x:side_x+max(1, w//30)]
        common = np.intersect1d(inner, outer)
        return bool(np.any(common > 0))


    def recovery_reverse(self, scene, speed, steer, until, stalled=False):
        if speed >= self.d["reverse_limit"] or scene.camera_mode != "third_person":
            return None
        # Only the small patch immediately behind the visible body is observable.
        road = scene.drivable_area
        h, w = road.shape
        top = scene.ego_mask[3]
        left, right = (.34, .54) if steer < 0 else (.46, .66)
        patch = road[int(h*top):int(h*min(.98, top+.12)), int(w*left):int(w*right)]
        visible_ground = scene.rear_grass[0 if steer < 0 else 1]
        rear_confirmed = visible_ground or bool(patch.size and np.all(patch.mean(axis=1) >= .8))
        if not rear_confirmed and not stalled:
            return None
        for obj in scene.objects:
            x, y, width, height = obj.box
            if x < w*right and x+width > w*left and y+height >= h*top:
                return None
        self.center_acquired = False
        self.diagnostics.update(reason="stuck_reverse", selected=int(np.sign(steer)))
        return Motion(steer=steer, reason="stuck_reverse", reverse_until=until, rear_confirmed=rear_confirmed, stall_recovery=stalled)


    def decide(self, scene, hud, intent, speed, now, red=False, *, recovery_enabled=True,
               speed_estimated=False, throttle_applied=False):
        elapsed = now-self.last_decision if self.last_decision is not None else 0.
        previous_speed = self.last_progress_speed
        previous_reason = self.diagnostics.get("reason")
        self.last_progress_speed = speed if not speed_estimated else None
        if self.last_decision is not None and not 0 < now-self.last_decision <= .6:
            self.demand_since = None
            self.pending, self.confirmations = None, 0
            self.access_frames = 0
            self.center_acquired = False
            self.junction_pending = None
            self.junction_frames = 0
            self.unknown_exit_since = None
        self.last_decision = now
        forward_refinement=False
        nav=hud.nav
        if (self.center_acquired and scene.forward_access_road is not None and nav.has_route_line
                and nav.curvature<.15 and (nav.gps_angle is None or abs(nav.gps_angle)<.25)):
            scene=replace(scene,access_road=scene.forward_access_road)
            forward_refinement=True
        candidates = [(evaluate(scene, d) if self.strict_corridor else forward_candidate(scene, d, self.d["lookahead_m"]))
                      for d in (0, -1, 1)]
        available = {c.direction for c in candidates if c.state == Corridor.CONFIRMED}
        appearance_access = candidates[0].reason in ("appearance_supported_asphalt","connected_forward_access")
        self.access_frames = self.access_frames+1 if candidates[0].state == Corridor.CONFIRMED and not scene.camera_issue else 0
        if appearance_access:
            available.intersection_update({0})
        self.diagnostics = dict(state="UNKNOWN", candidates=[vars(c) for c in candidates],
                                failed=sorted(self.failed), reason="pending",
                                recovery_attempts=self.reverse_attempts, forward_progress_m=self.forward_progress_m,
                                forward_refinement=forward_refinement)
        def stop(reason, state=Corridor.UNKNOWN):
            self.demand_since = None
            if reason != "no_confirmed_exit":
                self.unknown_exit_since = None
            self.reverse_until = 0.
            self.choice = self.pending = None
            self.confirmations = 0
            self.progress_since = None
            if reason not in ("no_confirmed_exit", "pedestrian", "close_obstacle"):
                self.last_throttle = self.stall_since = None
                self.pulses = 0
            self.diagnostics.update(state=state, reason=reason)
            return Motion(reason=reason)

        if intent.motion in ("low_hp", "damage_stop", "fuel_critical", "fuel_low_after_order",
                             "window_lost", "stuck_unrecoverable", "no_progress_timeout", "camera_align", "camera_misaligned",
                             "camera_axis_unconfirmed", "camera_pitch_unconfirmed", "route_destination_reached",
                             "input_pending", "calibrate", "engine_check"):
            return stop(intent.motion)
        if scene.camera_misaligned and intent.motion != "stop":
            return stop("camera_misaligned")
        if intent.motion == "stop":
            self.center_acquired = False
        if intent.motion == "stop" or speed is None:
            return stop("mission_stop" if intent.motion == "stop" else "ocr_timeout")
        if red:
            return stop("red_light", Corridor.BLOCKED)
        if appearance_access and self.access_frames < 3 and not self.center_acquired:
            return stop("confirming_exit")
        nav = hud.nav
        if junction_ahead(scene):
            self.junction_until = now+self.d["junction_hold_s"]
        self.diagnostics["junction_ahead"] = now < self.junction_until
        desired = 0.
        turning = intent.motion == "uturn"
        if turning or (nav.has_route_line and nav.gps_angle is not None and abs(nav.gps_angle) >= .85):
            self.behind_until = now+1.
        behind = now < self.behind_until
        mode = intent.motion
        if turning and not (intent.turn_direction in available and wide_turn_surface(scene, intent.turn_direction)):
            mode = "drive"
        if mode == "uturn":
            if speed > 14 or not nav.has_route_line:
                return stop("uturn_wait")
            desired = intent.turn_direction
            available.intersection_update({intent.turn_direction})
        elif mode == "pump":
            desired = 2*intent.pump_x-1
        elif nav.has_route_line and nav.gps_angle is not None:
            desired = nav.gps_angle
        elif self.strict_corridor and mode == "drive" and nav.gps_angle is None:
            return stop("gps_lost")

        # A failed corridor remains excluded through missing observations,
        # stops and OCR dropouts. Only sustained observed travel clears it.
        moving = scene.visual_motion
        if (not speed_estimated and speed >= 3 and previous_reason in
                ("navigate", "pass", "join_road", "appearance_supported_access", "short_horizon_follow", "junction_turn")):
            self.had_forward_motion = True
        if previous_reason in ("stuck_reverse", "uturn_reverse"):
            self.forward_progress_allowed = False
        elif speed <= 1 and not speed_estimated and previous_reason != "recovery_stop":
            self.forward_progress_allowed = True
        if (0 < elapsed <= .6 and not speed_estimated and previous_speed is not None
                and speed >= 3 and previous_speed >= 3 and moving is not None
                and moving/elapsed >= self.d["recovery_flow_px_per_s"]):
            distance = (speed+previous_speed)*.5/3.6*elapsed
            if previous_reason in ("stuck_reverse", "uturn_reverse"):
                self.forward_progress_m = max(0., self.forward_progress_m-distance)
            elif self.forward_progress_allowed and previous_reason in ("navigate", "pass", "join_road", "appearance_supported_access", "short_horizon_follow", "exit_forward", "junction_turn"):
                self.forward_progress_m += distance
        if not self.exhausted and self.forward_progress_m >= self.d["recovery_progress_m"]:
            self.failed.clear()
            self.reverse_attempts = 0
            self.reassess_at = None
            self.forward_progress_m = 0.
        if self.forward_progress_allowed and speed >= 5 and not speed_estimated and moving is not None and moving >= 1:
            if self.progress_since is None:
                self.progress_since = now
            elif now-self.progress_since >= 2.:
                self.failed.clear()
                self.reverse_attempts = 0
                self.reassess_at = None
        else:
            self.progress_since = None
        following = mode in ("drive", "join_road")
        lane = scene.lane
        offset = lane.lane_offset if lane else 0.
        # JOIN_ROAD has no acquired lane: its offset points to visible asphalt,
        # not displacement from an established lane. A visible far curve must
        # not bypass near-ground access validation and invert this direction.
        asphalt_side = int(np.sign(offset))
        asymmetric_access = (abs(offset) > self.d["edge_return_offset"]
                             and asphalt_side in available and -asphalt_side not in available)
        parking_access = (mode in ("join_road", "drive") and not self.strict_corridor
                          and (asymmetric_access or (not available and scene.access_road is not None) or (0 not in available
                               and (abs(offset) > self.d["edge_return_offset"]
                                    or not any(curved_pavement(scene, side) for side in available)))))
        # A newly visible central candidate must not turn a confirmed side
        # access into an opposite-sign edge correction. Still validate the
        # entire near-ground strip on this frame; never latch missing asphalt.
        if parking_access:
            access = [parking_side_candidate(scene, d) for d in (-1, 1)]
            available = {c.direction for c in access if c.state == Corridor.CONFIRMED}
            self.diagnostics["parking_access"] = [vars(c) for c in access]
            parking_access = bool(available)
        # A courtyard lane offset points toward a visible patch; it is not
        # evidence that a moving car has overshot the edge of a road.
        edge = following and not parking_access and not appearance_access and lane is not None and abs(offset) > self.d["edge_return_offset"]
        # Lane.offset is the direction TO the target asphalt, not vehicle
        # displacement FROM a lane. Never reverse its sign at an arbitrary
        # magnitude: that used to steer away from the same road on a curve.
        return_side = int(np.sign(offset)) if edge else 0
        if following and lane and abs(offset) > .08 and available:
            self.road_side = return_side or int(np.sign(offset))
        recovering_leg = recovery_enabled and (following or mode == "uturn")
        can_reverse = recovering_leg and not speed_estimated
        if now < self.reverse_until:
            reverse = self.recovery_reverse(scene, speed, self.reverse_steer, self.reverse_until, self.reverse_from_demand) if recovering_leg else None
            if reverse:
                return reverse
            self.reassess_at = now+self.d["stuck_seconds"]
            return stop("recovery_stop")
        if self.reverse_until:
            self.reassess_at = now+self.d["stuck_seconds"]
            return stop("recovery_stop")

        # Accumulate actual throttle pulses across short perception or PWM gaps.
        # Scene motion from foliage and camera shake is not vehicle progress.
        if not can_reverse or speed > 2:
            self.last_throttle = self.stall_since = None
            self.pulses = 0
        elif throttle_applied:
            if self.last_throttle is None or now-self.last_throttle > self.d["stuck_seconds"]:
                self.stall_since, self.pulses = now, 0
            self.last_throttle = now
            self.pulses += 1
        stalled = (can_reverse and speed <= 2 and self.stall_since is not None and self.pulses >= 2
                   and now-self.stall_since >= self.d["stuck_seconds"]
                   and now-self.last_throttle <= self.d["stuck_seconds"])
        front_blocked = (candidates[0].reason == "person" or
                         (not available and any(c.reason == "person" for c in candidates)))
        close_object = any(o.name != "traffic light" and o.distance <= self.d["stop_distance_m"]
                           and o.box[0] < .65*scene.drivable_area.shape[1]
                           and o.box[0]+o.box[2] > .35*scene.drivable_area.shape[1] for o in scene.objects)
        retry = (self.reassess_at is not None and now >= self.reassess_at and speed <= 2
                 and (not available or front_blocked or close_object) and can_reverse)
        if not can_reverse or speed > 2:
            self.demand_since = None
        demand_stall = self.demand_since is not None and now-self.demand_since >= self.d["stuck_seconds"]
        if self.exhausted:
            return stop("stuck_unrecoverable")
        if demand_stall or stalled or retry:
            if self.reverse_attempts >= self.d["max_reverse_attempts"]:
                self.exhausted = True
                return stop("stuck_unrecoverable")
            if self.road_side or demand_stall:
                side = self.road_side
                if not side:
                    # Prefer the wider free side; keep one direction on a symmetric road.
                    roof = scene.ego_mask[1]
                    h = scene.drivable_area.shape[0]
                    band = scene.drivable_area[int((roof-.12)*h):int(roof*h)]
                    mid = band.shape[1]//2
                    side = 1 if band[:, mid:].mean() > band[:, :mid].mean() else -1
                steer = side*.75
                until = now+self.d["reverse_seconds"]
                reverse = self.recovery_reverse(scene, speed, steer, until, demand_stall)
                if reverse is None and demand_stall:
                    steer = -steer
                    reverse = self.recovery_reverse(scene, speed, steer, until, stalled=True)
                if reverse:
                    self.reverse_from_demand = demand_stall
                    self.demand_since = None
                    self.reverse_attempts += 1
                    self.last_throttle = self.stall_since = self.reassess_at = None
                    self.pulses = 0
                    self.reverse_until, self.reverse_steer = until, steer
                    return reverse
            if self.choice is not None:
                self.failed.add(self.choice)
            self.last_throttle = self.stall_since = None
            self.pulses = 0
            if retry:
                return stop("stuck_unrecoverable")
            return stop("no_progress")
        if front_blocked:
            return stop("pedestrian", Corridor.BLOCKED)
        if close_object:
            return stop("close_obstacle", Corridor.BLOCKED)

        junction=self.junction_motion(scene,nav,speed,now,following,candidates,speed_estimated)
        if junction is not None:
            if can_reverse and speed<=2 and junction.target>=10:
                if self.demand_since is None:
                    self.demand_since=now
            else:
                self.demand_since=None
            if self.junction_side is not None:
                self.road_side=self.junction_side
            self.diagnostics.update(state="CONFIRMED" if junction.clear_corridor else "UNKNOWN",
                                    reason=junction.reason,selected=self.junction_side,
                                    junction_frames=self.junction_frames)
            return junction

        if (self.center_acquired and following and not self.strict_corridor
                and nav.has_route_line and nav.curvature<.15
                and (nav.gps_angle is None or abs(nav.gps_angle)<.25)
                and candidates[0].state!=Corridor.BLOCKED and short_forward_ground(scene)):
            self.demand_since=None  # No collision inferred from a perception stop.
            self.diagnostics.update(state="CONFIRMED",reason="short_horizon_follow",selected=0)
            self.choice=0
            return Motion(min(6.,self.d["max_speed"]),0.,"short_horizon_follow",True)

        short_return = False
        if edge:
            if mode == "join_road":
                # Far asphalt above the roof cannot bridge a newly missing
                # near-ground cross-section beside the body.
                near_access = parking_side_candidate(scene, return_side)
                if near_access.state != Corridor.CONFIRMED:
                    return stop("no_confirmed_exit", near_access.state)
            available.intersection_update({0, return_side})
            available.discard(return_side)
            if candidates[1 if return_side < 0 else 2].state != Corridor.BLOCKED:
                if curved_pavement(scene, return_side):
                    available.add(return_side)
                elif curved_pavement(scene, return_side, reach=.45):
                    short_return = True
                    available.add(return_side)
            if 0 in available and not curved_pavement(scene, 0, reach=.45):
                available.discard(0)
        elif following and not parking_access and lane and abs(offset) > .15:
            available.discard(-int(np.sign(offset)))
        # A safety stop with no forward witness must not disable bounded
        # repositioning forever. Require earlier travel and visible rear ground;
        # unlike collision recovery this never overrides unknown rear evidence.
        if (following and not available and can_reverse and not speed_estimated
                and speed <= 2 and self.had_forward_motion):
            if self.unknown_exit_since is None:
                self.unknown_exit_since = now
            elif now-self.unknown_exit_since >= self.d["unknown_exit_recovery_s"]:
                if self.reverse_attempts >= self.d["max_reverse_attempts"]:
                    self.exhausted = True
                    return stop("stuck_unrecoverable")
                side = -int(np.sign(desired)) if abs(desired) >= .35 else self.road_side or 1
                until = now+self.d["reverse_seconds"]
                reverse = self.recovery_reverse(scene, speed, side*.65, until, stalled=False)
                if reverse is not None:
                    self.reverse_attempts += 1
                    self.reverse_until, self.reverse_steer = until, side*.65
                    self.reverse_from_demand = False
                    self.unknown_exit_since = None
                    return reverse
        else:
            self.unknown_exit_since = None
        self.diagnostics["unknown_exit_seconds"] = (0. if self.unknown_exit_since is None
                                                    else now-self.unknown_exit_since)
        confirmed_failed = bool(available & self.failed)
        available -= self.failed
        if len(self.failed) >= 2 or not available:
            blocked = any(c.state == Corridor.BLOCKED for c in candidates)
            return stop("stuck_unrecoverable" if len(self.failed) >= 2 or confirmed_failed else "no_confirmed_exit",
                        Corridor.BLOCKED if blocked else Corridor.UNKNOWN)

        # Keep a confirmed choice while it remains feasible. GPS only ranks
        # admissible alternatives; a checkpoint bearing never opens a corridor.
        fork = (not appearance_access and scene.lane is not None and abs(scene.lane.lane_offset) <= .15 and scene.lane.lane_offset*desired >= 0 and nav.has_route_line
                and abs(desired) >= .35 and self.branch_ahead(scene.drivable_area, desired))
        route_side = int(np.sign(desired))
        if behind and following and lane and abs(offset) <= .25 and 0 in available:
            fork = False
            self.choice = 0
        if fork and route_side in available and (self.choice == 0 or self.choice not in available):
            available.intersection_update({route_side})
        if not self.strict_corridor and not appearance_access and 0 in available and not fork and following:
            self.choice = 0
        if self.choice not in available:
            aim = offset if following and not fork else desired
            preferred = 0 if 0 in available else min(available, key=lambda d: (abs(d-aim), d))
            if self.pending != preferred:
                self.pending = preferred
                self.confirmations = 0
            self.choice = None
            self.confirmations += 1
            if ((self.strict_corridor or parking_access) and self.confirmations < 3
                    and not (preferred==0 and self.center_acquired and not self.strict_corridor)):
                self.diagnostics["reason"] = "confirming_exit"
                return Motion(reason="confirming_exit")
            self.choice = preferred

        direction = self.choice
        steer = direction*.65
        reason = "join_road"
        target = min(self.d["yard_speed"], 14 if direction else 16)
        if mode == "uturn":
            reason, target = "uturn_forward", 12
        elif mode == "pump":
            reason, target = "pump_approach", self.d["pump_speed"]
        elif mode == "drive" and scene.lane:
            reason = "pass" if direction else "navigate"
            if not direction:
                gps = nav.gps_angle if nav.has_route_line and nav.gps_angle is not None else 0.
                branch = fork and route_side in available
                steer = self.road_steering(scene, gps, branch)
                # The confirmed central tube constrains lateral deflection.
                steer = float(np.clip(steer, -.25, .25))
                severity = abs(scene.lane.lane_offset) if abs(scene.lane.lane_offset) > .35 else 0.
                target = min(60., self.d["max_speed"])*(1-self.d["turn_slowdown"]*max(severity, .5 if branch else 0))
        if direction == 0 and following and (mode == "join_road" or lane is None):
            if lane:
                steer = float(np.clip(self.road_steering(scene, desired, False), -.35, .35))
            else:
                h, w = scene.drivable_area.shape
                roof = scene.ego_mask[1]
                _, xs = np.nonzero(scene.drivable_area[int((roof-.12)*h):int(roof*h)])
                steer = float(np.clip(2*xs.mean()/w-1, -.35, .35)) if xs.size else 0.
        if following and fork and direction == route_side:
            steer = float(np.clip(.38*direction*self.d["offset_weight"] + self.road_steering(scene, desired, True), -.55, .55))
        if (following and direction and lane and direction*offset > 0 and not fork
                and candidates[0].state != Corridor.BLOCKED):
            steer = float(np.clip(self.road_steering(scene, 0., False), -.55, .55))
        if edge:
            limit = .18 if short_return else .55
            blend = min(1., (abs(offset)-self.d["edge_return_offset"])/.10)
            steer = float(np.clip(offset*self.d["offset_weight"]*blend, -limit, limit)) if return_side in available else 0.
            target = min(target, 10 if short_return else self.d["yard_speed"])
        elif following and not parking_access and abs(steer) > .15 and not curved_pavement(scene, int(np.sign(steer))):
            # A centered clear strip permits going straight, not turning through an edge.
            if 0 not in available:
                return stop("no_confirmed_exit")
            steer = 0.
            target = min(target, self.d["yard_speed"])
        # A larger target offset must not erase the correction just before
        # the edge band. Feasibility above constrains the actual asphalt path.
        if parking_access:
            if any(c.direction == direction and c.reason == "appearance_supported_side_tube" for c in access):
                target = min(target, 8.)
            steer = direction*.45
            if (self.had_forward_motion and not fork and abs(desired) < .35
                    and now >= self.junction_until):
                steer = direction*.18
                self.diagnostics["gentle_access_steer"] = True
            target = min(target, self.d["parking_access_speed"])
        if not nav.has_route_line:
            target = min(target, self.d["yard_speed"])
        if nav.near_checkpoint:
            target = min(target, self.d["approach_speed"])
        target = min(target, self.d["max_speed"], 14 if speed_estimated else target)
        if behind and following:
            target = min(target, 20.)
            if direction == 0 and lane and abs(offset) <= .25:
                steer = self.d["offset_weight"]*offset
        if appearance_access:
            target = min(target, 10.)
            steer = 0.  # Only the verified tube may guide slow access.
            if candidates[0].reason=="connected_forward_access":
                path=connected_forward_access(scene)
                if path is not None:
                    steer=float(np.clip(3*(2*path[-1][0]/480-1),-.18,.18))
                    target=min(target,8.)
                    self.diagnostics["access_path"]=path
            reason = "appearance_supported_access"
        if scene.rear_view_tracked:
            target = min(target, 10.)
        if scene.refined_road_ratio > 0:
            target = min(target, 16.)
        if (following and lane and abs(lane.lane_offset) < STEER_DEAD_ZONE
                and abs(lane.lane_heading) > .6):
            # A centered offset plus a very oblique heading is weak geometry,
            # not evidence for accelerating immediately to cruise.
            target = min(target,self.d["yard_speed"])
            self.diagnostics["heading_uncertain"] = True
        if now < self.junction_until:
            target = min(target,self.d["junction_speed"])
        if can_reverse and speed <= 2 and target >= 10:
            if self.demand_since is None:
                self.demand_since = now
        else:
            self.demand_since = None
        self.diagnostics.update(state="CONFIRMED", reason=reason, selected=direction)
        if hud.destination and hud.destination.metres is not None and hud.destination.metres <= 10:
            target = min(target, 10.)
        # A gentle side tube along the SAME straight is not a new road.
        same_road=(following and not fork and nav.has_route_line and nav.curvature<.15
                   and (nav.gps_angle is None or abs(nav.gps_angle)<.25))
        self.center_acquired = direction==0 or (self.center_acquired and same_road)
        return Motion(target, steer, reason, True)
