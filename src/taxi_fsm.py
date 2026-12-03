"""Taxi mission state. One observation produces at most one UI operation."""
from collections import deque
from dataclasses import dataclass
from enum import StrEnum


class State(StrEnum):
    PAUSED = "PAUSED"
    CALIBRATE = "CALIBRATE"
    COMPLETE = "COMPLETE"
    TAKE_ORDER = "TAKE_ORDER"
    DRIVE_TO_PICKUP = "DRIVE_TO_PICKUP"
    PICKUP = "PICKUP"
    DRIVE_TO_DROPOFF = "DRIVE_TO_DROPOFF"
    REPAIR = "REPAIR"
    REFUEL = "REFUEL"


@dataclass(frozen=True)
class Intent:
    motion: str = "stop"
    action: str | None = None
    pump_x: float | None = None
    turn_direction: int = 0


@dataclass(frozen=True)
class OrderEvent:
    order_id: int
    stage: str
    observed: float  # active mission clock, same domain as update(now)
    server_second: int | None = None
    amount: int | None = None


class TaxiFSM:
    def __init__(self, config):
        self.d = config["driving"]
        self.t = config["timing"]
        self.h = config["hud"]
        self.state = State.CALIBRATE
        self.preflight = config["preflight"]
        self.calibrate_blockers = ()
        self.control_ready = False
        self.ready_frames = 0
        self.last_ready = None
        self.resume_stage = None
        self.phase = "open"
        self.since = 0.
        self.repair_after = self.fuel_after = 0.
        self.saved = None
        self.job = None
        self.pump_x = None
        self.missing_since = None
        self.old_route = None
        self.route_was_clear = False
        self.moving_seconds = 0.
        self.last_moving = None
        self.arrival_armed = False
        self.behind_since = None
        self.turn_direction = 0
        self.uturn_after = 0.
        self.order_line_seen = False
        self.order_id = 0
        self.personal_work_attempted = False
        self.stopped = False
        self.safety = config["supervision"]
        self.hp_samples = deque()
        self.vital_stamp = None
        self.vital_counts = {}
        self.damage_baseline = None
        self.paid_orders = 0
        self.paid_order = None
        self.foot_active = False
        self.foot_since = 0.
        self.stationary_frames = 0
        self.foot_frames = 0
        self.step_count = 0
        self.best_distance = None
        self.last_progress = 0.
        self.refuel_enabled = config["refuel"]["enabled"]
        self.fuel_due = False
        self.pause_reason = None
        self.camera = config["camera"]
        self.reset_camera()
        self.road_frames = 0
        self.engine_frames = 0
        self.engine_stamp = None
        self.engine_confirmed = False
        self.engine_uncertain_since = None
        self.engine_wait = None
        self.engine_attempted_order = None
        self.camera_calibrated = False
        self.camera_realignments = 0
        self.route_only = False
        self.route_arrival_frames = 0
        self.route_arrival_stamp = None
        self.camera_loss_frames = 0
        self.rear_lights_missing_since = None

    def engine_guard(self, hud, speed, now, input_ready):
        if self.foot_active:
            return None
        leg = "recipient" if self.state == State.DRIVE_TO_DROPOFF else "sender"
        if (self.engine_wait is None and hud.destination and hud.destination.leg == leg and hud.destination.metres is not None
                and hud.destination.metres <= 10):
            return None  # The reference legitimately stops the engine at the recipient.
        if self.engine_stamp is None or not 0 < now-self.engine_stamp <= .6:
            self.engine_frames = 0
            self.engine_uncertain_since = None
        self.engine_stamp = now
        if self.engine_wait is not None:
            self.engine_frames = self.engine_frames+1 if hud.engine_running is True else 0
            if self.engine_frames >= 3:
                self.engine_wait = None
                self.engine_confirmed = True
                self.engine_frames = 0
                return None
            if now-self.engine_wait >= 5.:
                return self.pause("engine_start_unconfirmed")
            return Intent("engine_check")
        if hud.engine_running is not False:
            self.engine_frames = 0
            self.engine_uncertain_since = None
            if hud.engine_running is True:
                self.engine_confirmed = True
            return None
        if self.engine_confirmed:
            # Grey is an ambiguous HUD observation, not proof of a stalled
            # engine. Never toggle /en after a confirmed running observation.
            if self.engine_uncertain_since is None:
                self.engine_uncertain_since = now
            if now-self.engine_uncertain_since >= 2.:
                return self.pause("engine_state_uncertain")
            return Intent("engine_check")
        self.engine_frames = self.engine_frames+1 if speed == 0 and not hud.dialog_open else 0
        if self.engine_frames >= 3 and input_ready:
            if self.engine_attempted_order == self.order_id:
                return self.pause("engine_state_uncertain")
            self.engine_attempted_order = self.order_id
            self.engine_wait = now
            self.engine_frames = 0
            return Intent("engine_check", "engine")
        return Intent("engine_check")

    def pause(self, reason):
        if self.state != State.PAUSED:
            self.invalidate()
            self.state, self.phase = State.PAUSED, "stop"
            self.pause_reason = reason
        return Intent(self.pause_reason)

    def resume(self):
        if self.state == State.PAUSED:
            self.state, self.phase = State.CALIBRATE, "check"
            self.pause_reason = None
            self.vital_stamp = None

    def vital_issue(self, hud, now, speed):
        if self.foot_active or now == self.vital_stamp:
            return None
        if self.vital_stamp is None or not 0 < now-self.vital_stamp <= self.preflight["max_gap"]:
            self.vital_counts.clear()
            self.hp_samples.clear()
            self.damage_baseline = None
        self.vital_stamp = now
        hp = hud.health
        needs_repair = self.control_ready and self.state != State.CALIBRATE and hp is not None and hp < self.d["repair_threshold"]
        self.vital_counts["repair"] = self.vital_counts.get("repair", 0)+1 if needs_repair else 0
        moving = speed is not None and speed > 0 and self.state != State.CALIBRATE
        if moving and hp is not None:
            while self.hp_samples and now-self.hp_samples[0][0] > self.safety["damage_window_s"]:
                self.hp_samples.popleft()
            if self.damage_baseline is None:
                self.damage_baseline = max((v for _, v in self.hp_samples), default=hp)
            drop = self.damage_baseline-hp > self.safety["damage_drop"] + 1e-9
            self.hp_samples.append((now, hp))
        else:
            self.hp_samples.clear()
            drop = False
        if not drop:
            self.damage_baseline = None
        for reason, active in (("low_hp", hp is not None and hp < self.safety["hp_critical"]),
                               ("fuel_critical", hud.fuel is not None and hud.fuel <= self.safety["fuel_critical"]),
                               ("damage_stop", drop)):
            self.vital_counts[reason] = self.vital_counts.get(reason, 0)+1 if active else 0
            if self.vital_counts[reason] >= self.safety["vital_frames"]:
                return reason
        if hud.fuel is not None:
            if hud.fuel <= self.safety["fuel_low_after_order"]:
                self.fuel_due = True
            elif self.state == State.REFUEL or (self.state == State.CALIBRATE and
                    (not self.resume_stage or self.resume_stage[0] in (State.TAKE_ORDER, State.COMPLETE))):
                self.fuel_due = False
        if self.vital_counts.get("fuel_critical", 0):
            return None  # Allow the five-frame critical check to determine the pause reason.
        initial_refuel = self.refuel_enabled and self.state == State.TAKE_ORDER and self.order_id == 0
        if self.fuel_due and self.state in (State.TAKE_ORDER, State.COMPLETE) and not initial_refuel:
            return "fuel_low_after_order"
        return None

    def invalidate(self):
        if self.state != State.CALIBRATE:
            self.resume_stage = (self.state, self.phase)
            self.state, self.phase = State.CALIBRATE, "check"
        self.ready_frames = 0
        self.last_ready = None
        self.control_ready = False
        self.last_moving = None
        self.road_frames = 0

    def stationary_hud(self, hud, speed):
        return speed == 0

    @property
    def order_menu_active(self):
        return self.state == State.TAKE_ORDER and self.phase in (
            "select_delivery", "start_delivery", "confirm", "retry",
            "personal_work_wait", "personal_work_closed")

    def calibrate(self, hud, speed, now, camera_issue, lane_offset, input_ready, near_axis=False):
        if camera_issue is None:
            self.camera_loss_frames = 0
        blockers = []
        if not input_ready:
            blockers.append("input_not_ready")
        if speed != 0:
            blockers.append("speed_unreadable" if speed is None else "moving")
        if hud.dialog_open:
            blockers.append("dialog_open")
        if camera_issue:
            blockers.append(camera_issue)
        self.calibrate_blockers = tuple(blockers)
        valid = not blockers
        if self.last_ready is None or not 0 < now-self.last_ready <= self.preflight["max_gap"]:
            self.ready_frames = 0
        self.ready_frames = self.ready_frames+1 if valid else 0
        self.last_ready = now if valid else None
        if hud.dialog_open:
            if input_ready and speed == 0 and now >= getattr(self, "menu_close_after", float("-inf")):
                self.menu_close_after = now+.8
                if self.resume_stage and self.resume_stage[0] == State.TAKE_ORDER:
                    self.resume_stage = State.TAKE_ORDER, "open"
                return Intent(action="close_menu")
            return Intent("calibrate")
        if valid and lane_offset is not None and abs(lane_offset) <= .20:
            self.next_camera_attempt = max(self.next_camera_attempt, now+self.camera["settle_seconds"])
        if camera_issue and input_ready and speed == 0 and not hud.dialog_open:
            return self.camera_guard(camera_issue, now, lane_offset, near_axis)
        if self.ready_frames >= self.preflight["frames"]:
            self.control_ready = True
            self.camera_calibrated = True
            self.camera_loss_frames = 0
            self.reset_camera()
            state, phase = self.resume_stage or (State.TAKE_ORDER, "open")
            self.resume_stage = None
            if state in (State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF) and phase == "open":
                phase = "JOIN_ROAD"
            self.enter(state, now, phase)
            if state == State.TAKE_ORDER and phase == "open" and not self.fuel_due:
                self.order_line_seen = hud.nav.has_route_line
                return self.phase_to("select_delivery", now, "/cmenu")
        return Intent("calibrate")

    def reset_camera(self):
        self.camera_pitch_active = False
        self.camera_observed_aspect = None
        self.camera_pitch_sign = getattr(self,"camera_pitch_sign",1)
        self.camera_pitch_attempts = 0
        self.camera_pitch_previous = None
        self.camera_pitch_reversed = False
        self.camera_pitch_missing_since = None
        self.camera_unknown_since = None
        self.camera_phase = "CHECK"
        self.camera_attempts = self.camera_good_frames = 0
        self.next_camera_attempt = self.view_ready_at = float("-inf")
        self.cycle_view_now = False

    def begin_camera_check(self, *, pitch=False):
        self.camera_calibrated = False
        self.camera_loss_frames = 0
        self.rear_lights_missing_since = None
        self.reset_camera()
        self.camera_pitch_active = pitch
        if self.camera["auto_align"]:
            self.camera_phase = "CAMERA_ALIGN"

    def camera_observation_gap(self, now):
        if self.camera_phase == "CAMERA_ALIGN":
            self.camera_good_frames = 0
            self.next_camera_attempt = max(self.next_camera_attempt, now+self.camera["settle_seconds"])

    def camera_guard(self, issue, now, lane_offset=None, near_axis=False, *, body_aspect=None):
        aspect = body_aspect if body_aspect is not None else self.camera_observed_aspect
        if issue == "camera_pitch_low" and not self.camera_calibrated:
            self.camera_pitch_active = True
        issue = self.camera_working_issue(issue,aspect)
        self.cycle_view_now = False
        if self.camera_calibrated:
            self.camera_loss_frames = self.camera_loss_frames+1 if issue else 0
            if issue != "rear_lights_unconfirmed":
                self.rear_lights_missing_since = None
            if issue:
                # Once driving has been authorized, loss of visual evidence
                # must stop the car, not start another blind camera orbit.
                if issue == "rear_lights_unconfirmed":
                    if self.rear_lights_missing_since is None:
                        self.rear_lights_missing_since = now
                    expired = now-self.rear_lights_missing_since >= self.camera["rear_lights_timeout_seconds"]
                else:
                    expired = self.camera_loss_frames >= 3
                if expired:
                    if issue in ("rear_axis_left", "rear_axis_right", "camera_pitch_low") and self.camera_realignments < 2:
                        self.camera_realignments += 1
                        # Preserve order/leg; CALIBRATE first waits for fresh
                        # zero speed, then permits the bounded camera worker.
                        self.invalidate()
                        self.begin_camera_check(pitch=issue == "camera_pitch_low")
                        return Intent("camera_align")
                    return self.pause("camera_misaligned")
                return Intent("camera_align")
        if not self.camera["auto_align"]:
            return None
        if self.camera_phase == "FAILED":
            return Intent("camera_misaligned")
        if now < self.view_ready_at:
            return Intent("camera_align")
        if self.camera_pitch_attempts and issue not in (None,"camera_pitch_low"):
            # A pitch correction must never turn into a blind horizontal orbit.
            if self.camera_pitch_missing_since is None:
                self.camera_pitch_missing_since = now
            if now-self.camera_pitch_missing_since >= 2.:
                return self.pause("camera_pitch_unconfirmed")
            return Intent("camera_align")
        self.camera_pitch_missing_since = None
        if issue == "rear_axis_unconfirmed":
            # Rear lamps already establish the rear hemisphere. An unknown
            # silhouette supplies NO direction for further rotation.
            self.camera_good_frames = 0
            if self.camera_unknown_since is None:
                self.camera_unknown_since = now
            if now-self.camera_unknown_since >= (3. if self.camera_realignments else 1.):
                return self.pause("camera_axis_unconfirmed")
            return Intent("camera_align")
        self.camera_unknown_since = None
        if issue is None:
            if self.camera_phase == "CAMERA_ALIGN":
                self.next_camera_attempt = now+self.camera["settle_seconds"]
                self.camera_good_frames += 1
                if self.camera_good_frames < 3:
                    return Intent("camera_align")
            self.reset_camera()
            return None
        if issue == "camera_pitch_low":
            self.camera_good_frames = 0
            self.camera_phase = "CAMERA_ALIGN"
            if now < self.next_camera_attempt:
                return Intent("camera_align")
            if self.camera_pitch_attempts >= self.camera["pitch_attempts"] or aspect is None:
                return self.pause("camera_pitch_unconfirmed")
            if self.camera_pitch_previous is not None and not self.camera_pitch_reversed:
                improvement = self.camera_pitch_previous-aspect
                if improvement < -.04 or (self.camera_pitch_attempts >= 2 and improvement < .015):
                    self.camera_pitch_sign *= -1
                    self.camera_pitch_reversed = True
            self.camera_pitch_previous = aspect
            self.camera_pitch_attempts += 1
            self.camera_attempts += 1
            self.next_camera_attempt = now+self.camera["settle_seconds"]
            return Intent("camera_align","camera_pitch_positive" if self.camera_pitch_sign > 0 else "camera_pitch_negative")
        self.last_moving = self.behind_since = None
        self.road_frames = self.camera_good_frames = 0
        self.camera_phase = "CAMERA_ALIGN"
        if now < self.next_camera_attempt:
            return Intent("camera_align")
        if self.camera_attempts >= self.camera["max_attempts"]:
            self.camera_phase = "FAILED"
            return self.pause("camera_misaligned")
        self.camera_attempts += 1
        # A bad view needs only a short search pause. Candidate confirmation
        # and observation gaps retain the longer settling delay above.
        pause = self.camera["settle_seconds"] if self.camera["mode"] == "hood" else self.camera["search_pause_seconds"]
        self.next_camera_attempt = now+pause
        if self.camera["mode"] == "hood":
            self.cycle_view_now = True
            self.view_ready_at = self.next_camera_attempt
            return Intent("camera_align", "cycle_camera")
        if issue in ("rear_axis_left", "rear_axis_right"):
            self.next_camera_attempt = now+self.camera["settle_seconds"]
            return Intent("camera_align", "camera_axis_left" if issue.endswith("left") else "camera_axis_right")
        fine = near_axis or (issue not in ("oblique_ego_view", "rear_lights_unconfirmed")
                and lane_offset is not None and abs(lane_offset) <= .35)
        return Intent("camera_align", "camera_fine" if fine else "camera_coarse")

    def camera_working_issue(self, issue, aspect):
        if issue is None and self.camera_pitch_active and aspect is None:
            return "rear_axis_unconfirmed"
        if (issue is None and self.camera_pitch_active and aspect is not None
                and aspect > self.camera["pitch_target_aspect"]):
            return "camera_pitch_low"
        return issue

    def phase_to(self, phase, now, action=None):
        self.phase, self.since = phase, now
        return Intent(action=action)

    def remember_route(self, nav):
        self.old_route = nav
        self.route_was_clear = nav.gps_angle is None and not nav.has_route_line

    def new_route_visible(self, nav):
        if nav.gps_angle is None and not nav.has_route_line:
            self.route_was_clear = True
            return False
        previous = self.old_route
        return (self.route_was_clear or previous is None
                or (nav.has_route_line and not previous.has_route_line)
                or (nav.gps_angle is not None and (previous.gps_angle is None
                    or abs(nav.gps_angle-previous.gps_angle) > self.h["route_change"]))
                or (nav.route_bits ^ previous.route_bits).bit_count() >= self.h["route_changed_tiles"])


    def enter(self, state, now, phase="open"):
        self.state = state
        self.behind_since = None
        self.last_moving = None
        if state in (State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF):
            self.moving_seconds = 0.
            self.arrival_armed = False
        self.missing_since = None
        return self.phase_to(phase, now)

    @property
    def vital_service(self):
        if self.state == State.REPAIR:
            return "health"
        if self.state == State.REFUEL and self.phase in ("fill", "restart"):
            return "fuel"
        return None

    @property
    def on_delivery_leg(self):
        return self.state in (State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF) and self.phase in ("open", "JOIN_ROAD")

    def observe_motion(self, speed, now):
        if speed is None or speed <= 0:
            self.last_moving = None
            return
        if self.last_moving is not None:
            self.moving_seconds += now - self.last_moving
        self.last_moving = now
        if speed >= 10 or self.moving_seconds >= 3.0:
            self.arrival_armed = True

    def drive_intent(self, nav, on_road, now, speed):
        established = self.phase == "open" and self.road_frames >= 3
        if not (on_road and (nav.has_route_line or established)):
            self.road_frames = 0
            if self.phase != "JOIN_ROAD":
                self.phase_to("JOIN_ROAD", now)
            self.behind_since = None
            return Intent("join_road")
        if self.phase == "JOIN_ROAD":
            self.road_frames = self.road_frames + 1 if speed is not None and speed >= 3 else 0
            if now - self.since < 2. or self.road_frames < 3:
                return Intent("join_road")
            self.phase_to("open", now)
        angle = nav.gps_angle
        if angle is None or abs(angle) < .85:
            self.behind_since = None
        elif self.behind_since is None:
            self.behind_since = now
        elif now >= self.uturn_after and now - self.behind_since > 2.5:
            self.phase_to("UTURN", now)
            self.last_moving = None
            self.turn_direction = 1 if angle > 0 else -1
            self.behind_since = None
            return Intent("uturn", turn_direction=self.turn_direction)
        return Intent("drive")

    def update(self, hud, speed, now, *, on_road=True, event=None, stop=False, accepted=False, camera_issue=None, lane_offset=None, near_axis=False, input_ready=True, fresh=True, vital_time=None, camera_body_aspect=None):
        self.camera_observed_aspect = camera_body_aspect
        camera_issue = self.camera_working_issue(camera_issue,camera_body_aspect)
        self.stopped |= stop
        if self.stopped:
            self.control_ready = False
            return Intent()
        if self.state == State.PAUSED:
            return Intent(self.pause_reason)
        if not self.camera["auto_align"]:
            camera_issue = None
        issue = self.vital_issue(hud, now if vital_time is None else vital_time, speed) if fresh else None
        if issue:
            return self.pause(issue)
        if self.vital_counts.get("fuel_critical", 0):
            return Intent()
        if (self.refuel_enabled and fresh and self.fuel_due and self.control_ready and self.state == State.TAKE_ORDER
                and self.phase == "open" and input_ready and speed == 0 and not camera_issue):
            self.job = State.TAKE_ORDER
            self.enter(State.REFUEL, now)
        if self.state == State.COMPLETE:
            self.resume_stage = None
            self.state = State.CALIBRATE
            self.invalidate()
        if self.phase == "open" and self.on_delivery_leg and self.road_frames >= 3 and lane_offset is not None:
            on_road = True
        ordering = self.state == State.TAKE_ORDER
        bad_hud = not self.stationary_hud(hud, speed)
        servicing = (ordering and self.phase == 'open' and self.control_ready and input_ready and speed == 0
                     and hud.health is not None and hud.fuel is not None and
                     ((hud.health < self.d['repair_threshold'] and now >= self.repair_after) or
                      (self.refuel_enabled and hud.fuel < self.d['fuel_threshold'] and now >= self.fuel_after)))
        if fresh and self.control_ready and self.camera_calibrated and self.on_delivery_leg:
            # A transient rear-lamp miss must not turn a moving delivery into
            # stationary CALIBRATE. Release motion now, resume this same leg
            # on a good frame; persistent bad views still latch a safe pause.
            camera_intent = self.camera_guard(camera_issue, now, lane_offset, near_axis)
            if camera_intent:
                return camera_intent
        if not fresh or (self.control_ready and camera_issue and not self.order_menu_active) or (ordering and not servicing and
                (not self.control_ready or bad_hud or not input_ready)):
            self.invalidate()
        if not fresh:
            return Intent("calibrate")
        if self.state == State.CALIBRATE:
            return self.calibrate(hud, speed, now, camera_issue, lane_offset, input_ready, near_axis)
        if self.camera_phase == "FAILED":
            return Intent("camera_misaligned")
        confirmed = (event is not None and self.order_id > 0 and event.order_id == self.order_id
                     and self.since <= event.observed <= now and now-event.observed <= 1.)
        stopped = speed is not None and speed <= 1
        if (self.state != State.REPAIR and hud.health is not None
                and self.vital_counts.get("repair", 0) >= self.safety["vital_frames"] and now >= self.repair_after):
            self.saved = self.state, "open" if self.phase == "UTURN" else self.phase, now-self.since
            self.enter(State.REPAIR, now)
        if self.state == State.REPAIR:
            if self.phase == "open":
                if stopped:
                    self.repair_after = now+self.t["repair_cooldown"]
                    return self.phase_to("wait", now, "/repaircar")
            elif now-self.since >= self.t["menu_delay"]:
                self.state, self.phase, elapsed = self.saved
                self.since = now-elapsed
            return Intent()

        age = now-self.since
        nav = hud.nav
        visible = nav.gps_angle is not None
        if self.state == State.REFUEL:
            if self.phase in ("navigate", "queue"):
                camera_intent = self.camera_guard(camera_issue, now, lane_offset, near_axis)
                if camera_intent:
                    return camera_intent
            return self.refuel(hud, stopped, now, on_road)
        if self.state == State.TAKE_ORDER:
            if (event is not None and event.stage == "resumed_recipient"
                    and event.order_id == self.order_id+1 and self.phase in ("confirm", "retry")
                    and self.since <= event.observed <= now and now-event.observed <= 1.
                    and not hud.dialog_open):
                self.order_id += 1
                return self.enter(State.DRIVE_TO_DROPOFF, now, "JOIN_ROAD")
            appeared = nav.has_route_line and not self.order_line_seen
            if not hud.dialog_open:
                self.order_line_seen = nav.has_route_line
            after_start = self.phase in ("confirm", "retry")
            route_hint = (after_start and nav.has_route_line or
                          self.phase in ("select_delivery", "start_delivery") and appeared)
            if not hud.dialog_open and (after_start and accepted or route_hint):
                self.order_id += 1
                self.enter(State.DRIVE_TO_PICKUP, now, "JOIN_ROAD")
                self.road_frames = 0
                return (self.camera_guard(camera_issue, now, lane_offset, near_axis)
                        or self.engine_guard(hud, speed, now, input_ready)
                        or self.drive_intent(nav, on_road, now, speed))
            retry_ready = self.phase == "retry" and age >= self.t["empty_order_retry"]
            if (self.phase == "open" or retry_ready) and stopped:
                self.order_line_seen = hud.nav.has_route_line
                return self.phase_to("select_delivery", now, "/cmenu")
            if self.phase == "select_delivery" and age >= self.t["menu_step_delay"]:
                if hud.menu_kind == "taxi":
                    if hud.personal_work is False:
                        if self.personal_work_attempted:
                            return self.pause("personal_work_unconfirmed")
                        self.personal_work_attempted = True
                        return self.phase_to("personal_work_wait", now, "select_personal_work")
                    return self.phase_to("start_delivery", now, "select_delivery")
                if age >= self.t["order_retry"]:
                    return self.pause("taxi_menu_unconfirmed")
            if self.phase in ("personal_work_wait", "personal_work_closed") and age >= self.t["menu_step_delay"]:
                if not hud.dialog_open:
                    return self.phase_to("select_delivery", now, "/cmenu")
                if hud.menu_kind == "taxi" and self.phase == "personal_work_wait":
                    return self.phase_to("personal_work_closed", now, "close_menu")
                if age >= self.t["order_retry"]:
                    return self.pause("personal_work_confirmation_required")
            if self.phase == "start_delivery" and age >= self.t["menu_step_delay"]:
                if hud.menu_kind == "delivery_start":
                    return self.phase_to("confirm", now, "menu_enter")
                if age >= self.t["order_retry"]:
                    return self.pause("delivery_start_unconfirmed")
            if self.phase == "confirm" and age >= self.t["order_retry"]:
                return self.phase_to("retry", now, "close_menu" if hud.dialog_open else None)
            return Intent()
        # A scoped server receipt is independent of the motion/arrival timer.
        if (confirmed and event.stage in ("picked_up", "resumed_recipient")
                and self.state in (State.PICKUP, State.DRIVE_TO_PICKUP)):
            if self.route_only and event.stage == "picked_up" and self.arrival_armed:
                return self.pause("route_destination_reached")
            return self.enter(State.DRIVE_TO_DROPOFF, now, "JOIN_ROAD")
        if self.on_delivery_leg or self.phase == "UTURN":
            camera_intent = self.camera_guard(camera_issue, now, lane_offset, near_axis)
            if camera_intent:
                return camera_intent
        if self.phase == "UTURN":
            if not nav.has_route_line or nav.arrived_at_checkpoint or (visible and abs(nav.gps_angle) < .45):
                self.phase_to("open", now)
                self.uturn_after = now + 10.
                if self.camera["auto_align"] and not nav.arrived_at_checkpoint:
                    self.camera_phase = "CAMERA_ALIGN"
                    self.camera_good_frames = 1
                    return Intent("camera_align")
            else:
                return Intent("uturn", turn_direction=self.turn_direction)
        if self.on_delivery_leg:
            engine_intent = self.engine_guard(hud, speed, now, input_ready)
            if engine_intent:
                return engine_intent
            self.observe_motion(speed, now)
            if not self.arrival_armed:
                return self.drive_intent(nav, on_road, now, speed)
        destination = hud.destination
        expected_leg = "recipient" if self.state == State.DRIVE_TO_DROPOFF else "sender"
        metres = destination.metres if destination and destination.leg == expected_leg else None
        if confirmed and event.stage == "paid" and self.state == State.DRIVE_TO_DROPOFF:
            if self.paid_order != self.order_id:
                self.paid_order = self.order_id
                self.paid_orders += 1
            if self.route_only and self.arrival_armed:
                return self.pause("route_destination_reached")
            if not self.foot_active:
                self.control_ready = False
                return self.enter(State.COMPLETE, now)
        if self.foot_active:
            return self.foot_step(hud, now)
        if self.on_delivery_leg and metres is not None and metres <= 3:
            # A central marker warrants slowing down. Only a fresh stopped
            # reading can start the bounded wait for server confirmation.
            if not stopped:
                return Intent()
            if self.route_only:
                if self.route_arrival_stamp is None or not 0 < now-self.route_arrival_stamp <= self.preflight["max_gap"]:
                    self.route_arrival_frames = 0
                self.route_arrival_stamp = now
                self.route_arrival_frames += 1
                if self.route_arrival_frames >= 3:
                    return self.pause("route_destination_reached")
                return Intent()
            if self.state == State.DRIVE_TO_PICKUP:
                return self.enter(State.PICKUP, now, "wait")
            return self.phase_to("deliver", now)
        self.route_arrival_stamp = None
        self.route_arrival_frames = 0
        if self.state == State.PICKUP or self.phase == "deliver":
            pickup = self.state == State.PICKUP
            expected = "picked_up" if pickup else "paid"
            eligible = (not pickup and speed == 0 and metres in (1, 2, 3) and
                        hud.foot.porch and hud.foot.car_saved and hud.foot.vehicle_hud)
            self.stationary_frames = self.stationary_frames + 1 if eligible else 0
            if self.stationary_frames >= 3 and age >= .35:
                self.foot_since = self.last_progress = now
                self.foot_active = True
                self.step_count = self.foot_frames = self.stationary_frames = 0
                self.best_distance = metres
                return self.phase_to("verify_exit", now, "exit_enter")
            if age >= self.t["order_evidence_timeout"]:
                return self.pause(expected + "_unconfirmed")
            return Intent()
        return self.drive_intent(nav, on_road, now, speed)

    @property
    def expected_observation(self):
        if self.engine_wait is not None:
            return "green_engine_indicator"
        return {"verify_exit": "person_and_vehicle_hud_absent", "walk_to_recipient": "paid",
                "return_to_car": "own_car_near", "verify_seated": "vehicle_hud_restored",
                "deliver": "paid", "confirm": "order_accepted",
                "select_delivery": "taxi_menu_and_personal_work_state",
                "start_delivery": "delivery_start_button",
                "personal_work_wait": "personal_work_result",
                "personal_work_closed": "menu_closed"}.get(
                    self.phase, "picked_up" if self.state == State.PICKUP else None)

    def transition_reason(self, state, phase, event, intent):
        if (state, phase) == (self.state, self.phase):
            return None
        if event and event.order_id == self.order_id:
            return event.stage
        if self.phase in ("wait", "deliver") and state in (State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF):
            return "stopped_at_checkpoint"
        return intent.action or self.phase

    def foot_step(self, hud, now):
        view = hud.foot
        if now-self.foot_since > 18 or self.step_count >= 12:
            return self.pause("foot_interaction_unconfirmed")
        if self.phase == "verify_exit":
            self.foot_frames = self.foot_frames+1 if view.pedestrian and not view.vehicle_hud else 0
            if self.foot_frames >= 2:
                self.foot_frames = 0
                return self.phase_to("walk_to_recipient", now)
        elif self.phase == "walk_to_recipient":
            if self.paid_order == self.order_id:
                return self.phase_to("return_to_car", now)
            target = hud.destination
            if not target or target.leg != "recipient" or target.metres is None or view.vehicle_hud:
                return Intent()
            if target.metres < self.best_distance:
                self.best_distance, self.last_progress = target.metres, now
            if now-self.last_progress > 3:
                return self.pause("foot_no_progress")
            return self.walk(target.x, now)
        elif self.phase == "return_to_car":
            if view.car_x is None or view.vehicle_hud:
                return Intent()
            if view.car_close and view.pedestrian:
                self.foot_frames += 1
                if self.foot_frames >= 2:
                    self.foot_frames = 0
                    return self.phase_to("verify_seated", now, "exit_enter")
            else:
                self.foot_frames = 0
                return self.walk(view.car_x, now)
        elif self.phase == "verify_seated":
            self.foot_frames = self.foot_frames+1 if view.vehicle_hud and not view.pedestrian else 0
            if self.foot_frames >= 3:
                self.foot_active = self.control_ready = False
                return self.enter(State.COMPLETE, now)
        return Intent()

    def walk(self, x, now):
        if now-self.since < .25:
            return Intent()
        self.step_count += 1
        action = "look_left" if x < .43 else "look_right" if x > .57 else "walk_forward"
        return self.phase_to(self.phase, now, action)

    def refuel(self, hud, stopped, now, on_road):
        p, age = self.phase, now-self.since
        delay = self.t["menu_delay"]
        if p == "open" and stopped:
            self.remember_route(hud.nav)
            return self.phase_to("places", now, "/gps")
        if p == "places" and age >= delay:
            return self.phase_to("station", now, "nearest_places")
        if p == "station" and age >= self.t["menu_step_delay"]:
            return self.phase_to("confirm_gps", now, "menu_enter")
        if p == "confirm_gps":
            if hud.nav.has_route_line or (age >= delay and self.new_route_visible(hud.nav)):
                self.phase_to("navigate", now)
                return Intent("drive" if on_road else "join_road")
            if age >= self.t["order_retry"]:
                return self.phase_to("open", now)
        if p == "navigate":
            if hud.nav.near_checkpoint and (hud.pumps or hud.nav.arrived_at_checkpoint):
                return self.phase_to("queue", now)
            if not hud.nav.has_route_line and hud.nav.gps_angle is None:
                if self.missing_since is None:
                    self.missing_since = now
                if now-self.missing_since >= self.t["order_retry"]:
                    self.missing_since = None
                    return self.phase_to("open", now)
                return Intent()
            self.missing_since = None
            return Intent("drive" if on_road else "join_road")
        if p == "queue":
            free = [pump for pump in hud.pumps if not pump.occupied]
            if not free:
                self.pump_x = None
                return Intent()
            preferred = self.pump_x if self.pump_x is not None else .5
            pump = min(free, key=lambda spot: abs(spot.x-preferred))
            self.pump_x = pump.x
            if pump.y < self.h["pump_arrival_y"] or abs(pump.x-.5) > self.h["pump_align"]:
                return Intent("pump", pump_x=pump.x)
            if stopped:
                return self.phase_to("off", now, "engine")
        if p == "off" and age >= self.t["vehicle_action"]:
            return self.phase_to("dialog", now, "pump_interact")
        if p == "dialog" and age >= delay:
            return self.phase_to("fill", now, "full_tank")
        if p == "fill" and ((hud.fuel is not None and hud.fuel > self.d["full_fuel"])
                            or age >= self.t["refuel_timeout"]):
            if hud.fuel is None or hud.fuel <= self.safety["fuel_low_after_order"]:
                return self.pause("fuel_low_after_order")
            self.fuel_due = False
            self.fuel_after = now+self.t["refuel_retry"]
            self.pump_x = None
            return self.phase_to("restart", now, "engine")
        if p == "restart" and age >= self.t["vehicle_action"]:
            if self.job == State.TAKE_ORDER:
                return self.enter(self.job, now)
            self.remember_route(hud.nav)
            return self.phase_to("restore", now, "/cmenu")
        if p == "restore" and age >= delay:
            return self.phase_to("verify", now, "restore_job")
        if p == "verify":
            if self.new_route_visible(hud.nav) and not hud.nav.arrived_at_checkpoint and age >= delay:
                resume = State.DRIVE_TO_PICKUP if self.job == State.PICKUP else self.job
                return self.enter(resume, now)
            if age >= self.t["order_retry"]:
                return self.phase_to("restore", now, "/cmenu")
        return Intent()
