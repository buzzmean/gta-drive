"""Taxi mission state. One observation produces at most one UI operation."""
from dataclasses import dataclass
from enum import StrEnum


class State(StrEnum):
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


class TaxiFSM:
    def __init__(self, config):
        self.d = config["driving"]
        self.t = config["timing"]
        self.h = config["hud"]
        self.state = State.TAKE_ORDER
        self.phase = "open"
        self.since = 0.
        self.repair_after = self.fuel_after = 0.
        self.saved = None
        self.job = None
        self.pump_x = None
        self.missing_since = None
        self.old_route = None
        self.route_was_clear = False
        self.was_near = False
        self.moving_seconds = 0.
        self.last_moving = None
        self.arrival_armed = False
        self.pickup_attempt_at = None
        self.behind_since = None
        self.turn_direction = 0
        self.uturn_after = 0.
        self.road_frames = 0

    def phase_to(self, phase, now, action=None):
        self.phase, self.since = phase, now
        return Intent(action=action)

    def remember_route(self, nav):
        self.old_route = nav
        self.route_was_clear = nav.gps_angle is None

    def new_route_visible(self, nav):
        if nav.gps_angle is None:
            self.route_was_clear = True
            return False
        return (self.route_was_clear or self.old_route is None or self.old_route.gps_angle is None
                or abs(nav.gps_angle-self.old_route.gps_angle) > self.h["route_change"]
                or (nav.route_bits ^ self.old_route.route_bits).bit_count() >= self.h["route_changed_tiles"])

    def enter(self, state, now, phase="open"):
        self.state = state
        self.behind_since = None
        self.last_moving = None
        if state in (State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF):
            self.moving_seconds = 0.
            self.arrival_armed = False
        if state == State.TAKE_ORDER:
            self.pickup_attempt_at = None
        self.missing_since = None
        self.was_near = False
        return self.phase_to(phase, now)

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
        if not (nav.has_route_line and on_road):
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

    def update(self, hud, speed, now, *, access_blocked=False, on_road=True):
        stopped = speed is not None and speed <= 1
        if (self.state != State.REPAIR and hud.health is not None
                and hud.health < self.d["repair_threshold"] and now >= self.repair_after):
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

        if (self.state != State.REFUEL and now >= self.fuel_after and hud.fuel is not None
                and (hud.fuel < self.d["urgent_fuel"] or
                     (self.state == State.TAKE_ORDER and hud.fuel < self.d["fuel_threshold"]))):
            self.job = self.state
            self.enter(State.REFUEL, now)
        age = now-self.since
        nav = hud.nav
        visible = nav.gps_angle is not None
        if self.state == State.REFUEL:
            return self.refuel(hud, stopped, now)
        if self.state == State.TAKE_ORDER:
            if self.phase in ("confirm", "retry") and visible and not hud.dialog_open:
                self.enter(State.DRIVE_TO_PICKUP, now, "JOIN_ROAD")
                self.road_frames = 0
                return self.drive_intent(nav, on_road, now, speed)
            retry_ready = self.phase == "retry" and age >= self.t["empty_order_retry"]
            if (self.phase == "open" or retry_ready) and stopped:
                return self.phase_to("select_delivery", now, "/cmenu")
            if self.phase == "select_delivery" and age >= self.t["menu_step_delay"]:
                return self.phase_to("start_delivery", now, "select_delivery")
            if self.phase == "start_delivery" and age >= self.t["menu_step_delay"]:
                return self.phase_to("confirm", now, "menu_enter")
            if self.phase == "confirm" and age >= self.t["order_retry"]:
                return self.phase_to("retry", now, "close_menu" if hud.dialog_open else None)
            return Intent()
        if self.phase == "UTURN":
            if not nav.has_route_line or nav.arrived_at_checkpoint or (visible and abs(nav.gps_angle) < .45):
                self.phase_to("open", now)
                self.uturn_after = now + 10.
                self.was_near = False
            else:
                return Intent("uturn", turn_direction=self.turn_direction)
        if self.on_delivery_leg:
            self.observe_motion(speed, now)
            if not self.arrival_armed:
                return self.drive_intent(nav, on_road, now, speed)
        if self.state == State.DRIVE_TO_PICKUP:
            if self.was_near and visible and not nav.near_checkpoint:
                # The game accepted the pickup from the moving car.
                return self.enter(State.DRIVE_TO_DROPOFF, now)
            if self.was_near and not visible:
                self.remember_route(nav)
                return self.enter(State.PICKUP, now, "stop")
            self.was_near = nav.near_checkpoint
            if nav.arrived_at_checkpoint or (access_blocked and nav.near_checkpoint):
                self.remember_route(nav)
                return self.enter(State.PICKUP, now, "stop")
            return self.drive_intent(nav, on_road, now, speed)
        if self.state == State.PICKUP:
            changed = self.new_route_visible(nav) or (visible and not nav.near_checkpoint)
            attempt_finished = (self.pickup_attempt_at is not None
                                and now - self.pickup_attempt_at >= 6.0)
            if self.phase in ("stop", "wait", "verify") and (changed or attempt_finished):
                return self.enter(State.DRIVE_TO_DROPOFF, now)
            if self.phase == "stop" and stopped:
                return self.phase_to("wait", now)
            if self.phase == "wait":
                if self.pickup_attempt_at is None and stopped and age >= self.t["pickup_wait"]:
                    self.pickup_attempt_at = now
                    return self.phase_to("outside", now, "exit_enter")
            if self.phase == "outside" and age >= self.t["vehicle_action"]:
                return self.phase_to("unlock", now, "unlock")
            if self.phase == "unlock" and age >= self.t["menu_delay"]:
                return self.phase_to("reenter", now, "exit_enter")
            if self.phase == "reenter" and age >= self.t["vehicle_action"]:
                return self.phase_to("verify", now, "engine")
            return Intent()
        if self.on_delivery_leg:
            if nav.arrived_at_checkpoint or (self.was_near and not visible):
                return self.phase_to("deliver", now)
            self.was_near = nav.near_checkpoint
        if self.phase == "deliver":
            if nav.arrived_at_checkpoint:
                self.missing_since = None
            elif self.missing_since is None:
                self.missing_since = now
            if (stopped and self.missing_since is not None
                    and now-self.missing_since >= self.t["route_clear_delay"]):
                return self.enter(State.TAKE_ORDER, now)
            return Intent()
        return self.drive_intent(nav, on_road, now, speed)

    def refuel(self, hud, stopped, now):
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
            if self.new_route_visible(hud.nav) and age >= delay:
                self.phase_to("navigate", now)
                return Intent("drive")
            if age >= self.t["order_retry"]:
                return self.phase_to("open", now)
        if p == "navigate" and age >= delay:
            if hud.nav.near_checkpoint and (hud.pumps or hud.nav.arrived_at_checkpoint):
                return self.phase_to("queue", now)
            if hud.nav.gps_angle is None and age >= self.t["order_retry"]:
                return self.phase_to("open", now)
            return Intent("drive")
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
