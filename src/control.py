import ctypes
from contextlib import AbstractContextManager
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import monotonic

from .speedometer import SPEED_HOLD_SECONDS

RELEASED = frozenset()
SCAN_CODES = {"space": 0x39, "w": 0x11, "a": 0x1E, "s": 0x1F, "reverse": 0x1F, "d": 0x20,
              "enter": 0x1C, "esc": 0x01, "down": 0x50}
BRAKE_READING_TTL = .15
MIN_BRAKE_SPEED = 10
STEER_DEAD_ZONE = .08


class BrakeGuard:
    def __init__(self):
        self.started = None
        self.lowest = None
        self.blocked_until = float("-inf")

    def pressed(self, now, speed):
        self.started = now
        self.lowest = speed

    def released(self):
        self.started = self.lowest = None

    def observe(self, reading, previous, captured, now):
        if self.started is None or captured < self.started or reading is None:
            return
        if reading == previous or reading > self.lowest + 2:
            self.blocked_until = now + 1.5
        self.lowest = min(self.lowest, reading)

    def allowed(self, now):
        if self.started is not None and now >= self.started + 1.2:
            self.blocked_until = max(self.blocked_until, now + .25)
        return now >= self.blocked_until


class ScanKeyboard:
    def send(self, key, down):
        from pynput._util.win32 import INPUT, KEYBDINPUT, SendInput
        event = INPUT(type=INPUT.KEYBOARD)
        event.value.ki.wScan = SCAN_CODES[key]
        event.value.ki.dwFlags = KEYBDINPUT.SCANCODE | (0 if down else KEYBDINPUT.KEYUP)
        if key == "down":
            event.value.ki.dwFlags |= KEYBDINPUT.EXTENDEDKEY
        if SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError(f"SendInput failed for {key} ({'down' if down else 'up'})")


def keys_for(speed, target, steering, elapsed, *, lane_offset=None, fresh=True):
    keys = set()
    offset = abs(lane_offset) if lane_offset is not None else 0.
    if offset >= STEER_DEAD_ZONE and steering != 0 and speed != 0:
        if offset <= .35:
            steer_duty = .175 + .275 * (offset - STEER_DEAD_ZONE) / (.35 - STEER_DEAD_ZONE)
        else:
            steer_duty = min(.65, .45 + .20 * (offset - .35) / .65)
        if elapsed % .200 < .200 * steer_duty:
            keys.add("d" if steering > 0 else "a")
    if speed is None:
        return keys
    if target <= 0 or speed > target + 10:
        if fresh and speed >= MIN_BRAKE_SPEED:
            keys.add("s")
        return keys
    error = target-speed
    if error > 5:
        max_pulse = .080 if speed == 0 else .065
        pulse = min(max_pulse, .030 + .001 * max(0., error - 6))
        if elapsed % .275 < pulse:
            keys.add("w")
    return keys


@dataclass(frozen=True)
class Sample:
    captured: float
    speed: int | None
    last_valid: float
    target: float
    steering: float
    lane: float | None
    reason: str
    lane_missing_since: float | None = None
    da_ratio: float | None = None
    taxi_state: str = ""
    health: float | None = None
    fuel: float | None = None
    gps_angle: float | None = None
    backend: str = "SendInput"
    reverse_until: float = 0.
    reverse_limit: float = 5.

    frame_id: int = 0
    model_time: float = 0.
    rear_confirmed: bool = False
    stall_recovery: bool = False

    def current_speed(self, now):
        return self.speed if now <= self.last_valid + SPEED_HOLD_SECONDS else None


def drive_decision(sample, now, epoch, analog=False):
    speed = sample.current_speed(now)
    elapsed = now - epoch
    if sample.captured < epoch:
        return RELEASED, "waiting_frame" if elapsed <= SPEED_HOLD_SECONDS else "frame_timeout"
    if now > sample.captured + .6:
        return RELEASED, "frame_timeout"
    if sample.reason == "foot_interaction":
        return RELEASED, sample.reason
    if (sample.reason == "lane_lost" and sample.lane_missing_since is not None
            and now <= sample.lane_missing_since + .5):
        return RELEASED, "lane_grace"
    fresh = sample.last_valid == sample.captured and now <= sample.captured + BRAKE_READING_TTL
    if sample.reason in ("stuck_reverse", "uturn_reverse"):
        recent = speed is not None if sample.reason == "stuck_reverse" else fresh
        if (sample.rear_confirmed or (sample.stall_recovery and sample.reason == "stuck_reverse")) and sample.steering != 0 and recent and speed is not None and speed < sample.reverse_limit and now < sample.reverse_until:
            return {"reverse", "d" if sample.steering > 0 else "a"}, sample.reason
        return RELEASED, "recovery_stop"
    held_turn = sample.reason in ("uturn_forward", "exit_forward")
    pulse_time = elapsed if not analog else 0.
    keys = keys_for(speed, sample.target, sample.steering, pulse_time,
                    lane_offset=sample.steering if sample.taxi_state else sample.lane, fresh=fresh)
    if analog and speed is not None and sample.target > 0:
        # Continuous proportional throttle, independent of PWM phase; smaller
        # dead band avoids repeated 5 km/h launch/coast oscillations.
        keys.discard("w")
        if speed < sample.target-1 and "s" not in keys:
            keys.add("w")
        if abs(sample.steering) >= STEER_DEAD_ZONE:
            keys.add("d" if sample.steering > 0 else "a")
    if (sample.reason in ("red_light", "close_obstacle", "pedestrian", "no_confirmed_exit", "stuck_unrecoverable",
                          "camera_align", "camera_misaligned", "junction_path_lost", "junction_speed_unknown")
            and fresh and speed is not None and 0 < speed < MIN_BRAKE_SPEED):
        keys.add("space")
    if held_turn and speed is not None:
        keys.add("d" if sample.steering > 0 else "a")
    if speed is None:
        if sample.last_valid == float("-inf") and elapsed <= SPEED_HOLD_SECONDS:
            return keys, "waiting_ocr"
        return keys, "ocr_timeout"
    if sample.target <= 0:
        return keys, sample.reason
    if "s" in keys:
        action = "overspeed"
    elif speed > sample.target:
        action = "coast"
    elif speed == sample.target:
        action = "at_target"
    elif speed >= sample.target - (1 if analog else 5):
        action = "coast"
    elif "w" in keys:
        action = "launch" if speed == 0 else "throttle"
    else:
        action = "pwm_off"
    return keys, f"{sample.reason}/{action}"


class Control(AbstractContextManager):
    gamepad = None
    window = progress = pause_reason = None
    ever_active = False

    def __init__(self, report, *, prefer_gamepad=False, require_gamepad=False, analog_settings=None, window=None, progress=None):
        from .game_input import open_gamepad, SmoothKeyboardController
        from pynput import keyboard
        self.window, self.progress = window, progress
        self.keyboard = keyboard
        self.device = ScanKeyboard()
        self.gamepad = open_gamepad(required=require_gamepad, settings=analog_settings) if prefer_gamepad else None
        if (analog_settings or {}).get("backend") == "keyboard_smooth":
            self.gamepad = SmoothKeyboardController(self.device, settings=analog_settings)
            print("Input backend: keyboard_smooth (scan-code taps, not analog gamepad).", flush=True)
        self.throttle_since_tick = False
        self.trace = None
        self.last_output = None
        self.output_reason = "released"
        self.report = report
        self.lock = Lock()
        self.done = Event()
        self.active = self.emergency = False
        self.sample = Sample(float("-inf"), None, float("-inf"), 0, 0, None, "waiting_frame")
        self.epoch = 0.
        self.held = set()
        self.brake_reading = None
        self.brake_guard = BrakeGuard()
        self.brake_stamp = float("-inf")
        self.reverse_reading = None
        self.reverse_stamp = float("-inf")
        self.listener = keyboard.Listener(on_press=self.press, on_release=self.release)
        self.worker = Thread(target=self.loop, daemon=True)

    def consume_throttle(self):
        with self.lock:
            observed = self.throttle_since_tick
            self.throttle_since_tick = False
            return observed

    def trace_output(self, **values):
        if "w" in self.held or values.get("gas", 0.) > 0:
            self.throttle_since_tick = True
        if getattr(self, "trace", None):
            signature = (self.sample.frame_id, self.output_reason, frozenset(self.held), tuple(values.items()))
            if signature != self.last_output:
                self.last_output = signature
                self.trace.emit(self.sample, "applied", reason=self.output_reason, keys=sorted(self.held), **values)

    def apply(self, keys):
        if self.gamepad is not None:
            speed = self.sample.speed or 0
            gas = min(.25 if self.sample.target <= 18 or speed < 15 else .65,
                      max(.04, (self.sample.target-speed)/55)) if "w" in keys else 0.
            brake = min(1., max(.18, (speed-self.sample.target)/30)) if "s" in keys else 0.
            if "reverse" in keys:
                brake = .32
            steer = self.sample.steering if keys & {"a", "d"} else 0.
            try:
                if ("space" in keys) != ("space" in self.held):
                    self.device.send("space", "space" in keys)
                safety = (self.emergency or self.done.is_set() or not self.active or
                          (self.sample.target <= 0 and "reverse" not in keys) or
                          self.output_reason in ("frame_timeout", "waiting_frame", "ocr_timeout", "recovery_stop"))
                # Safety commands and releases bypass smoothing completely.
                gas, actual_lt, steer = self.gamepad.drive(
                    gas, brake if "s" in keys else 0., brake if "reverse" in keys else 0., steer,
                    immediate=safety)
            except (OSError, RuntimeError) as exc:
                print(f"PAUSED reason=input_backend_lost ({exc}); no keyboard fallback.", flush=True)
                try:
                    self.gamepad.write(0., 0., 0.)
                except (OSError, RuntimeError):
                    pass
                if "space" in keys or "space" in self.held:
                    self.device.send("space", False)
                self.gamepad = None
                self.active = False
                self.pause_reason = "input_backend_lost"
                self.epoch = monotonic()
                self.done.set()
                self.held.clear()
                self.brake_guard.released()
                self.output_reason = "input_backend_lost"
                self.trace_output(backend="unavailable")
                return
            if "s" in keys-self.held:
                self.brake_guard.pressed(monotonic(), self.brake_reading)
            if "s" in self.held-keys:
                self.brake_guard.released()
            self.held = set(keys)
            emitted = {}
            if getattr(self.gamepad, "backend", None) == "keyboard_smooth":
                emitted["physical_keys"] = tuple(sorted(self.gamepad.pad.held | ({"space"} if "space" in keys else set())))
            self.trace_output(backend=getattr(self.gamepad, "backend", "gamepad"), gas=gas, brake=actual_lt if "s" in keys else 0., reverse=actual_lt if "reverse" in keys else 0., steer=steer, **emitted)
            return
        for k in self.held-keys:
            self.device.send(k, False)
            self.held.remove(k)
            if k == "s":
                self.brake_guard.released()
        for k in keys-self.held:
            self.device.send(k, True)
            self.held.add(k)
            if k == "s":
                self.brake_guard.pressed(monotonic(), self.brake_reading)

        self.trace_output(backend="SendInput")

    def brake_allowed(self, now):
        return (self.brake_reading is not None and self.brake_reading >= MIN_BRAKE_SPEED
                and self.brake_guard.allowed(now)
                and now <= self.brake_stamp + BRAKE_READING_TTL)

    def reverse_allowed(self, sample, now):
        if sample.reason != "stuck_reverse":
            return (self.brake_reading is not None and self.brake_reading < sample.reverse_limit
                    and now <= self.brake_stamp + BRAKE_READING_TTL)
        return (self.reverse_reading is not None and self.reverse_reading < sample.reverse_limit
                and now <= self.reverse_stamp + SPEED_HOLD_SECONDS and now < sample.reverse_until)

    def observe_speed(self, reading, captured):
        # Revoke S before running the slower scene inference for this frame.
        with self.lock:
            now = monotonic()
            self.brake_guard.observe(reading, self.brake_reading, captured, now)
            self.brake_reading, self.brake_stamp = reading, captured
            if reading is not None:
                self.reverse_reading, self.reverse_stamp = reading, captured
            if "s" in self.held and not self.brake_allowed(now):
                self.apply(self.held - {"s"})
            if "reverse" in self.held and not self.reverse_allowed(self.sample, now):
                self.apply(RELEASED)

    def _pause(self, reason, now):
        self.active = False
        self.epoch = now
        self.pause_reason = self.output_reason = reason
        self.apply(RELEASED)
        if self.trace:
            self.trace.emit(self.sample, "paused", reason=reason, state="PAUSED")
        print(f"PAUSED reason={reason}", flush=True)

    def pause(self, reason, epoch):
        with self.lock:
            if self.active and self.epoch == epoch and not self.emergency:
                self._pause(reason, monotonic())

    def observe_progress(self, epoch, now, order, stage, moving, bits, metres=None):
        with self.lock:
            if self.active and self.epoch == epoch and self.progress:
                self.progress.observe(now, order, stage, moving, bits, metres)

    def press(self, key):
        if key in (self.keyboard.Key.f9, self.keyboard.Key.f10):
            with self.lock:
                # Alt+F9 starts DVR before the first Pause; once a run has
                # started the same chord stops both recording and driving.
                if key == self.keyboard.Key.f9 and not (self.active or self.ever_active):
                    return
                if not self.emergency:
                    self.emergency = True
                    self.active = False
                    self.epoch = monotonic()
                    focused = self.window is None or self.window.focused()
                    self.apply({"s"} if focused and self.brake_allowed(self.epoch) else RELEASED)

    def release(self, key):
        if key == self.keyboard.Key.pause:
            with self.lock:
                if not self.emergency:
                    if not self.active and self.window and not self.window.bind():
                        self._pause("window_lost", monotonic())
                        return
                    self.pause_reason = None
                    self.active = not self.active
                    if self.active:
                        self.ever_active = True
                    self.epoch = monotonic()
                    if self.active and self.progress:
                        self.progress.reset(self.epoch)
                    self.apply(RELEASED)
                    print("ACTIVE" if self.active else "PAUSED", flush=True)

    def throttle_released(self):
        with self.lock:
            return ('w' not in self.held and 'reverse' not in self.held and
                    (self.gamepad is None or self.gamepad.axes[:2] == (0., 0.)))

    def input_allowed(self, epoch):
        with self.lock:
            if self.active and self.window and not self.window.focused():
                self._pause('window_lost', monotonic())
            return self.active and not self.emergency and not self.done.is_set() and self.epoch == epoch

    def submit(self, sample):
        with self.lock:
            if sample.captured < self.sample.captured or sample.captured < self.epoch or self.emergency:
                return
            self.sample = sample
            if "w" in self.held and (sample.target <= 0 or monotonic()-sample.captured > .6):
                self.output_reason = sample.reason
                self.apply(RELEASED)

    def loop(self):
        next_report = 0.
        try:
            while not self.done.wait(.008):
                report = None
                with self.lock:
                    now = monotonic()
                    sample = self.sample
                    speed = sample.current_speed(now)
                    needs_focus = self.active or self.emergency or self.pause_reason not in (None, "window_lost")
                    if self.window and needs_focus and not self.window.focused():
                        if self.pause_reason != "window_lost":
                            self._pause("window_lost", now)
                        if self.emergency:
                            self.done.set()
                        continue
                    if self.emergency:
                        self.output_reason = "emergency"
                        confirmed = self.brake_reading == 0 and self.brake_stamp >= self.epoch
                        self.apply({"s"} if self.brake_allowed(now) else RELEASED)
                        if confirmed:
                            self.done.set()
                    elif self.active:
                        keys, reason = drive_decision(sample, now, self.epoch, analog=self.gamepad is not None)
                        fault = reason if reason == "frame_timeout" else sample.reason
                        if self.progress and self.progress.tick(now, sample.frame_id, fault):
                            self._pause('no_progress_timeout', now)
                            continue
                        if "reverse" in keys and not self.reverse_allowed(sample, now):
                            keys, reason = RELEASED, "recovery_stop"
                        if "s" in keys and (not self.brake_allowed(now) or
                                (sample.target > 0 and self.brake_reading <= sample.target + 10)):
                            keys, reason = keys - {"s"}, "coast"
                        self.output_reason = reason
                        self.apply(keys)
                        if now >= next_report:
                            report = (sample, speed, self.held.copy(), reason)
                            next_report = now + 1/3
                    else:
                        keys = RELEASED
                        if (self.pause_reason not in (None, "window_lost") and self.brake_reading
                                and now-self.brake_stamp <= BRAKE_READING_TTL):
                            if self.brake_allowed(now):
                                keys = {"s"}
                            elif self.brake_reading < MIN_BRAKE_SPEED:
                                keys = {"space"}
                        self.apply(keys)
                if report:
                    self.report(*report)
        finally:
            self.done.set()
            with self.lock:
                self.apply(RELEASED)

    def __enter__(self):
        self.listener.start()
        self.listener.wait()
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.listener.stop()
        self.worker.join()
        self.listener.join()
