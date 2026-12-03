import ctypes
from dataclasses import replace
from threading import Event, Lock
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.ai_perception import Detection, Lane, Scene
from src.control import BrakeGuard, Control, Sample, ScanKeyboard, drive_decision
from src.main_drive import plan, report_control
from src.speedometer import SpeedHistory


def test_pause_break_toggles_but_gta_screenshot_key_does_not():
    control = Control.__new__(Control)
    control.lock = Lock()
    control.keyboard = Mock()
    control.window, control.progress = None, None
    control.active, control.emergency = False, False
    control.apply = Mock()
    control.release(control.keyboard.Key.f8)
    assert not control.active
    control.apply.assert_not_called()
    control.release(control.keyboard.Key.pause)
    assert control.active
    control.apply.assert_called_with(set())
    control.release(control.keyboard.Key.f8)
    assert control.active
    control.release(control.keyboard.Key.pause)
    assert not control.active
    control.emergency = True
    control.release(control.keyboard.Key.pause)
    assert not control.active


def test_alt_f9_is_ignored_before_start_and_stops_after_pausing():
    control = Control.__new__(Control)
    control.lock, control.keyboard = Lock(), Mock()
    control.window, control.progress = None, None
    control.active, control.emergency = False, False
    control.apply = Mock()
    control.brake_allowed = Mock(return_value=False)
    control.press(control.keyboard.Key.alt_l)
    control.press(control.keyboard.Key.f9)
    assert not control.emergency
    control.apply.assert_not_called()
    control.release(control.keyboard.Key.pause)
    control.release(control.keyboard.Key.pause)
    assert not control.active and control.ever_active
    control.press(control.keyboard.Key.alt_l)
    control.press(control.keyboard.Key.f9)
    assert control.emergency and not control.active
    control.apply.assert_called_with(set())


def test_camera_worker_stops_microsteps_on_fresh_visual_confirmation(monkeypatch):
    from time import monotonic
    from src.config import load_config
    from src.game_input import GameActions, InputWorker
    control = Mock()
    control.input_allowed.return_value = True
    started, resume = Event(), Event()
    sent = []
    monkeypatch.setattr(GameActions, "_send", staticmethod(
        lambda event: sent.append(event.value.mi.dx)))

    def wait_for_camera_frame(self, duration):
        started.set()
        assert resume.wait(2)
        self._check()

    monkeypatch.setattr(GameActions, "_hold", wait_for_camera_frame)
    worker = InputWorker(control, load_config())
    try:
        worker.valid_until = monotonic()+2
        worker.start("camera_coarse", None, None, 1)
        assert started.wait(1)
        # Capture/main thread remains free to observe a rear view mid-turn.
        assert worker.poll() is None
        worker.end_turn.set()
        resume.set()
        assert worker.pending.result(timeout=1) is True
        assert worker.poll() is True
        assert len(sent) == 1 and 0 < sent[0] <= 12
    finally:
        resume.set()
        worker.close()


@pytest.mark.parametrize("dx", [480, 135, -120])
def test_smooth_camera_preserves_displacement_and_checks_each_small_step(dx):
    from src.config import load_config
    from src.game_input import GameActions
    cfg = load_config()
    allowed = Mock(return_value=True)
    actions = GameActions(allowed, cfg)
    packets, delays = [], []
    actions._send = lambda event: packets.append((event.value.mi.dx, event.value.mi.dwFlags))
    actions._hold = delays.append
    actions.turn_camera(dx)
    assert sum(step for step, _ in packets) == dx
    assert all(0 < abs(step) <= 12 and flags == 1 for step, flags in packets)
    assert delays == [.008] * len(packets)
    assert allowed.call_count == len(packets)
    assert sum(delays) <= .33


def test_continuous_camera_crosses_old_pulse_boundary_and_slows_without_stopping(monkeypatch):
    from time import monotonic
    from src.config import load_config
    from src.game_input import GameActions, InputWorker
    control = Mock()
    control.input_allowed.return_value = True
    worker = InputWorker(control, load_config())
    packets = []
    monkeypatch.setattr(GameActions, "_send", staticmethod(lambda e: packets.append(e.value.mi.dx)))

    def observe_frame(self, duration):
        # Frame producer reports near-axis, then the first verified rear view.
        assert duration == .008
        if len(packets) == 60:
            worker.slow_turn.set()
        if len(packets) == 100:
            worker.end_turn.set()
        self._check()

    monkeypatch.setattr(GameActions, "_hold", observe_frame)
    try:
        worker.valid_until = monotonic()+2
        worker.start("camera_coarse", None, None, 1)
        assert worker.pending.result(timeout=1) is True
        assert worker.poll() is True
        assert len(packets) == 100 and sum(packets[:60]) > 480
        assert max(packets[80:]) <= 4 and min(packets) > 0
        assert all(abs(a-b) <= 2 for a, b in zip(packets, packets[1:]))
        assert not worker.camera_exhausted.is_set()
    finally:
        worker.close()


@pytest.mark.parametrize("limit", ["distance", "time", "focus", "lease"])
def test_continuous_camera_is_bounded_and_cancellable(monkeypatch, limit):
    from time import monotonic
    from src.config import load_config
    from src.game_input import GameActions, InputWorker
    control = Mock()
    control.input_allowed.return_value = True
    cfg = load_config()
    worker = InputWorker(control, cfg)
    packets = []
    monkeypatch.setattr(GameActions, "_send", staticmethod(lambda e: packets.append(e.value.mi.dx)))
    def tick(self, duration):
        if limit == "focus":
            control.input_allowed.return_value = False
        elif limit == "lease":
            worker.valid_until = 0
        self._check()
    monkeypatch.setattr(GameActions, "_hold", tick)
    try:
        worker.valid_until = monotonic()+2
        if limit == "time":
            worker.camera_seconds = cfg["camera"]["search_timeout_seconds"]
        if limit == "distance":
            worker.camera_units = cfg["camera"]["max_attempts"]*cfg["camera"]["coarse_dx"]-25
        worker.start("camera_coarse", None, None, 1)
        assert worker.pending.result(timeout=1) is (limit in ("distance", "time"))
        assert worker.camera_exhausted.is_set() is (limit in ("distance", "time"))
        assert sum(packets) == (25 if limit == "distance" else 0 if limit == "time" else 1)
    finally:
        worker.close()


def test_ocr_grace_uses_last_good_frame():
    speeds = SpeedHistory()
    assert speeds.update(20, 10.) == 20
    for t in (10.1, 10.4, 10.8):
        speed = speeds.update(None, t)
        assert speed == 20 and speeds.last_valid == 10.
        cmd = Sample(t, speed, speeds.last_valid, 45, 0, 0, "follow_lane")
        assert "s" not in drive_decision(cmd, t, 9.)[0]
    assert drive_decision(cmd, 10.801, 9.) == (set(), "ocr_timeout")
    assert speeds.update(None, 10.801) is None
    assert speeds.update(0, 10.9) == 0


def test_lane_grace_releases_all_then_brakes():
    cmd = Sample(10., 35, 10., 0, 0, None, "lane_lost", 10.)
    assert drive_decision(cmd, 10., 9.) == (set(), "lane_grace")
    assert drive_decision(cmd, 10.5, 9.) == (set(), "lane_grace")
    assert drive_decision(replace(cmd, captured=10.501, last_valid=10.501), 10.501, 9.) == ({"s"}, "lane_lost")
    assert drive_decision(replace(cmd, reason="obstacle_stop"), 10., 9.)[0] == {"s"}
    assert drive_decision(replace(cmd, target=45, reason="follow_lane"), 10.32, 9.)[1] != "lane_grace"


def test_launch_requires_clear_path_and_finish_stays_stopped():
    mask = np.zeros((100, 200), np.uint8)
    mask[:, 4:-4] = 1
    scene = Scene(mask, mask*0, Lane((100, 60), 0, 0), [], "CPU", 0)
    def decide(speed, match=None):
        target, steer, reason = plan(scene, 45, match, speed)
        return drive_decision(Sample(10., speed, 10., target, steer, 0, reason), 10., 10.)
    assert decide(0) == ({"w"}, "follow_lane/launch")
    finish = Mock(finishing=True, arrived=True)
    assert decide(2, finish) == (set(), "route_finish")
    assert decide(0, finish) == (set(), "route_finish")
    scene.objects.append(Detection("car", .9, (80, 60, 40, 20), 8))
    assert decide(0) == (set(), "obstacle_stop")


@pytest.mark.parametrize("stop_key", ["f9", "f10"])
def test_emergency_waits_for_confirmed_zero(monkeypatch, stop_key):
    control = Control.__new__(Control)
    control.lock, control.done = Lock(), Event()
    control.device, control.keyboard = Mock(), Mock()
    control.sample = Sample(9.9, 0, 9.8, 40., 0, 0, "follow_lane")
    control.held = {"w"}
    control.active, control.emergency = True, False
    monkeypatch.setattr("src.control.monotonic", lambda: 10.)
    control.brake_guard, control.brake_reading = BrakeGuard(), None
    control.observe_speed(10, 9.99)
    control.press(getattr(control.keyboard.Key, stop_key))
    assert control.emergency and not control.active and control.held == {"s"}
    ticks = 0
    def tick(delay):
        nonlocal ticks
        if control.done.is_set():
            return True
        ticks += 1
        if ticks == 2:
            control.observe_speed(0, 10.)
        assert ticks <= 2
        return False
    monkeypatch.setattr(control.done, "wait", tick)
    control.loop()
    assert ticks == 2 and control.done.is_set() and not control.held
    assert [c.args for c in control.device.send.call_args_list] == [
        ("w", False), ("s", True), ("s", False)]


@pytest.mark.parametrize("key,scan", [("w", 0x11), ("a", 0x1e), ("d", 0x20), ("s", 0x1f)])
def test_sendinput_scan_packets(key, scan):
    from pynput._util import win32
    packets = []
    def record(count, pointer, size):
        event = ctypes.cast(pointer, ctypes.POINTER(win32.INPUT)).contents
        assert count == 1 and size == ctypes.sizeof(win32.INPUT)
        packets.append((event.type, event.value.ki.wVk, event.value.ki.wScan, event.value.ki.dwFlags))
        return 1
    with patch.object(win32, "SendInput", record):
        device = ScanKeyboard()
        device.send(key, True)
        device.send(key, False)
    assert packets == [(1, 0, scan, 0x08), (1, 0, scan, 0x0a)]


def test_telemetry_shows_held_speed_and_actual_keys(capsys):
    sample = Sample(1.2, 30, 1., 40., -.2, -.15, "follow_lane", da_ratio=.423)
    report_control(sample, 30, {"w", "a"}, "follow_lane/throttle")
    assert capsys.readouterr().out.strip() == "spd=30~ tgt=40.0 lane=-0.15 da=42% keys=W+A reason=follow_lane/throttle"

@pytest.mark.parametrize("reading", [0, 1, 9, None])
def test_new_ocr_revokes_s_even_during_scene_inference(monkeypatch, reading):
    ctl = Control.__new__(Control)
    ctl.lock, ctl.device, ctl.keyboard = Lock(), Mock(), Mock()
    ctl.active, ctl.emergency, ctl.held = True, False, {"s"}
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), 12
    ctl.brake_guard.pressed(9.99, 12)
    monkeypatch.setattr("src.control.monotonic", lambda: 10.)
    ctl.observe_speed(reading, 10.)
    ctl.press(ctl.keyboard.Key.f10)
    assert not ctl.held
    ctl.device.send.assert_called_once_with("s", False)


@pytest.mark.parametrize("speed,stamp,now,expected", [
    (49, 10., 10., set()), (50, 10., 10., set()), (51, 10., 10., {"s"}),
    (51, 9.99, 10., set()), (51, 10., 10.16, set()), (None, 9., 10., set()),
])
def test_overspeed_braking_requires_fresh_reading(speed, stamp, now, expected):
    sample = Sample(10., speed, stamp, 40., 0, 0, "follow_lane")
    assert drive_decision(sample, now, 9.)[0] == expected


@pytest.mark.parametrize("offset", [-.20, -.079, 0, .079, .20])
def test_straight_cruise_and_dead_zone(offset):
    mask = np.zeros((100, 200), np.uint8)
    mask[:, 4:-4] = 1
    scene = Scene(mask, mask*0, Lane((100, 60), offset, .8), [], "CPU", 0)
    target, steer, _ = plan(scene, 60., None, 45)
    assert target == 60.
    if abs(offset) < .08:
        assert steer == 0.


def test_traffic_signal_controls_braking():
    mask = np.zeros((100, 200), np.uint8)
    obj = Detection("traffic light", .9, (95, 10, 10, 24), 20)
    mask[:, 4:-4] = 1
    scene = Scene(mask, mask*0, Lane((100, 60), 0, 0), [obj], "CPU", 0)
    frame = np.zeros((100, 200, 3), np.uint8)
    for color, expected in [((0, 0, 255), {"s"}), ((0, 255, 0), {"w"})]:
        frame[12:17, 97:102] = color
        target, steer, reason = plan(scene, 45, None, 20, frame)
        assert drive_decision(Sample(10., 20, 10., target, steer, 0, reason), 10., 10.)[0] == expected

@pytest.mark.parametrize("reading", [30, 33], ids=["flat", "rising"])
def test_s_unlock_requires_full_cooldown_after_suspected_reverse(monkeypatch, reading):
    ctl = Control.__new__(Control)
    ctl.lock, ctl.device, ctl.held = Lock(), Mock(), set()
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), None
    clock = [10.]
    monkeypatch.setattr("src.control.monotonic", lambda: clock[0])
    ctl.observe_speed(30, 10.)
    ctl.apply({"s"})
    clock[0] = 10.1
    ctl.observe_speed(reading, clock[0])
    assert ctl.held == set()
    ctl.device.send.assert_called_with("s", False)
    for t, allowed in [(11.59, False), (11.60, True)]:
        clock[0] = t
        ctl.observe_speed(30, t)
        assert ctl.brake_allowed(t) is allowed


def test_emergency_caps_continuous_braking_even_with_fresh_decreasing_ocr(monkeypatch):
    ctl = Control.__new__(Control)
    ctl.lock, ctl.device, ctl.held, ctl.done = Lock(), Mock(), set(), Event()
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), None
    ctl.emergency, ctl.active, ctl.epoch = True, False, 10.
    ctl.sample = Sample(10., 50, 10., 0, 0, None, "emergency")
    clock = [10.]
    monkeypatch.setattr("src.control.monotonic", lambda: clock[0])
    events = []
    ctl.device.send.side_effect = lambda key, down: events.append((clock[0], key, down))
    times = iter([10+i/10 for i in range(13)] + [11.33, 11.449, 11.451])
    def tick(delay):
        now = next(times, None)
        if now is None:
            return True
        clock[0] = now
        ctl.observe_speed(tick.speed, now)
        tick.speed -= 1
        return False
    tick.speed = 80
    monkeypatch.setattr(ctl.done, "wait", tick)
    ctl.loop()
    assert events == [(10., "s", True), (11.2, "s", False),
                      (11.451, "s", True), (11.451, "s", False)]


@pytest.mark.parametrize("offset,width", [(.079, 0), (.08, 35), (.215, 62), (.35, 90), (1., 130)])
@pytest.mark.parametrize("sign,key", [(-1, "a"), (1, "d")])
def test_steering_pulse_width_depends_on_lane_offset(offset, width, sign, key):
    # Strong heading correction should not change pulse length at a fixed offset.
    sample = Sample(0., 40, 0., 40, sign*.9, sign*offset, "follow_lane")
    for start in [0., .2]:
        on = []
        for ms in range(200):
            t = start + (ms+.5)/1000
            keys, _ = drive_decision(replace(sample, captured=t, last_valid=t), t, 0.)
            on.append(key in keys)
        assert abs(sum(on)-width) <= 1
        assert on == sorted(on, reverse=True)

def test_single_digit_ocr_outlier_cannot_trigger_throttle():
    speeds = SpeedHistory()
    assert speeds.update(73, 1.) == 73
    held = speeds.update(6, 1.1)
    assert held == 73 and speeds.last_valid == 1.
    sample = Sample(1.1, held, speeds.last_valid, 70., .35, .35, "follow_lane")
    assert drive_decision(sample, 1.1, 1.1) == ({"d"}, "follow_lane/coast")
    assert speeds.update(74, 1.2) == 74 and speeds.last_valid == 1.2


@pytest.mark.parametrize("values,expected", [
    ([91, 37, 38, 92, 91], [91, 91, 91, 92, 91]),
    ([73, 6, None, 7], [73, 73, 73, 73]),
    ([73, 6, 7, 8], [73, 73, 73, 7]),
    ([30, 95, 96, 97], [30, 30, 30, 96]),
    ([60, 62, 64, 66, 68, 70], [60, 61, 62, 63, 64, 66]),
])
def test_ocr_jump_confirmation(values, expected):
    history = SpeedHistory()
    assert [history.update(v, i/10) for i, v in enumerate(values)] == expected


def test_ocr_jump_after_half_second_is_accepted():
    history = SpeedHistory()
    history.update(73, 1.)
    assert history.update(6, 1.5) == 6


@pytest.mark.parametrize("speed,keys,action", [
    (44, {"d", "w"}, "throttle"), (45, {"d"}, "coast"),
    (55, {"d"}, "coast"), (65, {"d", "s"}, "overspeed"),
])
def test_steering_survives_each_longitudinal_mode(speed, keys, action):
    sample = Sample(1., speed, 1., 50., .35, .35, "follow_lane")
    assert drive_decision(sample, 1.02, 1.) == (keys, "follow_lane/" + action)
    assert "d" not in drive_decision(sample, 1.12, 1.)[0]


def test_actuator_brake_veto_preserves_steering(monkeypatch):
    ctl = Control.__new__(Control)
    ctl.lock, ctl.device, ctl.done = Lock(), Mock(), Event()
    ctl.held, ctl.active, ctl.emergency, ctl.epoch = {"s", "d"}, True, False, 1.
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), 75
    ctl.brake_guard.pressed(1., 75)
    ctl.sample = Sample(1., 75, 1., 50., .35, .35, "follow_lane")
    ctl.report = Mock()
    monkeypatch.setattr("src.control.monotonic", lambda: 1.02)
    ctl.observe_speed(None, 1.02)
    assert ctl.held == {"d"}
    ticks = iter([False, True])
    monkeypatch.setattr(ctl.done, "wait", lambda delay: next(ticks))
    ctl.loop()
    ctl.report.assert_called_once_with(ctl.sample, 75, {"d"}, "coast")

def test_two_dropped_digits_do_not_reopen_hypercar_throttle():
    history = SpeedHistory()
    for i, reading in enumerate([91, 37, 38, 92, 91]):
        captured = 1 + .05*i
        speed = history.update(reading, captured)
        assert speed >= 91
        if i in (1, 2):
            assert history.last_valid == 1
        sample = Sample(captured, speed, history.last_valid, 95., 0, 0, "follow_lane")
        assert "w" not in drive_decision(sample, captured, captured)[0]


@pytest.mark.parametrize("reason", ["epoch", "stop", "frame_timeout"])
def test_async_menu_cancels_before_next_key_on_epoch_change(monkeypatch, reason):
    from time import monotonic
    from src.game_input import ActionCancelled, InputWorker

    control = Control.__new__(Control)
    control.lock, control.done = Lock(), Event()
    control.active, control.emergency, control.epoch = True, False, 1
    started, resume = Event(), Event()
    sent = []

    class PausedMenu:
        def __init__(self, allowed, config):
            self.allowed = allowed

        def execute(self, action, frame, origin):
            sent.append("open")
            started.set()
            assert resume.wait(2)
            if not self.allowed():
                raise ActionCancelled()
            sent.append("enter")

    monkeypatch.setattr("src.game_input.GameActions", PausedMenu)
    worker = InputWorker(control, {})
    try:
        worker.valid_until = monotonic()+1
        worker.start("/cmenu", None, None, control.epoch)
        assert started.wait(1) and worker.poll() is None
        if reason == "frame_timeout":
            worker.cancelled.set()
            worker.valid_until = monotonic()+1  # fresh producer cannot revive cancelled work
        elif reason == "stop":
            control.emergency = True
        else:
            control.epoch += 1
        resume.set()
        assert worker.pending.result(timeout=1) is False
        assert worker.poll() is False and sent == ["open"]
        control.emergency = True
        assert not control.input_allowed(control.epoch)
    finally:
        resume.set()
        worker.close()


def test_stationary_single_speed_spike_is_held():
    speeds = SpeedHistory()
    assert speeds.update(0, 0) == 0
    assert speeds.update(50, .1) == 0 and speeds.last_valid == 0
    assert 0 <= speeds.update(6, .2) <= 6 and speeds.last_valid == .2


@pytest.mark.parametrize("reason,age,target", [("calibrate", 0, 0), ("camera_align", 0, 0),
                                              ("recovery_stop", 0, 0), ("join_road", .61, 16)])
def test_stop_sample_releases_active_throttle_on_submission(monkeypatch, reason, age, target):
    control = Control.__new__(Control)
    control.lock, control.emergency, control.epoch = Lock(), False, 0
    control.sample = Sample(0, 5, 0, 16, 0, 0, "join_road")
    control.held = {"w"}
    control.apply = Mock()
    monkeypatch.setattr("src.control.monotonic", lambda: 1+age)
    control.submit(replace(control.sample, captured=1, target=target, reason=reason))
    control.apply.assert_called_once_with(set())
