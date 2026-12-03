import json
from dataclasses import replace
from threading import Event, Lock
from time import monotonic
from unittest.mock import Mock

import pytest

from src.config import load_config
from src.control import Control, Sample
from src.game_input import ActionCancelled, InputWorker
from src.hud_perception import HUD, Navigation
from src.taxi_fsm import OrderEvent, State, TaxiFSM
from src.telemetry import TickLog
from src.watchdog import GameWindow, ProgressWatchdog


ROAD = HUD(.9, .8, Navigation(.2, has_route_line=True))


def test_low_fuel_finishes_delivery_then_latches_pause():
    mission = TaxiFSM(load_config())
    mission.order_id = 4
    mission.control_ready = True
    mission.enter(State.DRIVE_TO_DROPOFF, 0)
    assert mission.update(replace(ROAD, fuel=.11), 25, .1).motion == "drive"
    mission.enter(State.DRIVE_TO_DROPOFF, 1, "deliver")
    assert mission.update(ROAD, 0, 1.2, event=OrderEvent(4, "delivered", 1.2)).action is None
    assert mission.state == State.COMPLETE
    assert mission.update(ROAD, 0, 1.3).motion == "fuel_low_after_order"
    assert mission.state == State.PAUSED and not mission.control_ready
    assert mission.update(ROAD, 0, 999).action is None


@pytest.mark.parametrize("fuel,hp,reason", [(.05, .9, "fuel_critical"), (.8, .29, "low_hp"),
                                          (.8, .60, "damage_stop")])
def test_vital_stop_requires_five_frames_and_latches(fuel, hp, reason):
    mission = TaxiFSM(load_config())
    mission.enter(State.DRIVE_TO_PICKUP, 0)
    mission.update(ROAD, 20, 1)
    for i in range(5):
        result = mission.update(replace(ROAD, fuel=fuel, health=hp), 20, 1.1+.1*i)
        if i < 4:
            assert mission.state != State.PAUSED
    assert result.motion == reason and result.action is None
    assert mission.state == State.PAUSED and mission.pause_reason == reason
    assert mission.update(ROAD, 0, 15).motion == reason


def test_window_identity_rejects_minimized_closed_or_replaced_game():
    window = GameWindow.__new__(GameWindow)
    window.hwnd, window.pid = 14, 33
    window.foreground = Mock(side_effect=[(14, 33), (14, 0), (None, 0), (14, 34), (19, 33)])
    assert [window.focused() for _ in range(5)] == [True, False, False, False, False]


def test_focus_loss_releases_throttle_and_cancels_pending_macro(monkeypatch):
    control = Control.__new__(Control)
    control.window = Mock()
    control.window.focused.return_value = True
    control.lock, control.done = Lock(), Event()
    control.held, control.active, control.emergency, control.epoch = {"w"}, True, False, 1
    control.device, control.trace = Mock(), None
    started, resume = Event(), Event()
    calls = []

    class Menu:
        def __init__(self, allowed, cfg):
            self.allowed = allowed

        def execute(self, *_):
            started.set()
            assert resume.wait(2)
            if not self.allowed():
                raise ActionCancelled()
            calls.append("enter")

    monkeypatch.setattr("src.game_input.GameActions", Menu)
    worker = InputWorker(control, {})
    try:
        worker.valid_until = monotonic()+2
        worker.start("/cmenu", None, None, 1)
        assert started.wait(1)
        control.window.focused.return_value = False
        resume.set()
        assert worker.pending.result(timeout=1) is False
        assert not calls and not control.active and not control.held
        assert control.pause_reason == "window_lost"
        control.device.send.assert_called_once_with("w", False)
        control.window.focused.return_value = True
        assert not control.input_allowed(1)
    finally:
        resume.set()
        worker.close()


def test_deadman_counts_progress_and_distinct_failed_frames():
    dog = ProgressWatchdog(load_config()["supervision"])
    dog.reset(10.)
    dog.observe(50., 1, 1, False, 0)
    dog.observe(65., 1, 1, True, 15)
    dog.observe(70., 1, 1, True, 255)
    dog.observe(110., 1, 1, True, 15)  # returning to the same route signature
    assert not dog.tick(189.9, 17, "input_pending")
    assert dog.tick(190., 17, "input_pending")
    dog.reset(200.)
    for _ in range(8):
        assert not dog.tick(200.1, 1, "frame_timeout")
    for frame in range(2, 5):
        assert not dog.tick(201, frame, "camera_misaligned")
    assert not dog.tick(201, 5, "frame_timeout")
    dog.observe(202., 1, 0, False, 0)
    assert not dog.tick(999., 9, "mission_stop")


def test_log_rotation_is_bounded_and_survives_restart(tmp_path):
    path = tmp_path / "ticks.jsonl"
    sample = Sample(0, 0, 0, 0, 0, None, "stop", frame_id=1)
    for start in (0, 12):
        with TickLog(path, max_bytes=370, backups=3) as log:
            for i in range(start, start+12):
                log.emit(sample, "desired", seq=i, message="проверка")
    assert len(list(tmp_path.iterdir())) == 4
    seq = []
    for p in (tmp_path/"ticks.jsonl.3", tmp_path/"ticks.jsonl.2", tmp_path/"ticks.jsonl.1", path):
        assert p.stat().st_size <= 370
        seq.extend(json.loads(row)["seq"] for row in p.read_text(encoding="utf-8").splitlines())
    assert seq == list(range(seq[0], 24))


def test_deadman_pauses_control_if_producer_freezes(monkeypatch):
    control = Control.__new__(Control)
    control.lock, control.done = Lock(), Event()
    control.device, control.trace = Mock(), None
    control.active, control.emergency, control.epoch = True, False, 1
    control.held = {"w"}
    control.progress = ProgressWatchdog(load_config()["supervision"])
    control.progress.observe(1, 1, 1, True, 0)
    control.sample = Sample(1, 8, 1, 16, 0, 0, "join_road", frame_id=15)
    ticks = iter([False, True])
    monkeypatch.setattr(control.done, "wait", lambda _: next(ticks))
    monkeypatch.setattr("src.control.monotonic", lambda: 121.01)
    control.loop()
    assert not control.active and not control.held and control.pause_reason == "no_progress_timeout"
    control.device.send.assert_called_once_with("w", False)


def test_single_arc_spike_cannot_trigger_pause_but_sustained_damage_can():
    from src.hud_perception import VitalFilter

    mission = TaxiFSM(load_config())
    mission.enter(State.DRIVE_TO_PICKUP, 0)
    filt = VitalFilter()
    def observe(t, hp, fuel):
        hud = filt.update(replace(ROAD, health=hp, fuel=fuel), t)
        return hud, mission.update(hud, 12, t).motion

    assert observe(0., .84, .66)[0].health == .84
    observe(.1, .84, .66)
    for t, hp, fuel in ((.2, .15, .85), (.3, .84, .66), (.4, .84, .05), (.5, .84, .66)):
        hud, reason = observe(t, hp, fuel)
        assert hud.health == .84 and hud.fuel == .66 and mission.state != State.PAUSED
    assert observe(.6, .54, .66)[0].health == .84
    for t in (.7, .8, .9, 1.):
        assert observe(t, .54, .66)[1] != "damage_stop"
    assert observe(1.1, .54, .66)[1] == "damage_stop"
    assert filt.update(replace(ROAD, health=None), .8).health is None
    assert filt.update(ROAD, 3.).health == ROAD.health


def test_vital_filter_reports_latest_until_three_fresh_samples():
    from src.hud_perception import VitalFilter

    filt = VitalFilter()
    for t, hp, fuel, expected in [(0., .84, .66, (.84, .66)),
                                  (.1, .77, .85, (.77, .85)),
                                  (.2, .82, .64, (.82, .66))]:
        sample = filt.update(replace(ROAD, health=hp, fuel=fuel), t)
        assert (sample.health, sample.fuel) == expected


@pytest.mark.parametrize("stage,speed", [(State.CALIBRATE, 0), (State.DRIVE_TO_PICKUP, 0)])
def test_stationary_arc_background_change_never_counts_as_damage(stage, speed):
    mission = TaxiFSM(load_config())
    mission.enter(stage, 0)
    for i, hp in enumerate([.60, .85, .90] + [.60]*8):
        assert mission.vital_issue(replace(ROAD, health=hp), i*.08, speed) is None


def test_console_uses_confirmed_vitals_during_repeated_bright_arc_readings(capsys):
    from src.main_drive import report_control
    from src.hud_perception import VitalFilter
    filt = VitalFilter()
    for i in range(35):
        bright = 5 <= i <= 25
        row = filt.update(replace(ROAD, health=.97 if bright else .80,
                                  fuel=1. if bright else .63), i/20)
        sample = Sample(i/20, 1, i/20, 0, 0, None, "no_confirmed_exit",
                        taxi_state="DRIVE_TO_DROPOFF", health=row.health, fuel=row.fuel)
        report_control(sample, 1, set(), sample.reason)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 35 and all("hp=80% fuel=63%" in line for line in lines)
    for i in range(35, 38):
        serviced = filt.update(replace(ROAD, fuel=1.), i/20, service="fuel")
    assert serviced.fuel == 1.
