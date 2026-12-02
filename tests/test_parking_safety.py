"""Independent deterministic fixtures; no desktop, input devices or network."""
from dataclasses import replace
from pathlib import Path
from threading import Lock
from unittest.mock import Mock

import numpy as np
import pytest

from src.ai_perception import Detection, Lane, Scene
from src.config import load_config
from src.control import Sample, drive_decision
from src.hud_perception import HUD, Navigation
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent


def observation():
    mask = np.zeros((100, 200), np.uint8)
    mask[:, 12:188] = 1
    return Scene(mask, mask*0, Lane((100, 44), 0, 0), [], "CPU", 0)


HUD_ROUTE = HUD(.9, .8, Navigation(0, has_route_line=True))


def steps(scene, *, red=False, mode="join_road"):
    planner = TaxiPlanner(load_config())
    return [planner.decide(scene, HUD_ROUTE, Intent(mode), 4, i/10, red) for i in range(5)]


def test_free_exit():
    assert 0 < steps(observation())[-1].target <= 16


def test_courtyard_gap_and_side_exit():
    scene = observation()
    # Disconnected distant pavement, separated by a continuous lateral gap.
    scene.drivable_area[49:54] = 0
    assert all(m.target == 0 for m in steps(scene))
    scene.drivable_area[49:54, 117:156] = 1
    choice = steps(scene)[-1]
    assert choice.target > 0 and choice.steer > 0


def test_red_on_empty_road():
    assert all(m.target == 0 and m.reason == "red_light" for m in steps(observation(), red=True))


def test_blocked_with_and_without_detour():
    scene = observation()
    scene.objects.append(Detection("car", .9, (90, 34, 20, 15), 15))
    detour = steps(scene, mode="drive")[-1]
    assert detour.target > 0 and abs(detour.steer) >= .35
    scene.drivable_area[:, :80] = scene.drivable_area[:, 120:] = 0
    assert steps(scene, mode="drive")[-1].target == 0


def test_watchdog_without_producer():
    cmd = Sample(0, 0, 0, 14, 0, 0, "join_road")
    assert "w" in drive_decision(cmd, 0, 0)[0]
    assert not drive_decision(cmd, .61, 0)[0]


def test_no_blind_reverse_or_repeated_failed_exit():
    scene = observation()
    planner = TaxiPlanner(load_config())
    scene.drivable_area[:] = 0
    for i in range(80):
        m = planner.decide(scene, HUD_ROUTE, Intent("join_road"), 0, i/10)
        assert not m.target and not m.reverse_until and not m.action


def test_recorded_parking_episodes():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.02 - 07.56.52.17.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional real DVR recording is unavailable")
    rows = list(replay(path))
    assert [r["media_s"] for r in rows] == [i/2 for i in range(28, 59)]
    for episode in (rows[:12], rows[12:]):
        assert all(r["applied"] == [] and r["adapter"] == "dry-run" for r in episode)
        assert all(r["target"] == 0 and not {"reverse", "w"}.intersection(r["simulated_keys"])
                   for r in episode)
        assert all(r["corridor"]["state"] != "CONFIRMED" for r in episode)


def test_input_thread_expires_gas_and_rejects_reordered_frames(monkeypatch):
    from src.control import Control
    c = Control.__new__(Control)
    c.lock, c.done, c.device, c.report = Lock(), Mock(), Mock(), Mock()
    c.held, c.trace, c.gamepad = set(), None, None
    c.active, c.emergency, c.epoch = True, False, 10.
    c.sample = Sample(10., 0, 10., 16., 0., 0., "join_road")
    clock = [10.]
    monkeypatch.setattr("src.control.monotonic", lambda: clock[0])
    observations = []
    def tick(delay):
        observations.append(set(c.held))
        clock[0] += .305 if len(observations) > 1 else 0
        return len(observations) == 4
    c.done.wait.side_effect = tick
    c.loop()
    assert "w" in observations[1] and not observations[-1]
    assert any(call.args == ("w", False) for call in c.device.send.call_args_list)
    c.submit(replace(c.sample, captured=11., target=0.))
    c.submit(replace(c.sample, captured=10.5, target=16.))
    assert c.sample.captured == 11. and c.sample.target == 0.


def test_receipts_are_scoped_fresh_and_cannot_restart_a_stopped_job():
    from src.taxi_fsm import OrderEvent, State, TaxiFSM
    f = TaxiFSM(load_config())
    f.order_id = 2
    f.enter(State.DRIVE_TO_DROPOFF, 8, "deliver")
    delayed = OrderEvent(2, "delivered", 7.)
    previous_order = OrderEvent(1, "delivered", 10.)
    wrong_stage = OrderEvent(2, "picked_up", 10.)
    for event in (delayed, previous_order, wrong_stage, None):
        assert f.update(HUD_ROUTE, 0, 10., event=event) == Intent()
        assert f.phase == "deliver"
    receipt = OrderEvent(2, "delivered", 10.)
    f.update(HUD_ROUTE, 0, 10., event=receipt)
    assert f.state == State.TAKE_ORDER
    f.enter(State.DRIVE_TO_DROPOFF, 11., "deliver")
    f.order_id = 3
    f.update(HUD_ROUTE, 0, 11., event=receipt)
    assert f.phase == "deliver"
    f.update(HUD_ROUTE, 0, 12., stop=True)
    assert f.update(HUD_ROUTE, 0, 12., event=OrderEvent(3, "delivered", 12.)) == Intent()
    assert f.phase == "deliver"


def test_verified_red_signal_brakes_to_rest_before_synthetic_line():
    from src.planner import red_signal
    scene = observation()
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[10:20, 90:100, 2] = 255
    red = red_signal(frame, (90, 10, 10, 18))
    assert red
    # This fixture defines its own 5 m stop-line distance and braking dynamics.
    # It does not estimate a game's stop-line distance from pixels.
    speed, distance = 16., 5.
    planner = TaxiPlanner(load_config())
    for i in range(25):
        t = i*.1
        motion = planner.decide(scene, HUD_ROUTE, Intent("drive"), speed, t, red)
        cmd = Sample(t, speed, t, motion.target, motion.steer, None, motion.reason)
        keys, _ = drive_decision(cmd, t, 0)
        assert not {"w", "reverse"}.intersection(keys)
        if speed:
            assert keys.intersection({"space", "s"})
            distance -= speed/3.6*.1
            speed = max(0., speed-1.)
    assert speed == 0 and distance > 0


def test_screen_receipt_requires_verified_id_and_rejects_repeated_text():
    from src.order_receipt import ScreenReceipts
    from src.taxi_fsm import State, TaxiFSM
    ocr = Mock()
    profile = {"roi_xywh": [0, 0, 1, 1],
               **{stage: stage+r" (?P<id>[0-9]+)" for stage in ("accepted", "picked_up", "delivered")}}
    reader = ScreenReceipts(profile, ocr)
    mission = TaxiFSM(load_config())
    frame = np.zeros((20, 20, 3), np.uint8)
    def feed(text, t):
        ocr.return_value = ([[text, .95]], 0)
        return reader.read(frame, mission, t)
    feed("accepted 17", 0)  # left over from an older job before the menu opened
    mission.phase_to("confirm", 1)
    feed("accepted 17", 1)
    assert not reader.accepted(1)
    feed("accepted 18", 1.1)
    feed("accepted 18", 1.2)
    assert reader.accepted(1)
    mission.update(HUD_ROUTE, 0, 1.2, accepted=True)
    mission.enter(State.PICKUP, 2., "wait")
    for t in (2., 2.1):
        assert feed("picked_up 17", t) is None
    assert feed("picked_up 18", 2.2) is None
    receipt = feed("picked_up 18", 2.3)
    assert receipt.order_id == 1 and receipt.observed == 2.2
    mission.update(HUD_ROUTE, 0, 2.3, event=receipt)
    assert mission.state == State.DRIVE_TO_DROPOFF
    assert feed("picked_up 18", 2.4) is None
