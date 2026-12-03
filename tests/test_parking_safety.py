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


def aligned_config():
    cfg = load_config()
    cfg["camera"].update(auto_align=True, require_taillights=True, strict_corridor=True)
    return cfg


def test_0609_rear_camera_does_not_rotate_to_find_pavement():
    import cv2
    from src.ai_perception import Perception
    from src.taxi_fsm import State, TaxiFSM
    from src.corridor import Corridor, forward_candidate
    root = Path(__file__).resolve().parents[1]
    frame = cv2.imread(str(root / "tests/fixtures/camera_rear_parking_0609.jpg"))
    ai = Perception(root / "models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    scene = ai.analyze(frame)
    assert scene.camera_issue is None
    mission = TaxiFSM(load_config())
    mission.camera_guard("oblique_ego_view", 0)
    for t in (1., 1.1):
        assert mission.update(HUD_ROUTE, 0, t, camera_issue=scene.camera_issue).action is None
    assert mission.update(HUD_ROUTE, 0, 1.2, camera_issue=scene.camera_issue).action == "/cmenu"
    assert mission.state == State.TAKE_ORDER
    # A rear view permits menu calibration, not travel across unobserved ground.
    no_road = replace(scene, drivable_area=scene.drivable_area*0,
                      lane_lines=scene.lane_lines*0, lane=None)
    assert forward_candidate(no_road, 0).state != Corridor.CONFIRMED
    planner = TaxiPlanner(load_config())
    motion = planner.decide(no_road, HUD_ROUTE, Intent("join_road"), 0, 2.)
    assert motion.target == 0 and motion.reason != "camera_align"
    sample = Sample(2., 0, 2., motion.target, motion.steer, None, motion.reason)
    assert "w" not in drive_decision(sample, 2., 2.)[0]


def test_small_rear_lenses_without_yolo_box_are_recognized():
    import cv2
    from src.ai_perception import Perception
    from src.taxi_fsm import TaxiFSM
    root = Path(__file__).resolve().parents[1]
    ai = Perception(root / "models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    frame = cv2.imread(str(root / "tests/fixtures/camera_rear_small_0450.jpg"))
    scene = ai.analyze(frame)
    assert scene.ego_box is None
    assert scene.camera_issue is None
    mission = TaxiFSM(aligned_config())
    assert mission.camera_guard("oblique_ego_view", 0).action == "camera_coarse"
    for t in (1., 1.1):
        assert mission.camera_guard(scene.camera_issue, t) == Intent("camera_align")
        assert mission.camera_attempts == 1
    assert mission.camera_guard(scene.camera_issue, 1.2) is None
    mission = TaxiFSM(aligned_config())
    mission.update(HUD_ROUTE, 0, 0, camera_issue="oblique_ego_view")
    for t in (1., 1.1):
        assert mission.update(HUD_ROUTE, 0, t, camera_issue=scene.camera_issue).action is None
    accepted = mission.update(HUD_ROUTE, 0, 1.2, camera_issue=scene.camera_issue)
    assert mission.control_ready and accepted.action == "/cmenu"
    frame = cv2.imread(str(root / "tests/fixtures/camera_side_0555.jpg"))
    assert ai.analyze(frame).camera_issue == "oblique_ego_view"


@pytest.mark.parametrize("color,expected", [((20, 20, 160), True),
                                          ((255, 255, 255), False),
                                          ((30, 180, 230), False)])
def test_small_lenses_remain_red_only(color, expected):
    from src.corridor import third_person_issue
    frame = np.zeros((540, 960, 3), np.uint8)
    frame[360:366, 410:430] = color
    frame[360:366, 530:550] = color
    issue = third_person_issue(np.ones(frame.shape[:2], np.uint8), None, frame=frame)
    assert (issue is None) == expected


def test_near_axis_slows_rotation_without_authorizing_drive():
    from src.taxi_fsm import TaxiFSM
    scene = observation()
    scene.ego_box = (74, 45, 126, 80)
    assert scene.camera_near_axis
    mission = TaxiFSM(aligned_config())
    intent = mission.camera_guard("rear_lights_unconfirmed", 0, .8, scene.camera_near_axis)
    assert intent == Intent("camera_align", "camera_fine")
    assert not mission.control_ready
    scene.ego_box = (40, 45, 160, 80)
    assert not scene.camera_near_axis


def test_live_side_view_requests_alignment_before_order():
    import cv2
    from src.ai_perception import Perception
    from src.taxi_fsm import State, TaxiFSM
    root = Path(__file__).resolve().parents[1]
    frame = cv2.imread(str(root / "tests/fixtures/camera_side_0538.jpg"))
    assert frame is not None
    cfg = load_config()
    ai = Perception(root / "models", cpu=True)
    ai.auto_align = cfg["camera"]["auto_align"]
    ai.require_taillights = cfg["camera"]["require_taillights"]
    ai.ego_mask = tuple(cfg["camera"]["ego_mask_xyxy"])
    scene = ai.analyze(frame)
    assert scene.camera_misaligned
    mission = TaxiFSM(cfg)
    intent = mission.update(HUD(.89, .91, Navigation()), 0, 0,
                            camera_issue=scene.camera_issue,
                            lane_offset=scene.lane.lane_offset if scene.lane else None)
    assert mission.state == State.CALIBRATE
    assert intent.motion == "camera_align" and intent.action == "camera_coarse"


def test_camera_budget_latches_pause_and_preserves_delivery():
    from src.taxi_fsm import State, TaxiFSM
    cfg = load_config()
    cfg["camera"]["max_attempts"] = 2
    mission = TaxiFSM(cfg)
    mission.order_id = 4
    mission.enter(State.DRIVE_TO_DROPOFF, 0)
    for now in (0, .6):
        assert mission.camera_guard("oblique_ego_view", now, .02).action == "camera_coarse"
    assert mission.camera_guard("oblique_ego_view", 1.2).motion == "camera_misaligned"
    assert mission.state == State.PAUSED
    assert mission.order_id == 4 and mission.resume_stage[0] == State.DRIVE_TO_DROPOFF


def observation():
    mask = np.zeros((100, 200), np.uint8)
    mask[:, 12:188] = 1
    return Scene(mask, mask*0, Lane((100, 44), 0, 0), [], "CPU", 0)


HUD_ROUTE = HUD(.9, .8, Navigation(0, has_route_line=True))


def steps(scene, *, red=False, mode="join_road", config=None):
    planner = TaxiPlanner(config or load_config())
    return [planner.decide(scene, HUD_ROUTE, Intent(mode), 4, i/10, red) for i in range(5)]


def test_free_exit():
    assert 0 < steps(observation())[-1].target <= 16


def test_courtyard_gap_and_side_exit():
    scene = observation()
    # Disconnected distant pavement, separated by a continuous lateral gap.
    scene.drivable_area[49:54] = 0
    assert all(m.target == 0 for m in steps(scene, config=aligned_config()))
    scene.drivable_area[49:54, 117:156] = 1
    choice = steps(scene, config=aligned_config())[-1]
    assert choice.target > 0 and choice.steer > 0


def test_red_on_empty_road():
    assert all(m.target == 0 and m.reason == "red_light" for m in steps(observation(), red=True))


def test_blocked_with_and_without_detour():
    scene = observation()
    scene.objects.append(Detection("car", .9, (90, 26, 20, 8), 15))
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
    planner = TaxiPlanner(aligned_config())
    scene.drivable_area[:] = 0
    for i in range(80):
        m = planner.decide(scene, HUD_ROUTE, Intent("join_road"), 0, i/10)
        assert not m.target and not m.reverse_until and not m.action


def test_recorded_parking_episodes(monkeypatch):
    from src.game_input import GameActions
    monkeypatch.setattr(GameActions, "__init__", lambda *a, **k: pytest.fail("live input in replay"))
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.02 - 07.56.52.17.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional real DVR recording is unavailable")
    rows = list(replay(path, config=aligned_config()))
    assert [r["media_s"] for r in rows] == [i/2 for i in range(28, 59)]
    requests = [r for r in rows if r["action"] in ("camera_fine", "camera_coarse")]
    camera = aligned_config()["camera"]
    assert (camera["mode"], camera["max_attempts"], camera["settle_seconds"]) == ("third_person", 24, .5)
    assert 0 < len(requests) <= camera["max_attempts"]
    assert all(r["state"] in ("CALIBRATE", "PAUSED") and not r["control_ready"] and r["action"] != "/cmenu" for r in rows)
    assert all(r["state"] in ("CALIBRATE", "PAUSED") and r["reason"] != "damage_stop" for r in rows)
    assert all(r["camera_misaligned"] and r["corridor"]["state"] == "UNKNOWN" for r in rows)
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
    delayed = OrderEvent(2, "paid", 7.)
    previous_order = OrderEvent(1, "paid", 10.)
    wrong_stage = OrderEvent(2, "picked_up", 10.)
    for event in (delayed, previous_order, wrong_stage, None):
        assert f.update(HUD_ROUTE, 0, 10., event=event) == Intent()
        assert f.phase == "deliver"
    receipt = OrderEvent(2, "paid", 10.)
    f.update(HUD_ROUTE, 0, 10., event=receipt)
    assert f.state == State.COMPLETE
    f.enter(State.DRIVE_TO_DROPOFF, 11., "deliver")
    f.order_id = 3
    f.update(HUD_ROUTE, 0, 11., event=receipt)
    assert f.phase == "deliver"
    f.update(HUD_ROUTE, 0, 12., stop=True)
    assert f.update(HUD_ROUTE, 0, 12., event=OrderEvent(3, "paid", 12.)) == Intent()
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
               **{stage: stage+r" (?P<id>[0-9]+)" for stage in ("accepted", "picked_up", "paid")}}
    reader = ScreenReceipts(profile, ocr)
    mission = TaxiFSM(load_config())
    frame = np.zeros((20, 20, 3), np.uint8)
    def feed(text, t):
        ocr.return_value = ([[text, .95]], 0)
        return reader.read(frame, mission, t)
    feed("accepted 17", 0)  # left over from an older job before the menu opened
    for t in (.1, .2, .3):
        mission.update(HUD_ROUTE, 0, t)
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

@pytest.mark.parametrize("box,issue", [((22, 50, 170, 80), "oblique_ego_view"),
                                       ((110, 50, 180, 90), "oblique_ego_view")])
def test_bad_camera_preempts_drive_and_resumes_after_settling(box, issue):
    from src.corridor import third_person_issue
    from src.taxi_fsm import State, TaxiFSM
    cfg = aligned_config()
    f, p = TaxiFSM(cfg), TaxiPlanner(cfg)
    scene = observation()
    scene.camera_issue = third_person_issue(scene.drivable_area, box)
    assert scene.camera_misaligned and scene.camera_issue == issue
    f.enter(State.DRIVE_TO_PICKUP, 0)
    intent = f.update(HUD_ROUTE, 0, 0, camera_issue=scene.camera_issue)
    assert intent.action == "camera_coarse" and f.camera_phase == "CAMERA_ALIGN"
    motion = p.decide(scene, HUD_ROUTE, intent, 0, 0)
    assert motion.target == 0 and p.diagnostics["state"] == "UNKNOWN"
    assert f.update(HUD_ROUTE, 0, .05, camera_issue=issue).action is None
    scene.camera_issue = third_person_issue(scene.drivable_area, (62, 58, 135, 95))
    assert not scene.camera_misaligned
    for t in (.52, .6):
        assert f.update(HUD_ROUTE, 5, t, camera_issue=None) == Intent("camera_align")
    assert f.update(HUD_ROUTE, 5, .7, camera_issue=None) == Intent("drive")


def test_camera_budget_and_view_switch_cooldown():
    from src.taxi_fsm import State, TaxiFSM
    cfg = aligned_config()
    f = TaxiFSM(cfg)
    f.enter(State.DRIVE_TO_DROPOFF, 0)
    f.camera.update(mode="hood", max_attempts=5)
    for t in (0., .5, 1., 1.5, 2.):
        assert f.update(HUD_ROUTE, 0, t, camera_issue="hood_view_occupied").action == "cycle_camera"
        assert f.camera_guard(None, t+.1) == Intent("camera_align")
    assert f.camera_guard("hood_view_occupied", 2.51) == Intent("camera_misaligned")


def test_alignment_waits_for_three_fresh_views_across_pulse_deadline():
    from src.taxi_fsm import TaxiFSM

    mission = TaxiFSM(aligned_config())
    assert mission.camera_guard("oblique_ego_view", 0).action == "camera_coarse"
    assert mission.camera_guard(None, .69).action is None
    assert mission.camera_guard("ego_geometry_unobserved", .71).action is None
    mission.camera_observation_gap(20)
    assert mission.camera_guard("ego_geometry_unobserved", 20.01).action is None
    assert mission.camera_attempts == 1
    for t in (20.69, 20.75):
        assert mission.camera_guard(None, t) == Intent("camera_align")
        assert mission.camera_attempts == 1
    assert mission.camera_guard(None, 20.85) is None


def test_fast_search_keeps_three_frame_confirmation_and_gap_safety():
    from src.taxi_fsm import TaxiFSM
    mission = TaxiFSM(aligned_config())
    assert mission.camera_guard("oblique_ego_view", 0).action == "camera_coarse"
    assert mission.camera_guard("oblique_ego_view", .09).action is None
    assert mission.camera_guard("oblique_ego_view", .11).action == "camera_coarse"
    for t in (.22, .34):  # Search timer has elapsed; a candidate must stop rotation.
        assert mission.camera_guard(None, t, -.02) == Intent("camera_align")
        assert mission.camera_attempts == 2
    assert mission.camera_guard(None, .46, -.02) is None
    mission.camera_guard("oblique_ego_view", 1.)
    mission.camera_observation_gap(2.)
    assert mission.camera_guard("oblique_ego_view", 2.2).action is None
    assert mission.camera_attempts == 1


def test_centered_roof_with_open_pavement():
    from src.corridor import third_person_issue
    from src.corridor import Corridor, evaluate

    scene = observation()
    scene.ego_box = None
    scene.drivable_area[44:83, 73:129] = 0
    assert third_person_issue(scene.drivable_area, scene.ego_box) is None
    assert evaluate(scene, 0).state == Corridor.CONFIRMED
    scene.drivable_area[36:39] = 0
    assert third_person_issue(scene.drivable_area, scene.ego_box) == "forward_pavement_unconfirmed"


def test_rear_view_in_delivery_recording():
    import cv2
    from src.ai_perception import Perception
    from src.taxi_fsm import TaxiFSM

    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 01.55.17.20.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional delivery DVR recording is unavailable")
    ai = Perception(Path(__file__).resolve().parents[1] / "models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    capture = cv2.VideoCapture(str(path))
    mission = TaxiFSM(aligned_config())
    mission.camera_guard("oblique_ego_view", 14)
    try:
        for t in (14.80, 14.85, 14.90):
            capture.set(cv2.CAP_PROP_POS_MSEC, t*1000)
            ok, frame = capture.read()
            assert ok
            scene = ai.analyze(frame)
            assert not scene.camera_misaligned
            intent = mission.camera_guard(scene.camera_issue, t)
            if t < 14.90:
                assert intent == Intent("camera_align")
            else:
                assert intent is None
        capture.set(cv2.CAP_PROP_POS_MSEC, 17.1*1000)
        ok, frame = capture.read()
        assert ok and ai.analyze(frame).camera_misaligned
    finally:
        capture.release()


def test_hood_view_and_corridor_without_ego_detection():
    from src.corridor import Corridor, evaluate, hood_view_issue
    scene = observation()
    scene.camera_mode = "hood"
    assert hood_view_issue(scene.drivable_area, None) is None
    assert evaluate(scene, 0).state == Corridor.CONFIRMED
    scene.objects.append(Detection("car", .9, (84, 40, 35, 18), 6))
    assert evaluate(scene, 0).state == Corridor.BLOCKED
    scene.drivable_area[65:78, 70:130] = 0
    assert hood_view_issue(scene.drivable_area, None) == "hood_view_unconfirmed"
    assert hood_view_issue(scene.drivable_area, (70, 50, 130, 80)) == "hood_view_occupied"


def test_cycle_camera_sends_v_scan_code():
    from src.game_input import GameActions
    actions = GameActions(lambda: True, load_config())
    actions._key = Mock()
    actions.execute("cycle_camera", None, None)
    actions._key.assert_called_once_with(0x2F)


@pytest.mark.parametrize("lane,action,dx", [(None, "camera_coarse", 480),
                                           (.351, "camera_coarse", 480),
                                           (-.35, "camera_fine", 135), (0., "camera_fine", 135)])
def test_two_stage_camera_uses_relative_mouse_only(monkeypatch, lane, action, dx):
    from src.game_input import GameActions
    from src.taxi_fsm import TaxiFSM
    cfg = aligned_config()
    mission = TaxiFSM(cfg)
    assert mission.camera_guard("forward_pavement_unconfirmed", 0., lane).action == action
    inputs = GameActions(lambda: True, cfg)
    packets = []
    inputs._send = lambda event: packets.append((event.value.mi.dx, event.value.mi.dy, event.value.mi.dwFlags))
    monkeypatch.setattr("src.game_input.sleep", lambda _: None)
    inputs.execute(action, None, None)
    assert sum(x for x, _, _ in packets) == dx
    assert all(0 < x <= 30 and y == 0 and flag == 1 for x, y, flag in packets)
    for t in (.05, .1):
        assert mission.camera_guard(None, t, lane) == Intent("camera_align")
    assert mission.camera_guard(None, .15, lane) is None


def test_configured_mask_preserves_adjacent_obstacle():
    from src.corridor import Corridor, evaluate, third_person_issue
    scene = observation()
    scene.ego_mask = (.30, .56, .70, .91)
    scene.drivable_area[56:91, 60:140] = 0
    assert third_person_issue(scene.drivable_area, None, scene.ego_mask) is None
    assert evaluate(scene, 0).state == Corridor.CONFIRMED
    scene.objects.append(Detection("person", .9, (141, 58, 8, 15), 4))
    assert evaluate(scene, 1).state == Corridor.BLOCKED
    scene.drivable_area[51:53] = 0
    assert evaluate(scene, 0).state == Corridor.UNKNOWN


def test_old_oblique_rear_dvr_no_longer_passes_axial_preflight():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 02.30.02.23.DVR.mp4"
    if not path.exists():
        pytest.skip("Optional December 3 parking recording unavailable")
    rows = list(replay(path, [8.8+i*.1 for i in range(12)]))
    # Red lenses are visible, but so is a substantial flank. This was an
    # unsafe positive fixture before checking the camera/vehicle axes.
    assert all(row["camera_misaligned"] for row in rows)
    assert not any(row["control_ready"] for row in rows)
    assert all(r["applied"] == [] for r in rows)
    assert rows[-1]["eligible_join_target"] == 0
    # This segment contains a rear camera view, not the order-taking menus.
    # A recorded GPS line cannot stand in for the missing Start interaction.
    # Adaptive exposure now measures the off-centre body instead of calling
    # it unknown. Only a signed trim is permitted; never order-taking or gas.
    assert rows[-1]["state"] == "CALIBRATE"
    assert all(r["action"] in (None,"camera_axis_left") for r in rows)
    assert any(r["action"] == "camera_axis_left" for r in rows)
    assert not any(r["action"] in ("select_delivery", "menu_enter") for r in rows)


@pytest.mark.parametrize("failure", ["camera", "timeout", "fuel", "hp", "speed", "busy", "gap"])
def test_failed_preflight_requires_new_consecutive_samples(failure):
    from src.taxi_fsm import State, TaxiFSM
    mission = TaxiFSM(load_config())
    mission.update(HUD_ROUTE, 0, 0)
    mission.update(HUD_ROUTE, 0, .1)
    t = .9 if failure == "gap" else .2
    hud = replace(HUD_ROUTE, fuel=None if failure == "fuel" else .8,
                  health=None if failure == "hp" else .9)
    out = mission.update(hud, None if failure == "speed" else 0, t,
                         camera_issue="oblique_ego_view" if failure == "camera" else None,
                         fresh=failure != "timeout", input_ready=failure != "busy")
    if failure in ("fuel", "hp"):
        assert mission.control_ready and out.action == "/cmenu"
        return
    assert out.action != "/cmenu" and not mission.control_ready and mission.state == State.CALIBRATE
    for i in (1, 2, 3):
        if mission.control_ready:
            break
        action = mission.update(HUD_ROUTE, 0, t+i*.1).action
        assert action == ("/cmenu" if mission.control_ready else None)
    assert mission.control_ready
    assert mission.update(HUD_ROUTE, 0, t+.4, fresh=False).action is None
    assert mission.state == State.CALIBRATE and not mission.control_ready


def test_centered_lane_alone_does_not_confirm_camera_axis():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 01.55.17.20.DVR.mp4"
    if not path.exists():
        pytest.skip("Optional rear-view DVR unavailable")
    rows = list(replay(path, [14.80, 14.85, 14.90]))
    assert all(-.08 <= r["lane"] <= -.02 for r in rows)
    assert [r["ready_frames"] for r in rows] == [0, 0, 0]
    assert rows[-1]["state"] == "CALIBRATE"


def test_latest_recording_small_lane_with_visible_flank():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 03.06.38.24.DVR.mp4"
    if not path.exists():
        pytest.skip("Optional December 3 03:06 DVR unavailable")
    rows = list(replay(path, [.30, .35, .40, .45], config=aligned_config()))
    assert round(rows[2]["lane"], 2) == -.08
    assert all(r["camera_issue"] == "oblique_ego_view" and not r["control_ready"]
               and r["state"] == "CALIBRATE" and r["target"] == 0 for r in rows)


def test_centered_calibration_waits_through_expired_interval():
    from src.taxi_fsm import TaxiFSM, State
    mission = TaxiFSM(aligned_config())
    def tick(t, issue=None):
        return mission.update(HUD_ROUTE, 0, t, camera_issue=issue, lane_offset=-.06)
    assert tick(0, "oblique_ego_view").action == "camera_coarse"
    assert tick(.48).action is None and mission.ready_frames == 1
    assert tick(.51, "oblique_ego_view").action is None and mission.ready_frames == 0
    for i, t in enumerate((.58, .98, 1.4), 1):
        assert tick(t).action == ("/cmenu" if i == 3 else None) and mission.ready_frames == i
    assert mission.state == State.TAKE_ORDER


def test_wide_centered_rear_needs_lamps_symmetry_but_road_is_separate():
    from src.corridor import third_person_issue, forward_candidate, Corridor
    h, w = 200, 320
    box = (88, 98, 232, 150)
    road = np.ones((h, w), np.uint8)
    image = np.zeros((h, w, 3), np.uint8)
    image[110:126, 116:204] = 100
    image[130:140, 101:124, 2] = image[130:140, 196:219, 2] = 160
    assert third_person_issue(road, box, frame=image) is None
    assert third_person_issue(road*0, box, frame=image) is None
    scene = Scene(road*0, road*0, None, [], "CPU", 0)
    assert forward_candidate(scene, 0).state == Corridor.UNKNOWN
    image[130:140, 196:219] = 0
    assert third_person_issue(road, box, frame=image) == "oblique_ego_view"


@pytest.mark.parametrize("color,expected", [((255, 255, 255), "rear_lights_unconfirmed"),
                                             ((10, 210, 245), "rear_lights_unconfirmed"),
                                             ((12, 12, 100), None)])
def test_normal_width_body_requires_red_lenses(color, expected):
    from src.corridor import third_person_issue
    road = np.ones((200, 320), np.uint8)
    frame = np.zeros((200, 320, 3), np.uint8)
    box = (100, 95, 220, 180)
    frame[152:158, 109:134] = frame[152:158, 186:211] = color
    frame[164:170, 140:180] = 255  # license plate
    assert third_person_issue(road, box, frame=frame) == expected


def test_front_view_in_0317_recording_cannot_take_order():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 03.17.28.25.DVR.mp4"
    if not path.exists():
        pytest.skip("Optional December 3 front-view recording unavailable")
    rows = list(replay(path, [6.75, 6.80, 6.85, 7.0], config=aligned_config()))
    assert all(r["camera_issue"] == "rear_lights_unconfirmed" and r["ready_frames"] == 0
               and r["state"] == "CALIBRATE" and r["action"] != "/cmenu" for r in rows)

def test_stationary_start_0324_reads_all_gauges_and_calibrates():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 03.25.31.26.DVR.mp4"
    if not path.exists():
        pytest.skip("Optional December 3 stationary-start recording unavailable")
    rows = list(replay(path, [0., .1, .2, 1., 5., 10., 20., 29.]))
    assert all(r["speed"] == 0 and not r["estimated"] and round(100*r["hp"]) == 87
               and round(100*r["fuel"]) == 45 for r in rows)
    assert [r["ready_frames"] for r in rows[:3]] == [1, 2, 3]
    assert rows[2]["state"] == "TAKE_ORDER" and rows[2]["action"] == "/cmenu"


def test_stationary_start_0335_front_view_requires_alignment():
    from src.replay_parking import replay
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 03.35.43.27.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional 03:35 parking DVR unavailable")
    rows = list(replay(path, [0., .1, .2, .7, 1.2, 1.3]))
    assert rows[0]["action"] == "camera_coarse"
    assert all(row["state"] == "CALIBRATE" and row["target"] == 0 for row in rows)
    assert all(row["speed"] == 0 and row["camera_misaligned"] for row in rows)
    assert rows[-1]["target"] == 0 and not rows[-1]["has_route_line"]


def test_0351_wall_approach_steers_back_to_asphalt():
    import cv2
    from src.ai_perception import Perception
    from src.hud_perception import HUDPerception
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 03.52.01.29.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional wall-approach DVR unavailable")
    cfg = load_config()
    ai = Perception(Path(__file__).resolve().parents[1] / "models", cpu=True)
    planner, sensors = TaxiPlanner(cfg), HUDPerception(cfg)
    capture = cv2.VideoCapture(str(path))
    try:
        for t in (20, 22, 24, 26):
            capture.set(cv2.CAP_PROP_POS_MSEC, 1000*t)
            ok, frame = capture.read()
            assert ok
            scene = ai.analyze(frame)
            hud = sensors.read(frame, scene.objects, vehicle_hud=True)
            motion = planner.decide(scene, hud, Intent("join_road"), 2, t)
            assert scene.lane.lane_offset < 0 and motion.steer < 0 and motion.target > 0
    finally:
        capture.release()


def test_0408_curve_with_unconfirmed_camera_does_not_authorize_steering():
    import cv2
    from src.ai_perception import Perception
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 04.08.27.30.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional 04:08 junction DVR unavailable")
    ai = Perception(Path(__file__).resolve().parents[1] / "models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    capture = cv2.VideoCapture(str(path))
    planner = TaxiPlanner(load_config())
    try:
        for t in (20, 21):
            capture.set(cv2.CAP_PROP_POS_MSEC, 1000*t)
            ok, frame = capture.read()
            assert ok
            scene = ai.analyze(frame)
            assert scene.lane.lane_offset > .7
            hud = replace(HUD_ROUTE, nav=Navigation(.6, has_route_line=True))
            m = planner.decide(scene, hud, Intent("drive"), 14, t)
            if t == 20:
                assert scene.camera_misaligned
            assert m.target == 0 and m.steer == 0
    finally:
        capture.release()


def test_0429_straight_dvr_distant_car_does_not_block_forward_path():
    import cv2
    from src.ai_perception import Perception
    path = Path.home() / "Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 04.29.11.31.DVR.mp4"
    if not path.is_file():
        pytest.skip("Optional 04:29 pole DVR unavailable")
    capture = cv2.VideoCapture(str(path))
    cfg = load_config()
    ai = Perception(Path(__file__).resolve().parents[1] / "models", cpu=True)
    planner = TaxiPlanner(cfg)
    try:
        for t in (6, 8, 10, 14):
            capture.set(cv2.CAP_PROP_POS_MSEC, 1000*t)
            ok, frame = capture.read()
            assert ok
            scene = ai.analyze(frame)
            hud = replace(HUD_ROUTE, nav=Navigation(1., has_route_line=True))
            motion = planner.decide(scene, hud, Intent("uturn", turn_direction=1), 0, t)
            assert motion.reason == "navigate" and 0 < motion.target <= 20
    finally:
        capture.release()
