"""Real frames from Desktop 2026.12.03 - 08.38.45.39.mp4 (32.1 seconds)."""
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from src.ai_perception import Detection, Perception
from src.config import load_config
from src.hud_perception import HUD, Navigation
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent

ROOT = Path(__file__).resolve().parents[1]
TIMES = (0, 5, 10, 15, 20, 30)
HUD_ROAD = HUD(.85, .88, Navigation(-.56, has_route_line=True))


@pytest.fixture(scope="module")
def scenes():
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    return [ai.analyze(cv2.imread(str(ROOT/f"tests/fixtures/exit_0838/{t}.jpg"))) for t in TIMES]


def test_real_sequence_keeps_left_access_when_central_candidate_appears(scenes):
    planner = TaxiPlanner(load_config())
    for i, scene in enumerate(scenes):
        assert scene.camera_issue is None
        # Replay perception transitions; no throttle feedback or simulated movement.
        motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), 4 if i == 1 else 0, i*.1)
        if i >= 2:
            assert 0 < motion.target <= 12
            assert motion.steer < 0
            assert planner.diagnostics["selected"] == -1


@pytest.mark.parametrize("failure", ["gap", "car", "person", "camera"])
def test_acquired_access_never_overrides_new_hazard(scenes, failure):
    planner = TaxiPlanner(load_config())
    scene = scenes[-1]
    for t in (0., .1, .2):
        motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), 0, t)
    assert motion.target > 0
    bad = replace(scene, drivable_area=scene.drivable_area.copy())
    h, w = bad.drivable_area.shape
    if failure == "gap":
        bad.drivable_area[int(.48*h):int(.58*h)] = 0
    elif failure == "camera":
        bad.camera_issue = "oblique_ego_view"
    else:
        bad.objects = [Detection(failure, .99, (int(.20*w), int(.48*h), int(.18*w), int(.22*h)), 3)]
    assert planner.decide(bad, HUD_ROAD, Intent("join_road"), 4, .3).target == 0


def test_full_0838_dvr_retains_exit_after_menu_and_first_metres():
    path = Path.home()/"Videos/NVIDIA/Desktop/Desktop 2026.12.03 - 08.38.45.39.mp4"
    if not path.is_file():
        pytest.skip("Optional full 08:38 DVR unavailable; six committed frames still run")
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    planner = TaxiPlanner(load_config())
    capture = cv2.VideoCapture(str(path))
    driving = 0
    try:
        for i in range(63):
            t = i*.5
            capture.set(cv2.CAP_PROP_POS_MSEC, t*1000)
            ok, frame = capture.read()
            assert ok
            scene = ai.analyze(frame)
            # Isolate path selection from OCR/recovery feedback in a stationary
            # recorded scene. No executor, keyboard hook or real input is used.
            motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), 4, t,
                                    recovery_enabled=False)
            assert motion.reason not in ("no_confirmed_exit", "stuck_unrecoverable")
            if scene.camera_issue:
                assert motion.target == 0
            elif motion.target > 0:
                driving += 1
                assert motion.target <= 12 and motion.steer < 0
            else:
                assert motion.reason == "confirming_exit"
    finally:
        capture.release()
    assert driving >= 55  # Stops for menu occlusion and fresh reconfirmation only.
