"""Rear-light dropout during a real turn, DVR 08.46.32.40, 6.4–7.7 s."""
from pathlib import Path

import cv2
import pytest

from src.ai_perception import Perception
from src.config import load_config
from src.hud_perception import HUD, Navigation
from src.planner import TaxiPlanner
from src.taxi_fsm import TaxiFSM, State

ROOT = Path(__file__).resolve().parents[1]
HUD_ROAD = HUD(.85, .87, Navigation(-.59, has_route_line=True), engine_running=True)


def ready():
    fsm = TaxiFSM(load_config())
    fsm.camera_calibrated = fsm.control_ready = True
    fsm.order_id = 1
    fsm.enter(State.DRIVE_TO_DROPOFF, 0, "JOIN_ROAD")
    return fsm


def test_real_turn_waits_without_orbit_and_resumes_same_delivery():
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    fsm, planner = ready(), TaxiPlanner(load_config())
    misses = 0
    for i in range(64, 78):
        scene = ai.analyze(cv2.imread(str(ROOT/f"tests/fixtures/camera_0846/{i}.jpg")))
        intent = fsm.update(HUD_ROAD, 5, i/10, camera_issue=scene.camera_issue,
                            on_road=planner.on_road(scene, joining=fsm.phase == "JOIN_ROAD"),
                            lane_offset=scene.lane.lane_offset if scene.lane else None)
        assert fsm.state == State.DRIVE_TO_DROPOFF
        assert intent.action is None
        motion = planner.decide(scene, HUD_ROAD, intent, 5, i/10)
        if scene.camera_issue:
            misses += 1
            assert scene.camera_issue == "rear_lights_unconfirmed"
            assert intent.motion == "camera_align" and motion.target == 0
    assert misses >= 3
    assert scene.camera_issue is None
    assert intent.motion in ("drive", "join_road")
    assert motion.target > 0
    assert fsm.order_id == 1 and fsm.camera_calibrated


@pytest.mark.parametrize("interval", [.02, .10])
def test_missing_lights_have_time_limit_not_frame_count(interval):
    fsm = ready()
    for i in range(int(.7/interval)+1):
        intent = fsm.update(HUD_ROAD, 5, i*interval, camera_issue="rear_lights_unconfirmed")
        assert intent.motion == "camera_align" and intent.action is None
        assert fsm.state != State.PAUSED
    fsm.update(HUD_ROAD, 5, .81, camera_issue="rear_lights_unconfirmed")
    assert fsm.state == State.PAUSED and fsm.pause_reason == "camera_misaligned"


def test_initial_calibration_still_requires_visible_rear_lights():
    fsm = TaxiFSM(load_config())
    for i in range(10):
        intent = fsm.update(HUD_ROAD, 0, i*.1, camera_issue="rear_lights_unconfirmed")
        assert not fsm.control_ready and fsm.state == State.CALIBRATE
        assert intent.motion not in ("drive", "join_road")


def test_oblique_view_still_pauses_after_three_frames():
    fsm = ready()
    for t in (0., .1, .2):
        intent = fsm.update(HUD_ROAD, 5, t, camera_issue="oblique_ego_view")
        assert intent.action is None
    assert fsm.state == State.PAUSED
