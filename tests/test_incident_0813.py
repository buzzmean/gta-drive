"""Saved scene + recorded tick timing, not an unavailable 08:13 video replay."""
import json
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from src.ai_perception import Detection, Perception
from src.config import load_config
from src.hud_perception import HUD, Navigation
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent, State, TaxiFSM

ROOT = Path(__file__).resolve().parents[1]
HUD_ROAD = HUD(.93, .93, Navigation(-.54, has_route_line=True), engine_running=True)


@pytest.fixture(scope="module")
def scene():
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    return ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/access_lost_0813.jpg")))


def test_recorded_speeds_across_first_metres_keep_connected_left_exit(scene):
    ticks = json.loads((ROOT/"tests/data/incident_0813_ticks.json").read_text(encoding="utf8"))["ticks"]
    ticks = [row for row in ticks if 259 <= row["frame_id"] <= 285]
    assert any(row["reason"] == "no_confirmed_exit" for row in ticks)
    planner = TaxiPlanner(load_config())
    for i, row in enumerate(ticks):
        motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), row["speed"], row["t"])
        if i >= 2:
            assert 0 < motion.target <= 12 and motion.steer < 0
            assert motion.reason != "no_confirmed_exit"


@pytest.mark.parametrize("failure", ["gap", "person", "car", "camera"])
def test_connected_path_never_coasts_through_missing_evidence(scene, failure):
    planner = TaxiPlanner(load_config())
    for t in (0., .1, .2):
        motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), 0, t)
    assert motion.target > 0
    lost = replace(scene, drivable_area=scene.drivable_area.copy())
    h, w = lost.drivable_area.shape
    if failure == "gap":
        lost.drivable_area[int(.50*h):int(.54*h)] = 0
    elif failure == "camera":
        lost.camera_issue = "oblique_ego_view"
    else:
        lost.objects = [Detection(failure, .99, (int(.22*w), int(.50*h), int(.12*w), int(.20*h)), 4)]
    assert planner.decide(lost, HUD_ROAD, Intent("join_road"), 8, .3).target == 0
    assert planner.decide(scene, HUD_ROAD, Intent("join_road"), 4, .4).target == 0
    planner.decide(scene, HUD_ROAD, Intent("join_road"), 2, .5)
    assert planner.decide(scene, HUD_ROAD, Intent("join_road"), 0, .6).target > 0


def calibrated_mission():
    fsm = TaxiFSM(load_config())
    fsm.control_ready = fsm.camera_calibrated = True
    fsm.order_id = 1
    fsm.enter(State.DRIVE_TO_DROPOFF, 0, "JOIN_ROAD")
    return fsm


def test_0832_join_road_uses_left_apron_even_when_far_curve_is_visible():
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    scene = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/access_0832.jpg")))
    from src.corridor import curved_pavement
    assert scene.camera_issue is None
    assert curved_pavement(scene, -1) and not curved_pavement(scene, 1)
    planner = TaxiPlanner(load_config())
    for i, speed in enumerate((0, 0, 0, 2, 4, 8)):
        motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), speed, i*.1)
        if i >= 2:
            assert 0 < motion.target <= 12
            assert motion.steer < 0


def test_moving_lamp_dropout_stops_motion_without_reentering_calibrate():
    fsm = calibrated_mission()
    sequence = [(0., None), (.1, "rear_lights_unconfirmed"), (.2, "rear_lights_unconfirmed"),
                (.3, None), (.4, "rear_lights_unconfirmed"), (.5, None)]
    for t, issue in sequence:
        intent = fsm.update(HUD_ROAD, 8, t, camera_issue=issue)
        assert fsm.state == State.DRIVE_TO_DROPOFF
        assert intent.action is None
        if issue:
            assert intent.motion == "camera_align"  # Zero motion, never blind driving.
        else:
            assert intent.motion in ("drive", "join_road")


def test_persistent_real_side_view_still_pauses_without_rotating():
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    scene = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/camera_side_0814.jpg")))
    assert scene.camera_issue == "oblique_ego_view"
    fsm = calibrated_mission()
    for t in (0., .1, .2):
        assert fsm.update(HUD_ROAD, 8, t, camera_issue=scene.camera_issue).action is None
    assert fsm.state == State.PAUSED and fsm.pause_reason == "camera_misaligned"
