"""Regressions for the stopped personal-car delivery at 07:11; no live input."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.ai_perception import Perception, Detection
from src.hud_perception import HUD, Navigation, VitalFilter
from src.planner import TaxiPlanner
from src.taxi_fsm import TaxiFSM, State, Intent


HUD_ROUTE = HUD(.6857142857, .71134, Navigation(-.88, has_route_line=True))


@pytest.mark.parametrize("field", ["health", "fuel"])
def test_two_bad_arc_frames_do_not_latch_low_value(field):
    filt, mission = VitalFilter(), TaxiFSM(load_config())
    mission.enter(State.DRIVE_TO_PICKUP, 0, "JOIN_ROAD")
    normal = getattr(HUD_ROUTE, field)
    # Actual health sequence: 69%, 0%, 23%, then back to 69%.
    for i, value in enumerate([normal]*5 + [0., .227 if field == "health" else .02] + [normal]*12):
        hud = filt.update(replace(HUD_ROUTE, **{field: value}), i*.08)
        assert mission.vital_issue(hud, i*.08, 0) is None
        if i >= 8:
            assert getattr(hud, field) == pytest.approx(normal)


@pytest.mark.parametrize("field,value,reason", [("health", .20, "low_hp"), ("fuel", .02, "fuel_critical")])
def test_sustained_critical_vitals_still_stop(field, value, reason):
    filt, mission = VitalFilter(), TaxiFSM(load_config())
    mission.enter(State.DRIVE_TO_PICKUP, 0, "JOIN_ROAD")
    failures = []
    for i in range(15):
        hud = filt.update(HUD_ROUTE if i < 5 else replace(HUD_ROUTE, **{field: value}), i*.08)
        failures.append(mission.vital_issue(hud, i*.08, 0))
    assert reason in failures[5:12]


@pytest.fixture(scope="module")
def parking_scene():
    ai = Perception(Path(__file__).resolve().parents[1] / "models", cpu=True)
    cfg = load_config()["camera"]
    ai.auto_align = ai.require_taillights = True
    ai.ego_mask = cfg["ego_mask_xyxy"]
    return ai.analyze(cv2.imread(str(Path(__file__).parent / "fixtures/parking_rear_0711.jpg")))


def test_recorded_parking_chooses_connected_right_asphalt(parking_scene):
    assert parking_scene.camera_issue is None
    assert parking_scene.lane.lane_offset > .5
    planner = TaxiPlanner(load_config())
    for t in (0., .1, .2):
        motion = planner.decide(parking_scene, HUD_ROUTE, Intent("join_road"), 0, t)
    assert 0 < motion.target <= 12 and motion.steer > 0
    assert planner.diagnostics["selected"] == 1
    assert not planner.on_road(parking_scene, joining=True)
    mission = TaxiFSM(load_config())
    mission.control_ready = True
    mission.enter(State.DRIVE_TO_PICKUP, 0, "JOIN_ROAD")
    for t in (2., 2.1, 2.2, 3.):
        intent = mission.update(HUD_ROUTE, 5, t, on_road=planner.on_road(parking_scene, joining=True))
        assert intent.motion == "join_road" and mission.phase == "JOIN_ROAD"
    # Once the front lane is seen and centred, three moving frames release
    # the parking phase without changing the order or accepting arrival.
    mask = np.ones_like(parking_scene.drivable_area)
    from src.ai_perception import Lane
    road = replace(parking_scene, drivable_area=mask, lane=Lane((mask.shape[1]//2, 350), 0, 0))
    for t in (3.1, 3.2, 3.3):
        intent = mission.update(HUD_ROUTE, 5, t, on_road=planner.on_road(road, joining=True))
    assert intent.motion == "drive" and mission.phase == "open"


@pytest.mark.parametrize("failure", ["gap", "grass", "person", "car", "camera"])
def test_parking_exit_still_requires_pavement_and_clear_view(parking_scene, failure):
    road = parking_scene.drivable_area.copy()
    scene = replace(parking_scene, drivable_area=road, objects=[])
    h, w = road.shape
    if failure == "gap":
        road[int(.44*h):int(.46*h)] = 0
    elif failure == "grass":
        road[:] = 0
    elif failure == "camera":
        scene = replace(scene, camera_issue="oblique_ego_view")
    else:
        scene.objects.append(Detection(failure, .99, (int(.65*w), int(.40*h), int(.10*w), int(.14*h)), 4))
    planner = TaxiPlanner(load_config())
    for t in (0., .1, .2):
        assert planner.decide(scene, HUD_ROUTE, Intent("join_road"), 0, t).target == 0


def test_parking_path_needs_fresh_confirmations_and_releases_on_loss(parking_scene):
    planner = TaxiPlanner(load_config())
    for t in (0., 0., 0., .1, 1., 1.1):
        assert planner.decide(parking_scene, HUD_ROUTE, Intent("join_road"), 0, t).target == 0
    assert planner.decide(parking_scene, HUD_ROUTE, Intent("join_road"), 0, 1.2).target > 0
    lost = replace(parking_scene, drivable_area=parking_scene.drivable_area*0)
    assert planner.decide(lost, HUD_ROUTE, Intent("join_road"), 1, 1.3).target == 0
