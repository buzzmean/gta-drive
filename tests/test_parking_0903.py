"""DVR 09.04.27.41: stationary rear view at the roadside, before manual orbit."""
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception
from src.config import load_config
from src.corridor import Corridor, parking_side_candidate
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent
from src.hud_perception import HUD, Navigation

@pytest.fixture(scope="module")
def scenes():
    cfg = load_config()
    ai = Perception(Path(__file__).resolve().parents[1]/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.ego_mask = tuple(cfg["camera"]["ego_mask_xyxy"])
    return [ai.analyze(cv2.imread(str(Path(__file__).parent/f"fixtures/parking_0903_{t}.jpg")))
            for t in (6, 8, 10, 12)]

def test_0903_connected_asphalt_access_sequence(scenes):
    cfg = load_config()
    planner = TaxiPlanner(cfg)
    hud = HUD(None, None, Navigation(gps_angle=-.34, has_route_line=True))
    for i, scene in enumerate(scenes*3):
        assert scene.camera_issue is None
        assert parking_side_candidate(scene, -1).state == Corridor.CONFIRMED
        motion = planner.decide(scene, hud, Intent("join_road"), 0, i*.1)
        assert motion.reason not in ("no_confirmed_exit", "stuck_reverse", "camera_misaligned")
        if i >= 2:
            assert 0 < motion.target <= 14
            assert motion.steer <= 0

def test_0903_appearance_cannot_authorize_unseen_or_obstructed_path(scenes):
    s = scenes[0]
    no_model = replace(s, drivable_area=np.zeros_like(s.drivable_area))
    assert parking_side_candidate(no_model, -1).state != Corridor.CONFIRMED
    # A full transverse missing-ground band must still sever both evidence maps.
    raw, access = s.drivable_area.copy(), s.access_road.copy()
    h, w = raw.shape
    raw[int(.55*h):int(.61*h)] = 0
    access[int(.55*h):int(.61*h)] = 0
    assert parking_side_candidate(replace(s, drivable_area=raw, access_road=access), -1).state != Corridor.CONFIRMED
    side = replace(s, camera_issue="oblique_ego_view")
    assert parking_side_candidate(side, -1).state != Corridor.CONFIRMED


@pytest.mark.parametrize("name", ["person", "car"])
def test_0903_visible_object_still_blocks_side_access(scenes, name):
    from types import SimpleNamespace
    s = scenes[0]
    h, w = s.drivable_area.shape
    obstacle = SimpleNamespace(name=name, distance=3., box=(int(.20*w), int(.50*h), int(.15*w), int(.15*h)))
    blocked = replace(s, objects=[obstacle])
    assert parking_side_candidate(blocked, -1).state != Corridor.CONFIRMED
