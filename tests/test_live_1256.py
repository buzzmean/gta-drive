"""12:56 DVR: wrong camera orbit followed by a road-paint HUD rejection."""
from copy import copy
from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.ai_perception import Perception
from src.config import load_config
from src.hud_perception import HUD, Navigation, vehicle_hud_visible
from src.main_drive import cancelled_input_mission
from src.speedometer import Speedometer
from src.taxi_fsm import Intent, State, TaxiFSM

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name",["rear_lighting_1256.jpg","hud_road_paint_1256.jpg","front_1256.jpg"])
def test_visible_translucent_vehicle_hud_survives_road_texture(name):
    frame = cv2.imread(str(ROOT/"tests/fixtures"/name))
    assert vehicle_hud_visible(frame)
    assert Speedometer().read(frame) == 0
    absent = frame.copy()
    h,w = frame.shape[:2]
    absent[int(.75*h):,int(.85*w):] = 80
    assert not vehicle_hud_visible(absent)


def test_lit_rear_requests_signed_trim_instead_of_continuous_orbit():
    ai = Perception(ROOT/"models",cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    rear = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/rear_lighting_1256.jpg")))
    assert rear.camera_issue == "rear_axis_left" and rear.camera_axis_error > .025
    fsm = TaxiFSM(load_config())
    fsm.begin_camera_check()
    hud = HUD(.8,.8,Navigation(0,has_route_line=True))
    action = fsm.update(hud,0,0,camera_issue=rear.camera_issue)
    assert action.action == "camera_axis_left"  # one signed trim, not positive orbit
    front = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/front_1256.jpg")))
    assert front.camera_issue is not None
    assert fsm.state == State.CALIBRATE and not fsm.control_ready


def test_unknown_axis_after_rear_lamps_never_requests_blind_rotation():
    fsm = TaxiFSM(load_config())
    fsm.begin_camera_check()
    for now in (0.,.1,.5,.9):
        intent = fsm.camera_guard("rear_axis_unconfirmed",now,lane_offset=-.2)
        assert intent == Intent("camera_align")
        assert fsm.camera_attempts == 0
    assert fsm.camera_guard("rear_axis_unconfirmed",1.).motion == "camera_axis_unconfirmed"
    assert fsm.state == State.PAUSED


def test_cancelled_camera_keeps_spent_attempts_but_discards_confirmation():
    fsm = TaxiFSM(load_config())
    snapshot = copy(fsm)
    fsm.camera_guard("oblique_ego_view",0)
    assert fsm.camera_attempts == 1
    fsm.camera_good_frames = 2
    cancelled = cancelled_input_mission(fsm,snapshot,"camera_coarse",.1)
    assert cancelled is fsm
    assert cancelled.camera_attempts == 1 and cancelled.camera_good_frames == 0
    assert cancelled.state == State.CALIBRATE and not cancelled.control_ready


def test_vehicle_hud_not_detected_on_flat_or_random_background():
    rng = np.random.default_rng(42)
    for frame in (np.zeros((1080,1920,3),np.uint8),
                  rng.integers(0,256,(1080,1920,3),dtype=np.uint8)):
        assert not vehicle_hud_visible(frame)
