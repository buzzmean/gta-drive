from pathlib import Path
from unittest.mock import Mock

import cv2
import pytest

from src.ai_perception import Perception
from src.config import load_config
from src.game_input import GameActions
from src.hud_perception import HUD, Navigation
from src.taxi_fsm import State, TaxiFSM

ROOT = Path(__file__).resolve().parents[1]


def test_bridge_sequence_distinguishes_low_view_from_a_missing_road():
    ai = Perception(ROOT/"models",cpu=True,surface=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    start = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/bridge_start_1330.jpg")))
    assert start.camera_issue is None
    low = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/bridge_low_view_1330.jpg")))
    assert low.rear_lamps_confirmed
    assert low.camera_body_aspect > load_config()["camera"]["max_body_aspect"]
    assert low.camera_issue == "camera_pitch_low"


def test_pitch_feedback_reverses_wrong_direction_and_waits_for_confirmation():
    fsm = TaxiFSM(load_config())
    fsm.begin_camera_check()
    assert fsm.camera_guard("camera_pitch_low",0,body_aspect=1.8).action == "camera_pitch_positive"
    assert fsm.camera_guard("camera_pitch_low",.1,body_aspect=1.9).action is None
    assert fsm.camera_guard("camera_pitch_low",.6,body_aspect=1.9).action == "camera_pitch_negative"
    assert fsm.camera_guard("camera_pitch_low",1.2,body_aspect=1.7).action == "camera_pitch_negative"
    # Leaving the hard failure band is insufficient: keep a margin before
    # resuming, otherwise camera dynamics at launch cause immediate re-entry.
    assert fsm.camera_guard(None,1.8,body_aspect=1.55).action == "camera_pitch_negative"
    for now in (2.4,2.5):
        assert fsm.camera_guard(None,now,body_aspect=1.35).action is None
    assert fsm.camera_guard(None,2.6,body_aspect=1.35) is None


def test_pitch_realigns_only_after_stopping_and_preserves_delivery_leg():
    fsm = TaxiFSM(load_config())
    fsm.order_id = 8
    fsm.enter(State.DRIVE_TO_DROPOFF,0)
    fsm.control_ready = fsm.camera_calibrated = True
    hud = HUD(.9,.9,Navigation(0,has_route_line=True))
    for now in (0.,.1,.2):
        assert fsm.update(hud,12,now,camera_issue="camera_pitch_low",camera_body_aspect=1.8).action is None
    assert fsm.state == State.CALIBRATE
    assert fsm.update(hud,3,.3,camera_issue="camera_pitch_low",camera_body_aspect=1.8).action is None
    assert fsm.update(hud,0,.4,camera_issue="camera_pitch_low",camera_body_aspect=1.8).action == "camera_pitch_positive"
    for now in (1.,1.1,1.2):
        assert fsm.update(hud,0,now,camera_issue=None,camera_body_aspect=1.35).action is None
    assert fsm.state == State.DRIVE_TO_DROPOFF and fsm.order_id == 8


def test_single_pitch_outlier_does_not_latch_the_stricter_recovery_target():
    fsm = TaxiFSM(load_config())
    fsm.control_ready = fsm.camera_calibrated = True
    assert fsm.camera_guard("camera_pitch_low",0,body_aspect=1.8).action is None
    assert not fsm.camera_pitch_active
    assert fsm.camera_guard(None,.1,body_aspect=1.5) is None
    assert fsm.camera_calibrated and fsm.camera_realignments == 0


def test_pitch_limit_and_lost_view_never_fall_back_to_horizontal_orbit():
    fsm = TaxiFSM(load_config())
    for i in range(6):
        assert fsm.camera_guard("camera_pitch_low",i*.6,body_aspect=1.8).action.startswith("camera_pitch_")
    assert fsm.camera_guard("camera_pitch_low",3.6,body_aspect=1.8).motion == "camera_pitch_unconfirmed"
    assert fsm.state == State.PAUSED
    fsm = TaxiFSM(load_config())
    fsm.camera_guard("camera_pitch_low",0,body_aspect=1.8)
    assert fsm.camera_guard("rear_axis_unconfirmed",.6).action is None
    assert fsm.camera_guard("oblique_ego_view",2.7).motion == "camera_pitch_unconfirmed"


@pytest.mark.parametrize("action,sign",[("camera_pitch_positive",1),("camera_pitch_negative",-1)])
def test_vertical_sendinput_uses_smooth_mouse_steps_without_keyboard(action,sign):
    commands = []
    actions = GameActions(lambda:True,load_config())
    actions._send = lambda event:commands.append((event.value.mi.dx,event.value.mi.dy,event.value.mi.dwFlags))
    actions._hold = Mock()
    actions.execute(action,None,(0,0))
    assert len(commands) > 1
    assert all(dx == 0 and dy*sign > 0 and flags == 1 for dx,dy,flags in commands)
    assert sum(dy for _,dy,_ in commands) == sign*load_config()["camera"]["pitch_dy"]
