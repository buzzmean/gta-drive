from pathlib import Path
from dataclasses import replace
import cv2
from src.ai_perception import Perception
from src.hud_perception import engine_running, HUD, Navigation
from src.config import load_config
from src.taxi_fsm import TaxiFSM, State


def test_oblique_rear_cannot_authorize_forward_corridor():
    frame=cv2.imread(str(Path(__file__).parent/'fixtures/oblique_rear_0739.jpg'))
    ai=Perception(Path(__file__).resolve().parents[1]/'models',cpu=True)
    ai.auto_align=ai.require_taillights=True
    scene=ai.analyze(frame)
    assert scene.camera_issue=='oblique_ego_view'
    mission=TaxiFSM(load_config())
    for t in (0.,.1,.2):
        mission.update(HUD(.9,.5,Navigation()),0,t,camera_issue=scene.camera_issue)
    assert not mission.control_ready and mission.state==State.CALIBRATE
    assert engine_running(frame) is False  # Grey colour is not proof of an engine stop.


def test_brief_grey_icon_after_confirmed_start_does_not_pause_or_toggle():
    f=TaxiFSM(load_config()); f.order_id=1
    f.enter(State.DRIVE_TO_PICKUP,0,'JOIN_ROAD')
    hud=HUD(.9,.8,Navigation(),engine_running=False)
    for t in (0.,.1,.2): f.engine_guard(hud,0,t,True)
    for t in (.3,.4,.5): f.engine_guard(replace(hud,engine_running=True),0,t,True)
    assert f.engine_wait is None
    for t in (.6,.7,.8):
        result=f.engine_guard(hud,0,t,True)
        assert result is None or result.action is None
    assert f.pause_reason is None
    assert f.engine_guard(replace(hud, engine_running=True), 0, .9, True) is None
    assert f.engine_uncertain_since is None
