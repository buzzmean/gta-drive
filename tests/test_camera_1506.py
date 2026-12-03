"""Temporal regression: small axis noise must not erase the rear hemisphere."""
import json
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception,Scene,Lane
from src.corridor import perspective_lane_tube
from src.config import load_config
from src.hud_perception import HUD,Navigation
from src.taxi_fsm import State,TaxiFSM
from src.planner import TaxiPlanner

ROOT=Path(__file__).resolve().parents[1]

def ai():
    p=Perception(ROOT/'models',cpu=True,surface=True)
    p.auto_align=p.require_taillights=True
    p.axial_profile='dark_body'
    return p

def test_recorded_32_frame_delivery_leg_recovers_after_smoke_without_pausing():
    directory=ROOT/'tests/fixtures/rear_1506'
    rows=json.loads((directory/'index.json').read_text())['frames']
    p=ai()
    # DVR 14.56.14.66 at 10.25 s: last directly confirmed rear, preceding
    # first context frame (~10.75 s). Never seed from a future observation.
    clock=[rows[0]['captured_s']-.5]
    p.rear_view.clock=lambda:clock[0]
    assert p.analyze(cv2.imread(str(directory/'seed.jpg'))).camera_issue is None
    cfg=load_config()
    cfg["driving"]["max_speed"]=24
    fsm=TaxiFSM(cfg)
    planner=TaxiPlanner(cfg)
    fsm.enter(State.DRIVE_TO_DROPOFF,0.)
    fsm.control_ready=fsm.camera_calibrated=True
    hud=HUD(.98,.85,Navigation(-.19,has_route_line=True))
    for i,row in enumerate(rows):
        clock[0]=row['captured_s']
        p.allow_rear_tracking=True
        scene=p.analyze(cv2.imread(str(directory/row['file'])))
        intent=fsm.update(hud,row['speed'],clock[0]-rows[0]['captured_s'],on_road=True,
                          camera_issue=scene.camera_issue,camera_body_aspect=scene.camera_body_aspect)
        assert scene.rear_orientation_verified
        assert fsm.state==State.DRIVE_TO_DROPOFF
        assert intent.action is None
        if i>=24:
            assert scene.camera_issue is None, (i,scene.camera_issue)
            assert intent.motion=='drive'
            motion=planner.decide(scene,hud,intent,row['speed'],clock[0]-rows[0]['captured_s'])
            assert motion.target>0, (i,motion.reason,planner.diagnostics,scene.lane)
            assert motion.reason!='no_confirmed_exit'
    assert scene.rear_orientation_held
    assert fsm.camera_realignments==0

def test_hysteresis_does_not_relax_preflight_or_allow_large_axis_error(monkeypatch):
    p=ai()
    frame=cv2.imread(str(ROOT/'tests/fixtures/rear_1447/00.jpg'))
    from src.corridor import rear_body_profile
    _,box=rear_body_profile(frame)
    axis=[.03]
    monkeypatch.setattr('src.ai_perception.rear_body_profile',lambda frame:(axis[0],box))
    assert p.analyze(frame).camera_issue=='rear_axis_left'
    assert not p.rear_orientation_verified
    axis[0]=.02
    assert p.analyze(frame).camera_issue is None
    p.allow_rear_tracking=True
    axis[0]=.03
    assert p.analyze(frame).camera_issue is None
    axis[0]=.05
    assert p.analyze(frame).camera_issue=='rear_axis_left'
    assert p.rear_orientation_verified and not p.rear_axis_locked
    axis[0]=.03
    assert p.analyze(frame).camera_issue=='rear_axis_left'
    axis[0]=.02
    assert p.analyze(frame).camera_issue is None

@pytest.mark.parametrize('name',['front_1256.jpg','camera_side_0555.jpg','camera_side_0538.jpg','ego_side_0732.jpg'])
def test_front_and_side_veto_after_runtime_hysteresis(name):
    p=ai()
    assert p.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1447/00.jpg'))).camera_issue is None
    p.allow_rear_tracking=True
    assert p.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1506/23.jpg'))).camera_issue is None
    scene=p.analyze(cv2.imread(str(ROOT/'tests/fixtures'/name)))
    assert scene.camera_misaligned and not scene.rear_orientation_held
    # A bad axial view may retain rear hemisphere, but never movement permission.
    assert scene.camera_issue is not None

def test_perspective_tube_cannot_skip_a_pavement_gap_or_allow_a_side_view():
    road=np.zeros((1000,1000),np.uint8)
    road[320:420,450:550]=1
    scene=Scene(road,np.zeros_like(road),Lane((500,360),0,0),[], 'test',0)
    assert perspective_lane_tube(scene)
    road[385:390]=0
    assert not perspective_lane_tube(scene)
    road[385:390,450:550]=1
    assert not perspective_lane_tube(replace(scene,camera_issue='oblique_ego_view'))
    assert not perspective_lane_tube(replace(scene,lane=None))

