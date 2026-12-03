"""Whole bridge replay, including the final cropped YOLO ego box."""
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception
from src.config import load_config
from src.corridor import matched_roof,short_forward_ground
from src.hud_perception import HUDPerception,HUD,Navigation
from src.planner import TaxiPlanner
from src.speedometer import Speedometer
from src.taxi_fsm import Intent

ROOT=Path(__file__).resolve().parents[1]

def ai():
    p=Perception(ROOT/'models',cpu=True,surface=True)
    p.auto_align=p.require_taillights=True
    p.axial_profile='dark_body'
    return p

def test_bridge_sequence_has_no_camera_failure_or_perception_triggered_reverse():
    cfg=load_config()
    cfg['driving']['max_speed']=24
    p=ai()
    planner=TaxiPlanner(cfg)
    sensors,meter=HUDPerception(cfg),Speedometer()
    zero_since=None
    for path in sorted((ROOT/'tests/fixtures/bridge_1649').glob('*.jpg')):
        t=float(path.stem)
        p.allow_rear_tracking=t>0
        p.rear_view.clock=lambda:t
        frame=cv2.imread(str(path))
        scene=p.analyze(frame)
        assert scene.camera_issue is None,(t,scene.camera_issue)
        hud=sensors.read(frame,scene.objects,vehicle_hud=True)
        speed=meter.read(frame)
        motion=planner.decide(scene,hud,Intent('drive'),speed,t)
        assert motion.reason not in ('stuck_reverse','recovery_stop','camera_misaligned')
        if motion.reason in ('no_confirmed_exit','confirming_exit'):
            zero_since=t if zero_since is None else zero_since
            assert t-zero_since<cfg['driving']['unknown_exit_recovery_s'],(t,motion.reason)
        else:
            zero_since=None
    assert motion.target>0 and motion.reason=='short_horizon_follow'


def test_cropped_ego_box_uses_measured_roof_but_front_and_side_do_not_pass():
    p=ai()
    assert p.analyze(cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/00.0.jpg'))).camera_issue is None
    p.allow_rear_tracking=True
    scene=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/camera_1650/31.jpg')))
    assert scene.camera_box_corrected and scene.camera_issue is None
    for name in ('front_1256.jpg','camera_side_0555.jpg','camera_side_0538.jpg','oblique_rear_1147.jpg'):
        assert p.analyze(cv2.imread(str(ROOT/'tests/fixtures'/name))).camera_misaligned


def test_sign_is_measured_through_haze_without_authorizing_camera_by_itself():
    frame=cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/25.0.jpg'))
    base=matched_roof(frame)
    changed=matched_roof(cv2.convertScaleAbs(frame,alpha=.6,beta=70))
    assert base and changed and abs(base[1]-changed[1])<.01


def test_forward_acquisition_does_not_authorize_an_unseen_frame():
    p=ai()
    p.analyze(cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/00.0.jpg')))
    p.allow_rear_tracking=True
    a=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/05.0.jpg')))
    b=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/05.5.jpg')))
    planner=TaxiPlanner(load_config())
    hud=HUD(.9,.9,Navigation(0,has_route_line=True))
    assert planner.decide(a,hud,Intent('drive'),8,0.).target>0
    assert planner.center_acquired
    blank=np.zeros_like(a.drivable_area)
    lost=replace(a,drivable_area=blank,access_road=None,forward_access_road=None,lane=None)
    assert planner.decide(lost,hud,Intent('drive'),8,.1).target==0
    assert planner.decide(b,hud,Intent('drive'),8,.2).target>0


def test_short_horizon_requires_both_sides_and_front_witness():
    p=ai()
    p.analyze(cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/00.0.jpg')))
    p.allow_rear_tracking=True
    scene=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/bridge_1649/35.0.jpg')))
    assert short_forward_ground(scene)
    road=scene.drivable_area.copy()
    access=scene.access_road.copy() if scene.access_road is not None else np.zeros_like(road)
    h,w=road.shape
    road[:, :round(.37*w)]=0
    access[:, :round(.37*w)]=0
    assert not short_forward_ground(replace(scene,drivable_area=road,access_road=access))
    assert not short_forward_ground(replace(scene,camera_issue='oblique_ego_view'))
