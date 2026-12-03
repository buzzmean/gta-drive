from pathlib import Path
from dataclasses import replace
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception,Scene,Lane,Detection
from src.config import load_config
from src.planner import TaxiPlanner
from src.hud_perception import HUD,Navigation
from src.taxi_fsm import Intent

@pytest.fixture(scope="module")
def yard():
    root=Path(__file__).resolve().parents[1]
    ai=Perception(root/"models",cpu=True)
    ai.auto_align=ai.require_taillights=ai.allow_rear_tracking=True
    ai.ego_mask=tuple(load_config()["camera"]["ego_mask_xyxy"])
    return ai.analyze(cv2.imread(str(root/"tests/fixtures/recovery_1118_15.jpg")))

HUD_ROAD=HUD(.9,.9,Navigation(-.85,has_route_line=True))

def planner():
    p=TaxiPlanner(load_config())
    road=np.ones((100,200),np.uint8)
    s=Scene(road,road*0,Lane((100,40),0,0),[],"CPU",0,visual_motion=1.)
    for t in (0.,.1):p.decide(s,HUD_ROAD,Intent("join_road"),5,t)
    assert p.had_forward_motion
    return p


def test_1118_unknown_forward_exit_can_reposition_on_confirmed_rear_ground(yard):
    p=planner()
    for i in range(32):
        motion=p.decide(yard,HUD_ROAD,Intent("join_road"),0,.2+i*.1)
    assert motion.reason=="stuck_reverse"
    assert motion.rear_confirmed and not motion.stall_recovery
    assert motion.steer>0  # reverse right to reorient the nose left
    assert motion.reverse_until>3.3


@pytest.mark.parametrize("veto",["initial","rear_unknown","rear_person","red","camera","estimated"])
def test_unknown_exit_recovery_cannot_bypass_safety(yard,veto):
    p=TaxiPlanner(load_config()) if veto=="initial" else planner()
    s=yard
    if veto=="rear_unknown":
        road=s.drivable_area.copy()
        road[int(.84*road.shape[0]):]=0
        s=replace(s,drivable_area=road,rear_grass=(False,False))
    if veto=="rear_person":
        h,w=s.drivable_area.shape
        s=replace(s,objects=[Detection("person",.99,(int(.48*w),int(.85*h),int(.2*w),int(.12*h)),2)])
    if veto=="camera":s=replace(s,camera_issue="oblique_ego_view")
    for i in range(40):
        motion=p.decide(s,HUD_ROAD,Intent("join_road"),0,.2+i*.1,
                        red=veto=="red",speed_estimated=veto=="estimated")
        assert motion.reason!="stuck_reverse"


def test_unknown_exit_reposition_has_finite_attempt_budget(yard):
    p=planner()
    p.reverse_attempts=3
    for i in range(32):motion=p.decide(yard,HUD_ROAD,Intent("join_road"),0,.2+i*.1)
    assert motion.reason=="stuck_unrecoverable"
