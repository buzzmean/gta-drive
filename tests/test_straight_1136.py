from pathlib import Path
from dataclasses import replace
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception,Scene,Lane
from src.config import load_config
from src.planner import TaxiPlanner
from src.hud_perception import HUD,Navigation
from src.taxi_fsm import Intent

@pytest.mark.parametrize("offset",[-.07,0,.07])
@pytest.mark.parametrize("heading",[-1.,-.4,.4,1.])
def test_centered_lane_does_not_steer_from_noisy_far_heading(offset,heading):
    p=TaxiPlanner(load_config())
    mask=np.ones((100,200),np.uint8)
    s=Scene(mask,mask*0,Lane((100,40),offset,heading),[],"CPU",0)
    hud=HUD(.9,.9,Navigation(-.15,has_route_line=True))
    result=p.decide(s,hud,Intent("drive"),15,0)
    assert result.target>0 and result.steer==0
    if abs(heading)>.6:
        assert result.target<=load_config()["driving"]["yard_speed"]


@pytest.mark.parametrize("t",[0,5])
def test_1136_real_straight_center_does_not_follow_heading_noise(t):
    root=Path(__file__).resolve().parents[1]
    ai=Perception(root/"models",cpu=True)
    ai.auto_align=ai.require_taillights=ai.allow_rear_tracking=True
    ai.ego_mask=tuple(load_config()["camera"]["ego_mask_xyxy"])
    s=ai.analyze(cv2.imread(str(root/f"tests/fixtures/straight_1136_{t}.jpg")))
    assert abs(s.lane.lane_offset)<.08
    p=TaxiPlanner(load_config())
    assert p.road_steering(s,-.15,False)==0


def test_near_access_turns_gently_after_forward_motion_on_straight(monkeypatch):
    from src.corridor import Candidate,Corridor
    p=TaxiPlanner(load_config())
    p.had_forward_motion=True
    mask=np.ones((100,200),np.uint8)
    s=Scene(mask,mask*0,Lane((85,40),-.2,0),[],"CPU",0)
    def candidate(s,d,*a):
        return Candidate(d,Corridor.CONFIRMED if d==-1 else Corridor.UNKNOWN,"visible_asphalt" if d==-1 else "pavement_unseen")
    monkeypatch.setattr("src.planner.forward_candidate",candidate)
    monkeypatch.setattr("src.planner.parking_side_candidate",candidate)
    monkeypatch.setattr("src.planner.curved_pavement",lambda *a,**k:False)
    hud=HUD(.9,.9,Navigation(-.1,has_route_line=True))
    for i in range(3):motion=p.decide(s,hud,Intent("drive"),5,i*.1)
    assert motion.target>0 and -.18<=motion.steer<0


def test_asymmetric_road_margin_keeps_small_bias_towards_pavement():
    p=TaxiPlanner(load_config())
    mask=np.zeros((100,200),np.uint8)
    mask[:,:120]=1
    s=Scene(mask,mask*0,Lane((93,40),-.07,1.),[],"CPU",0)
    steer=p.road_steering(s,.7,False)
    assert -.08<steer<0
