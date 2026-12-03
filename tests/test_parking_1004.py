from pathlib import Path
import cv2
import numpy as np
from dataclasses import replace
from src.ai_perception import Perception
from src.config import load_config
from src.corridor import parking_side_candidate, Corridor
from src.planner import TaxiPlanner
from src.hud_perception import HUD, Navigation
from src.taxi_fsm import Intent

def test_1004_side_access_meets_independent_forward_surface():
    root=Path(__file__).resolve().parents[1]
    cfg=load_config()
    ai=Perception(root/'models',cpu=True)
    ai.auto_align=ai.require_taillights=True
    ai.ego_mask=tuple(cfg['camera']['ego_mask_xyxy'])
    planner=TaxiPlanner(cfg)
    hud=HUD(.9,.8,Navigation(gps_angle=1.,has_route_line=True))
    for i,t in enumerate([10,20,20]):
        scene=ai.analyze(cv2.imread(str(root/f'tests/fixtures/parking_1004_{t}.jpg')))
        assert parking_side_candidate(scene,-1).state == Corridor.CONFIRMED
        result=planner.decide(scene,hud,Intent('drive'),0,i*.1)
        if i==2:
            assert 0<result.target<=10 and result.steer<0
        road,access=scene.drivable_area.copy(),scene.access_road.copy()
        h,w=road.shape
        road[int(.55*h):int(.62*h)]=0
        access[int(.55*h):int(.62*h)]=0
        assert parking_side_candidate(replace(scene,drivable_area=road,access_road=access),-1).state != Corridor.CONFIRMED


def test_person_in_other_candidate_does_not_veto_free_left_corridor(monkeypatch):
    from src.ai_perception import Scene, Lane
    from src.corridor import Candidate
    cfg=load_config()
    road=np.ones((100,200),np.uint8)
    scene=Scene(road,road*0,Lane((80,40),-.2,0),[],"CPU",0)
    hud=HUD(.9,.9,Navigation(gps_angle=-.2,has_route_line=True))
    def candidate(s,d,*args):
        return Candidate(d,Corridor.CONFIRMED if d==-1 else Corridor.BLOCKED,
                         "person" if d==1 else "visible_asphalt" if d==-1 else "pavement_unseen")
    monkeypatch.setattr("src.planner.forward_candidate",candidate)
    monkeypatch.setattr("src.planner.parking_side_candidate",candidate)
    monkeypatch.setattr("src.planner.curved_pavement",lambda *args,**kwargs:True)
    planner=TaxiPlanner(cfg)
    for i in range(3):
        result=planner.decide(scene,hud,Intent("join_road"),5,i*.1)
    assert result.target>0 and result.steer<0
    # Person in the central path still has priority over any side opening.
    monkeypatch.setattr("src.planner.forward_candidate",lambda s,d,*a:
                        Candidate(d,Corridor.BLOCKED,"person") if d==0 else candidate(s,d))
    assert planner.decide(scene,hud,Intent("join_road"),5,.3).reason=="pedestrian"
