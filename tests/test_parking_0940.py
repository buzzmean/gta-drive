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

def test_0940_road_above_observed_roof_remains_connected():
    root=Path(__file__).resolve().parents[1]
    cfg=load_config()
    ai=Perception(root/'models',cpu=True)
    ai.auto_align=ai.require_taillights=True
    ai.ego_mask=tuple(cfg['camera']['ego_mask_xyxy'])
    planner=TaxiPlanner(cfg)
    hud=HUD(.9,.8,Navigation(gps_angle=1.,has_route_line=True))
    for i,t in enumerate([8,10,14]):
        scene=ai.analyze(cv2.imread(str(root/f'tests/fixtures/parking_0940_{t}.jpg')))
        assert parking_side_candidate(scene,-1).state == Corridor.CONFIRMED
        result=planner.decide(scene,hud,Intent('join_road'),0,i*.1)
        if i==2:
            assert 0<result.target<=10 and result.steer<=0
            if result.steer == 0:
                from src.corridor import forward_candidate
                assert forward_candidate(scene,0).state == Corridor.CONFIRMED
        road,access=scene.drivable_area.copy(),scene.access_road.copy()
        h,w=road.shape
        road[int(.55*h):int(.62*h)]=0
        access[int(.55*h):int(.62*h)]=0
        assert parking_side_candidate(replace(scene,drivable_area=road,access_road=access),-1).state != Corridor.CONFIRMED
