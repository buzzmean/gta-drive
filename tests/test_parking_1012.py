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

def test_1012_connected_near_path_stays_drivable_across_unstable_far_mask():
    root=Path(__file__).resolve().parents[1]
    cfg=load_config()
    ai=Perception(root/'models',cpu=True)
    ai.auto_align=ai.require_taillights=True
    ai.ego_mask=tuple(cfg['camera']['ego_mask_xyxy'])
    planner=TaxiPlanner(cfg)
    hud=HUD(.9,.8,Navigation(gps_angle=1.,has_route_line=True))
    for i,t in enumerate([10,20,30,40]):
        scene=ai.analyze(cv2.imread(str(root/f'tests/fixtures/parking_1012_{t}.jpg')))
        assert parking_side_candidate(scene,-1).state == Corridor.CONFIRMED
        result=planner.decide(scene,hud,Intent('drive'),0,i*.1)
        if i>=2:
            assert 0<result.target<=10 and result.steer<0
        road,access=scene.drivable_area.copy(),scene.access_road.copy()
        h,w=road.shape
        road[int(.55*h):int(.62*h)]=0
        access[int(.55*h):int(.62*h)]=0
        assert parking_side_candidate(replace(scene,drivable_area=road,access_road=access),-1).state != Corridor.CONFIRMED

        empty=replace(scene,drivable_area=np.zeros_like(scene.drivable_area))
        assert parking_side_candidate(empty,-1).state != Corridor.CONFIRMED
        wrong=replace(scene,camera_issue="oblique_ego_view")
        assert parking_side_candidate(wrong,-1).state != Corridor.CONFIRMED
        from types import SimpleNamespace
        obstacle=SimpleNamespace(name="person",distance=2.,box=(int(.18*w),int(.5*h),int(.2*w),int(.2*h)))
        blocked=replace(scene,objects=[obstacle])
        assert parking_side_candidate(blocked,-1).state != Corridor.CONFIRMED
