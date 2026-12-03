"""Street/crosswalk replay: current geometry, not an executed future route."""
from pathlib import Path
from dataclasses import replace
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception,Scene,Lane
from src.config import load_config
from src.corridor import connected_forward_access
from src.hud_perception import HUDPerception
from src.planner import TaxiPlanner
from src.speedometer import Speedometer
from src.taxi_fsm import State,TaxiFSM

ROOT=Path(__file__).resolve().parents[1]

def ai():
    p=Perception(ROOT/'models',cpu=True,surface=True)
    p.auto_align=p.require_taillights=True
    p.axial_profile='dark_body'
    return p

def test_street_1549_sequence_keeps_driving_stage_and_recovers_visible_road():
    cfg=load_config()
    cfg['driving']['max_speed']=24
    p=ai()
    planner=TaxiPlanner(cfg)
    mission=TaxiFSM(cfg)
    mission.enter(State.DRIVE_TO_DROPOFF,0.)
    mission.order_id=1
    mission.control_ready=mission.camera_calibrated=True
    sensors,meter=HUDPerception(cfg),Speedometer()
    landmarks=0
    for path in sorted((ROOT/'tests/fixtures/street_1549').glob('*.jpg')):
        t=float(path.stem)
        p.allow_rear_tracking=t>0
        p.rear_view.clock=lambda:t
        frame=cv2.imread(str(path))
        scene=p.analyze(frame)
        hud=sensors.read(frame,scene.objects,vehicle_hud=True)
        speed=meter.read(frame)
        intent=mission.update(hud,speed,t,on_road=planner.on_road(scene),
                              camera_issue=scene.camera_issue,camera_body_aspect=scene.camera_body_aspect)
        motion=planner.decide(scene,hud,intent,speed,t)
        assert mission.state==State.DRIVE_TO_DROPOFF,(t,mission.pause_reason)
        assert planner.junction_side is None  # This is NOT the old T-junction.
        if t>=7.5:
            assert motion.reason!='no_confirmed_exit',(t,planner.diagnostics)
        if t>=13.5:
            assert scene.camera_issue is None
            assert motion.target>0,(t,motion)
        landmarks+=scene.camera_axis_source=='rear_landmarks'
    assert landmarks>=5
    assert mission.paid_orders==0

@pytest.mark.parametrize('name',['front_1256.jpg','camera_side_0555.jpg','camera_side_0538.jpg','oblique_rear_1147.jpg'])
def test_landmark_fallback_rejects_front_side_and_oblique_even_after_verified_rear(name):
    p=ai()
    assert p.analyze(cv2.imread(str(ROOT/'tests/fixtures/street_1549/00.0.jpg'))).camera_issue is None
    p.allow_rear_tracking=True
    scene=p.analyze(cv2.imread(str(ROOT/'tests/fixtures'/name)))
    assert scene.camera_misaligned and scene.camera_axis_source!='rear_landmarks'

def test_roof_and_lamps_cannot_bootstrap_an_unknown_camera(monkeypatch):
    p=ai()
    monkeypatch.setattr('src.ai_perception.rear_body_profile',lambda frame:(None,None))
    scene=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/street_1549/14.0.jpg')))
    assert scene.camera_misaligned and not scene.rear_orientation_verified

def test_forward_graph_stops_at_gaps_and_never_uses_an_unknown_view():
    road=np.zeros((270,480),np.uint8)
    road[70:120,160:320]=1
    scene=Scene(road,np.zeros_like(road),Lane((240,90),0,0),[],'test',0,
                access_road=road.copy(),view_roof=.44)
    assert connected_forward_access(scene)
    assert connected_forward_access(replace(scene,camera_issue='oblique_ego_view')) is None
    gap=road.copy()
    gap[108:118]=0
    assert connected_forward_access(replace(scene,drivable_area=gap,access_road=gap)) is None
    gap=road.copy()
    gap[95:98]=0
    path=connected_forward_access(replace(scene,drivable_area=gap,access_road=gap))
    assert path and min(y for _,y in path)>=98
