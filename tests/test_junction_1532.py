"""DVR counterfactual: T-junction commands, not proof of an executed turn."""
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception,Scene,Lane,Detection
from src.config import load_config
from src.corridor import junction_side_candidate,Corridor
from src.hud_perception import HUDPerception,HUD,Navigation
from src.planner import TaxiPlanner
from src.speedometer import Speedometer
from src.taxi_fsm import Intent

ROOT=Path(__file__).resolve().parents[1]

def perception():
    p=Perception(ROOT/'models',cpu=True,surface=True)
    p.auto_align=p.require_taillights=True
    p.axial_profile='dark_body'
    return p

def junction_scene():
    return perception().analyze(cv2.imread(str(ROOT/'tests/fixtures/junction_1532/11.0.jpg')))

def test_recorded_approach_brakes_then_selects_left_turn_instead_of_deadlocking():
    p=perception()
    cfg=load_config()
    cfg['driving']['max_speed']=24
    planner=TaxiPlanner(cfg)
    sensors,meter=HUDPerception(cfg),Speedometer()
    turns=[]
    for path in sorted((ROOT/'tests/fixtures/junction_1532').glob('*.jpg')):
        t=float(path.stem)
        p.allow_rear_tracking=t>0
        p.rear_view.clock=lambda:t
        frame=cv2.imread(str(path))
        scene=p.analyze(frame)
        hud=sensors.read(frame,scene.objects,vehicle_hud=True)
        speed=meter.read(frame)
        motion=planner.decide(scene,hud,Intent('drive'),speed,t)
        if t>=8:
            assert motion.reason in ('junction_confirming','junction_approach','junction_turn'),(t,motion)
            assert 0<=motion.target<=10
            if motion.reason=="junction_confirming": assert motion.target==0
            assert motion.steer<=0
            if speed>12: assert motion.steer==0 and motion.target==0
            turns.append((t,motion))
    assert any(m.steer<0 for _,m in turns)
    assert planner.junction_side==-1

def started(scene):
    planner=TaxiPlanner(load_config())
    hud=HUD(.9,.9,Navigation(-.5,curvature=.5,has_route_line=True))
    for t in (0.,.1,.2):motion=planner.decide(scene,hud,Intent('drive'),5,t)
    assert motion.reason=='junction_turn' and motion.steer<0
    return planner,hud

def test_turn_requires_fresh_line_and_current_side_pavement():
    scene=junction_scene()
    planner,hud=started(scene)
    missing=replace(hud,nav=Navigation())
    assert planner.decide(scene,missing,Intent('drive'),5,.3).target==0
    road=scene.drivable_area.copy()
    road[:, :round(.37*road.shape[1])]=0
    assert junction_side_candidate(replace(scene,drivable_area=road),-1).state!=Corridor.CONFIRMED
    assert planner.decide(replace(scene,drivable_area=road),hud,Intent('drive'),5,.4).target==0

def test_live_turn_does_not_flip_side_and_exits_after_three_forward_frames():
    scene=junction_scene()
    planner,hud=started(scene)
    opposite=replace(hud,nav=Navigation(.5,curvature=.5,has_route_line=True))
    assert planner.decide(scene,opposite,Intent('drive'),5,.3).steer<0
    road=np.ones_like(scene.drivable_area)
    straight=replace(scene,drivable_area=road,lane=Lane((road.shape[1]//2,round(.36*road.shape[0])),0,0))
    forward=replace(hud,nav=Navigation(0,has_route_line=True))
    for t in (.4,.5):
        planner.decide(straight,forward,Intent('drive'),5,t)
        assert planner.junction_side==-1
    planner.decide(straight,forward,Intent('drive'),5,.6)
    assert planner.junction_side is None

@pytest.mark.parametrize('kind',['red','person','camera','timeout'])
def test_turn_cannot_override_safety_or_run_forever(kind):
    scene=junction_scene()
    planner,hud=started(scene)
    red=kind=='red'
    if kind=='camera':scene=replace(scene,camera_issue='oblique_ego_view')
    if kind=='person':scene=replace(scene,objects=[Detection('person',.99,(750,470,300,450),3)])
    motion=planner.decide(scene,hud,Intent('drive'),5,9. if kind=='timeout' else .3,red)
    assert motion.target==0
    if kind=='timeout':assert motion.reason=='junction_turn_timeout'
