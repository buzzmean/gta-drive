from dataclasses import replace
import numpy as np
import pytest
from src.ai_perception import Scene,Lane
from src.config import load_config
from src.planner import TaxiPlanner
from src.hud_perception import HUD,Navigation
from src.taxi_fsm import Intent


def scene():
    road=np.ones((100,200),np.uint8)
    return Scene(road,road*0,Lane((100,40),0,0),[],"CPU",0,visual_motion=2.)


def test_slow_stop_start_forward_progress_rearms_finite_recovery_budget():
    p=TaxiPlanner(load_config())
    p.reverse_attempts=2
    hud=HUD(.9,.9,Navigation(0.,has_route_line=True))
    for i in range(120):
        # Never holds >=5 km/h for two seconds: this is a slow courtyard exit.
        speed=6 if i%15<12 else 0
        p.decide(scene(),hud,Intent("join_road"),speed,i*.1)
    assert p.reverse_attempts==0
    assert not p.exhausted


@pytest.mark.parametrize("speed,estimated,motion",[(0,False,4.),(1,False,4.),(6,True,4.),(6,False,0.)])
def test_unknown_or_stationary_or_camera_motion_does_not_restore_recovery(speed,estimated,motion):
    p=TaxiPlanner(load_config())
    p.reverse_attempts=2
    hud=HUD(.9,.9,Navigation(0.,has_route_line=True))
    for i in range(10):
        p.decide(replace(scene(),visual_motion=motion),hud,Intent("join_road"),speed,i*.1,speed_estimated=estimated)
    assert p.reverse_attempts>=2
    assert p.forward_progress_m==0


def test_reverse_motion_is_not_positive_route_progress():
    p=TaxiPlanner(load_config())
    p.forward_progress_m=2.
    p.last_decision=0.
    p.last_progress_speed=4
    p.diagnostics={"reason":"stuck_reverse"}
    hud=HUD(.9,.9,Navigation(0.,has_route_line=True))
    p.decide(scene(),hud,Intent("join_road"),4,.1)
    assert p.forward_progress_m<2.


def test_coasting_after_reverse_cannot_be_counted_as_forward_progress():
    p=TaxiPlanner(load_config())
    p.last_decision=0.
    p.last_progress_speed=5
    p.diagnostics={"reason":"stuck_reverse"}
    p.reverse_attempts=2
    hud=HUD(.9,.9,Navigation(0.,has_route_line=True))
    for i in range(1,30):
        p.decide(scene(),hud,Intent("join_road"),5,i*.1)
    assert p.forward_progress_m==0
    assert p.reverse_attempts==2
    p.decide(scene(),hud,Intent("join_road"),0,3.)
    for i in range(31,40):
        p.decide(scene(),hud,Intent("join_road"),5,i*.1)
    assert p.forward_progress_m>0


@pytest.mark.parametrize("interval",[.05,.1,.2])
def test_progress_uses_flow_per_second_instead_of_one_pixel_per_tick(interval):
    p=TaxiPlanner(load_config())
    p.reverse_attempts=2
    hud=HUD(.9,.9,Navigation(0.,has_route_line=True))
    # Recorded 11:09 run: speed 7–13, optical flow ~0.2–0.7 per 0.1 s.
    for i in range(round(1.7/interval)+1):
        p.decide(replace(scene(),visual_motion=3*interval),hud,Intent("join_road"),10,i*interval)
    assert p.reverse_attempts==0
    assert p.forward_progress_m<4
