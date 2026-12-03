"""Coordinate contracts for the full-route pipeline (no real game input)."""
from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.ai_perception import Perception, Scene, lane_geometry
from src.config import load_config
from src.corridor import rear_axis_error
from src.hud_perception import HUD, Navigation, trace_route
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent, State, TaxiFSM

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,side", [("axial_rear_1118.jpg", 0),
                                      ("camera_rear_small_0450.jpg", 0),
                                      ("oblique_rear_1147.jpg", 1),
                                      ("oblique_rear_1026.jpg", -1)])
def test_actual_vehicle_axis_independent_of_asphalt(name, side):
    frame = cv2.imread(str(ROOT / "tests/fixtures" / name))
    error = rear_axis_error(frame)
    assert error is not None
    if side:
        assert error*side > .025
    else:
        assert abs(error) <= .025


def test_rear_lamps_are_not_enough_for_camera_acceptance():
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    for warm in (False, True):
        ai.allow_rear_tracking = warm
        frame = cv2.imread(str(ROOT/"tests/fixtures/oblique_rear_1147.jpg"))
        scene = ai.analyze(frame)
        assert scene.camera_issue == "rear_axis_left"
        assert not scene.rear_view_tracked
        motion = TaxiPlanner(load_config()).decide(scene, HUD(.9,.9,Navigation()), Intent("drive"), 0, 0)
        assert motion.target == 0
    scene = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/axial_rear_1118.jpg")))
    assert scene.camera_issue is None


def test_alignment_correction_holds_for_three_frames_and_preserves_leg():
    fsm = TaxiFSM(load_config())
    fsm.order_id = 7
    fsm.state = State.DRIVE_TO_DROPOFF
    fsm.phase = "open"
    fsm.control_ready = fsm.camera_calibrated = True
    for t in (0., .1, .2):
        intent = fsm.camera_guard("rear_axis_left", t)
        assert intent.action is None  # stop before moving the camera
    assert fsm.state == State.CALIBRATE and fsm.order_id == 7
    hud = HUD(.9,.9,Navigation(0,has_route_line=True))
    assert fsm.update(hud, 4, .3, camera_issue="rear_axis_left").action is None
    assert fsm.update(hud, 0, .4, camera_issue="rear_axis_left").action == "camera_axis_left"
    for t in (1., 1.1):
        assert fsm.update(hud, 0, t, camera_issue=None).action is None
        assert fsm.state == State.CALIBRATE
    assert fsm.update(hud, 0, 1.2, camera_issue=None).action is None
    assert fsm.state == State.DRIVE_TO_DROPOFF and fsm.order_id == 7


@pytest.mark.parametrize("flip", [False, True])
def test_steering_toward_real_target_does_not_invert_at_edge_band(flip):
    road = np.zeros((120,200),np.uint8)
    cv2.fillPoly(road, [np.array([(70,119),(145,119),(190,30),(105,30)])],1)
    if flip:
        road = np.ascontiguousarray(road[:,::-1])
    lane = lane_geometry(road, road*0)
    assert lane is not None
    scene = Scene(road,road*0,lane,[],"CPU",0)
    planner = TaxiPlanner(load_config())
    hud = HUD(.9,.9,Navigation(-np.sign(lane.lane_offset)*.9,has_route_line=True))
    motions = [planner.decide(scene,hud,Intent("drive"),10,t) for t in (0.,.1,.2)]
    assert motions[-1].target > 0
    assert motions[-1].steer*lane.lane_offset > 0


def test_route_trace_orders_returning_stroke_after_near_outbound_leg():
    # Same component crosses the near ring twice. The return section to the
    # right is later along the route; averaging both would turn prematurely.
    route = np.zeros((200,200),np.uint8)
    cv2.polylines(route,[np.array([(100,100),(100,70),(120,70),(120,105)])],False,255,3)
    path = trace_route(route,(.5,.5),.5)
    assert path and len(path) > 40
    near = next((x,y) for x,y in path if np.hypot((x-100)/100,(y-100)/100) >= .16)
    assert abs(near[0]-100) <= 2 and near[1] < 100


@pytest.mark.parametrize("leg", ["sender", "recipient"])
def test_route_only_stops_at_observed_destination_without_exit_or_new_order(leg):
    from src.delivery_hud import Destination
    fsm = TaxiFSM(load_config())
    fsm.route_only = True
    fsm.control_ready = fsm.camera_calibrated = True
    fsm.order_id = 4
    fsm.enter(State.DRIVE_TO_PICKUP if leg == "sender" else State.DRIVE_TO_DROPOFF, 0)
    fsm.arrival_armed = True
    hud = HUD(.9,.9,Navigation(0,has_route_line=True), destination=Destination(leg,.5,2))
    for t in (0., .1):
        intent = fsm.update(hud,0,t)
        assert intent.action is None and fsm.state != State.PAUSED
    intent = fsm.update(hud,0,.2)
    assert fsm.state == State.PAUSED and intent.motion == "route_destination_reached"
    assert fsm.paid_orders == 0  # Reaching a route endpoint is not a payment.


def test_route_only_missing_distance_never_counts_as_zero_metres():
    from src.delivery_hud import Destination
    fsm = TaxiFSM(load_config())
    fsm.route_only = True
    fsm.control_ready = fsm.camera_calibrated = True
    fsm.enter(State.DRIVE_TO_DROPOFF, 0)
    fsm.arrival_armed = True
    hud = HUD(.9,.9,Navigation(0,has_route_line=True),destination=Destination("recipient",.5,None))
    for t in (0., .1, .2, .3):
        assert fsm.update(hud,0,t).action is None
        assert fsm.state == State.DRIVE_TO_DROPOFF


def test_long_straight_distance_progress_does_not_need_route_shape_changes():
    from src.watchdog import ProgressWatchdog
    dog = ProgressWatchdog({"no_progress_s":120})
    for i in range(1501):
        t = i*.2
        dog.observe(t,1,1,True,0xffff,metres=2500-4*t)
        assert not dog.tick(t,i,"navigate")
    assert dog.last_progress > 299


def test_distance_noise_and_stationary_readings_do_not_feed_deadman():
    from src.watchdog import ProgressWatchdog
    dog = ProgressWatchdog({"no_progress_s":120})
    for i,metres in enumerate([1000,1000,1000,10,1000,1000,1000]):
        dog.observe(i*.1,1,1,True,1,metres=metres)
    assert dog.last_progress == 0
    for i in range(1,1201):
        dog.observe(i*.1,1,1,False,1,metres=1000-i*.1)
    assert dog.tick(120,1200,"no_confirmed_exit")
