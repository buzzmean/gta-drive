from dataclasses import replace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest

from src.ai_perception import Detection, Lane, Scene
from src.delivery_hud import Destination
from src.config import load_config, pixels
from src.control import Control, Sample, drive_decision
from src.game_input import ActionCancelled, GameActions, open_gamepad
from src.hud_perception import HUD, HUDPerception, MinimapNavigator, Navigation, Pump, central_dialog_visible
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent, OrderEvent, State, TaxiFSM


@pytest.fixture
def config():
    return load_config()


IDLE = HUD(.9, .8, Navigation())
TAXI_MENU = replace(IDLE, dialog_open=True, menu_kind="taxi", personal_work=True)
DELIVERY_MENU = replace(IDLE, dialog_open=True, menu_kind="delivery_start")
ROAD = replace(IDLE, nav=Navigation(.25, .1, has_route_line=True))
ZONE = replace(IDLE, nav=Navigation(0, 0, True, True), destination=Destination("sender", .5, 3))
RECIPIENT = replace(ZONE, destination=Destination("recipient", .5, 2))


def calibrated(config):
    f = TaxiFSM(config)
    for t in (-.2, -.1, 0.):
        assert f.update(IDLE, 0, t).action == ("/cmenu" if t == 0 else None)
    assert f.control_ready and f.state == State.TAKE_ORDER
    return f


def test_complete_order(config):
    f = calibrated(config)
    assert f.phase == "select_delivery"
    assert f.update(IDLE, 0, .39).action is None
    assert f.update(TAXI_MENU, 0, .4).action == "select_delivery"
    assert f.update(IDLE, 0, .79).action is None
    assert f.update(DELIVERY_MENU, 0, .8).action == "menu_enter"
    f.update(ROAD, 0, 3, accepted=True)
    assert f.state == State.DRIVE_TO_PICKUP
    assert f.update(ROAD, 40, 4).motion == "join_road"
    assert f.update(ZONE, 12, 5).motion == "stop"
    assert f.state == State.DRIVE_TO_PICKUP
    f.update(ZONE, 0, 6)
    assert f.state == State.PICKUP
    f.update(ROAD, 0, 16, event=OrderEvent(f.order_id, "picked_up", 16))
    assert f.state == State.DRIVE_TO_DROPOFF
    assert f.update(ROAD, 20, 17).motion == "join_road"
    assert f.update(RECIPIENT, 5, 18).motion == "stop"
    f.update(RECIPIENT, 0, 19)
    f.update(IDLE, 0, 20)
    assert f.state == State.DRIVE_TO_DROPOFF
    f.update(IDLE, 0, 22, event=OrderEvent(f.order_id, "paid", 22))
    assert f.state == State.COMPLETE
    for t in (23, 23.1):
        assert f.update(IDLE, 0, t).action is None
    assert f.update(IDLE, 0, 23.2).action == "/cmenu"


@pytest.mark.parametrize("dialog_open", [False, True])
def test_missing_delivery_route_closes_only_visible_menu(config, dialog_open):
    initial = replace(IDLE, dialog_open=dialog_open)
    f = calibrated(config)
    f.update(initial, 0, 0)
    assert f.update(TAXI_MENU, 0, 1).action == "select_delivery"
    assert f.update(DELIVERY_MENU, 0, 2).action == "menu_enter"
    timeout = 2 + config["timing"]["order_retry"]
    assert f.update(initial, 0, timeout-.01).action is None
    assert f.update(initial, 0, timeout).action == ("close_menu" if dialog_open else None)
    assert f.update(initial, 0, timeout+1.99).action is None
    assert f.update(initial, 0, timeout+2).action == "/cmenu"
    assert f.state == State.TAKE_ORDER


@pytest.mark.parametrize("angle", [0., .25])
def test_same_gps_immediately_confirms_delivery(config, angle):
    hud = replace(ROAD, nav=Navigation(angle, has_route_line=True), dialog_open=True)
    f = calibrated(config)
    f.update(hud, 0, 0)
    f.update(replace(hud, menu_kind="taxi"), 0, 1)
    assert f.update(replace(hud, menu_kind="delivery_start"), 0, 2).action == "menu_enter"
    assert f.update(hud, 0, 2.001).action is None
    assert f.state == State.TAKE_ORDER
    assert f.update(replace(hud, dialog_open=False), 0, 2.01, accepted=True) == Intent("join_road")
    assert f.state == State.DRIVE_TO_PICKUP


@pytest.mark.parametrize("leg", [State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF])
def test_arrival_requires_motion_on_each_leg(config, leg):
    f = calibrated(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    f.update(ROAD, 20, 1)
    f.enter(leg, 2)
    for now, speed, hud in [(2, 0, ZONE), (10, 0, IDLE), (11, 5, ZONE),
                            (12, 5, ZONE), (13, None, ZONE), (20, 4, ZONE),
                            (21.99, 4, ZONE)]:
        assert f.update(hud, speed, now, on_road=False).motion == "join_road"
        assert (f.state, f.phase) == (leg, "JOIN_ROAD")
    assert f.update(ZONE if leg == State.DRIVE_TO_PICKUP else RECIPIENT, 4, 22).motion == "stop"


def test_pickup_fallback_runs_once_and_times_out(config):
    f = calibrated(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    f.update(ZONE, 10, 1)
    f.update(ZONE, 0, 2)
    actions = [f.update(ZONE, 0, t).action for t in (5, 6.5, 7.5, 9, 10.99)]
    assert actions == [None] * 5
    assert f.state == State.PICKUP
    assert f.update(ZONE, 0, 30).motion == "picked_up_unconfirmed"
    assert f.state == State.PAUSED


def test_pickup_waits_for_receipt_with_changed_route_while_marker_still_near(config):
    f = calibrated(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    f.update(ZONE, 10, 1)
    f.update(ZONE, 0, 2)
    changed = replace(ZONE, nav=replace(ZONE.nav, gps_angle=.9))
    assert f.update(changed, 0, 3).action is None
    assert f.state == State.PICKUP


def test_late_gps_cancels_retry(config):
    f = calibrated(config)
    f.phase_to("confirm", 0)
    timeout = config["timing"]["order_retry"]
    assert f.update(IDLE, 0, timeout).action is None
    assert f.update(ROAD, 0, timeout+.1, accepted=True).action is None
    assert f.state == State.DRIVE_TO_PICKUP


def test_dialog_requires_center_panel_and_content(config):
    frame = np.full((300,500,3), 110, np.uint8)
    assert not central_dialog_visible(frame*0)
    cv2.rectangle(frame, (120,85),(380,215),(32,32,32),-1)
    assert not central_dialog_visible(frame)
    cv2.rectangle(frame,(195,170),(305,192),(20,150,20),-1)
    sensors = HUDPerception(config)
    assert sensors.read(frame, (), vehicle_hud=False, find_dialog=True).dialog_open
    frame[:] = 110
    cv2.rectangle(frame,(10,10),(140,90),(32,32,32),-1)
    cv2.rectangle(frame,(35,60),(100,80),(20,150,20),-1)
    assert not central_dialog_visible(frame)


def test_real_taxi_phone_menu_is_detected_and_camera_is_not_restarted(config):
    from pathlib import Path
    frame = cv2.imread(str(Path(__file__).parent / "fixtures/taxi_menu_0625.jpg"))
    assert central_dialog_visible(frame)
    assert not central_dialog_visible(frame*0)
    menu = TAXI_MENU
    f = calibrated(config)
    f.enter(State.TAKE_ORDER, 0)
    first = f.update(IDLE, 0, 1)
    assert first.action == "/cmenu"
    assert f.order_menu_active
    step = config["timing"]["menu_step_delay"]
    assert f.update(menu, 0, 1+step+.01, camera_issue="rear_lights_unconfirmed").action == "select_delivery"
    assert f.update(DELIVERY_MENU, 0, 1+2*step+.02, camera_issue="rear_lights_unconfirmed").action == "menu_enter"
    assert f.state == State.TAKE_ORDER and f.camera_attempts == 0
    # A closed menu exposes the real scene: a bad camera still vetoes movement.
    out = f.update(ROAD, 0, 2.5, camera_issue="oblique_ego_view", accepted=True)
    assert out.motion == "camera_align" and out.action is None
    # Already calibrated: stop for lost orientation, never orbit behind a menu.
    assert f.camera_attempts == 0


def test_calibration_closes_visible_menu_before_camera_search(config):
    f = TaxiFSM(config)
    f.resume_stage = State.TAKE_ORDER, "start_delivery"
    menu = replace(IDLE, dialog_open=True)
    out = f.update(menu, 0, 0, camera_issue="rear_lights_unconfirmed")
    assert out.action == "close_menu" and f.camera_attempts == 0
    assert f.resume_stage == (State.TAKE_ORDER, "open")
    assert f.update(menu, 0, .1, camera_issue="rear_lights_unconfirmed").action is None
    assert not f.control_ready and "dialog_open" in f.calibrate_blockers


def test_repair_priority_resume_and_cooldown(config):
    f = calibrated(config)
    f.enter(State.DRIVE_TO_DROPOFF, 0)
    damaged = replace(ROAD, health=.29, fuel=.06)
    for t in (1.6, 1.7, 1.8, 1.9):
        f.update(damaged, 30, t)
        assert f.state != State.PAUSED
    assert f.update(damaged, 30, 2).motion == "low_hp"
    assert f.state == State.PAUSED and not f.control_ready
    assert f.update(ROAD, 0, 3).action is None



@pytest.mark.parametrize("urgent,by_timeout", [(True, False), (False, True)])
def test_station_queue_fill_and_restore(config, urgent, by_timeout):
    config["refuel"]["enabled"] = True
    f = calibrated(config)
    f.enter(State.TAKE_ORDER, 0)
    if urgent:
        f.enter(State.DRIVE_TO_DROPOFF, 0)
        f.update(replace(ROAD, fuel=.11), 30, 0)
        assert f.state == State.DRIVE_TO_DROPOFF
        # Exercise restoration of an existing refuelling mission.
        f.job = f.state
        f.enter(State.REFUEL, .5)
    low = replace(ROAD, fuel=.11)
    assert f.update(low, 0, 1).action == "/gps"
    assert f.state == State.REFUEL
    assert f.update(low, 0, 2).action == "nearest_places"
    assert f.update(low, 0, 2.39).action is None
    assert f.update(low, 0, 2.401).action == "menu_enter"
    assert f.update(low, 0, 3.8).motion == "drive"  # a line after station selection confirms navigation
    assert f.update(replace(low, nav=Navigation(-.55)), 0, 4).motion == "drive"
    occupied = replace(ZONE, pumps=tuple(Pump(x,.7,True) for x in (.2,.5,.75)))
    f.update(occupied, 8, 5)
    assert f.update(occupied, 0, 6) == Intent()
    free = replace(occupied, pumps=(*occupied.pumps[:2], Pump(.75,.7,False)))
    assert f.update(free, 0, 7) == Intent("pump", pump_x=.75)
    at_pump = replace(ZONE, fuel=.12, pumps=(Pump(.50,.83,False),))
    assert f.update(at_pump, 3, 8).action is None
    assert f.update(at_pump, 0, 9).action == "engine"
    assert f.update(at_pump, 0, 11).action == "pump_interact"
    assert f.update(at_pump, None, 12).action == "full_tank"
    assert f.update(at_pump, None, 13).action is None
    done = 25 if by_timeout else 14
    if by_timeout:
        assert f.update(replace(at_pump, fuel=None), None, done).motion == "fuel_low_after_order"
        assert f.state == State.PAUSED
        return
    assert f.update(replace(at_pump, fuel=.95), None, done).action == "engine"
    result = f.update(IDLE, 0, done+2)
    if urgent:
        assert result.action == "/cmenu"
        assert f.update(IDLE, 0, done+3).action == "restore_job"
        f.update(ROAD, 0, done+4)
    assert f.state == (State.DRIVE_TO_DROPOFF if urgent else State.TAKE_ORDER)


def test_hud_and_minimap_pixels(config):
    cfg = config.copy()
    cfg.update(minimap_roi=[0,0,.5,1], health_bar_roi=[.5,.1,.1,.2], fuel_bar_roi=[.5,.35,.1,.2])
    image = np.zeros((200,400,3), np.uint8)
    for y in range(40,60):
        x = 225 - (y-45)**2 // 15
        image[y,x:x+2] = 255
    for y in range(100,110):
        x = 225 - (y-103)**2 // 5
        image[y,x:x+2] = (0,120,255)
    image[20:40,205] = (0,120,255)  # wrong color in HP ROI
    image[70:100,205] = 255          # wrong color in fuel ROI
    cv2.line(image,(100,100),(100,74),(255,255,255),4)
    cv2.line(image,(100,74),(165,74),(255,255,255),4)
    cv2.circle(image,(113,100),4,(0,255,255),-1)
    hud = HUDPerception(cfg).read(image, [], vehicle_hud=True)
    assert hud.health == .5 and hud.fuel == .25
    without_speed = HUDPerception(cfg).read(image, [], vehicle_hud=False)
    assert (without_speed.health, without_speed.fuel) == (None, None)
    assert abs(hud.nav.gps_angle) < .03 and hud.nav.curvature > 0
    assert hud.nav.near_checkpoint and not hud.nav.arrived_at_checkpoint
    blank = HUDPerception(cfg).read(image*0, [], vehicle_hud=False)
    assert blank.health is blank.fuel is blank.nav.gps_angle is None


@pytest.mark.parametrize("endpoint,expected", [((100, 25), 0), ((175, 100), 1),
                                              ((25, 100), -1), ((100, 175), None)])
def test_white_route_bearing_overrides_checkpoint(config, endpoint, expected):
    radar = MinimapNavigator(config["hud"])
    frame = np.zeros((200, 200, 3), np.uint8)
    cv2.circle(frame, (8, 100), 4, (0, 0, 255), -1)
    cv2.line(frame, (100, 100), endpoint, (225, 225, 225), 3)
    nav = radar.analyze(frame)
    if expected is None:  # Either steering sign is valid for a route directly behind.
        assert abs(nav.gps_angle) == 1
    else:
        assert nav.gps_angle == pytest.approx(expected, abs=.03)
    assert not nav.arrived_at_checkpoint


def test_white_route_starts_beyond_arrow_and_ignores_radar_icons(config):
    radar = MinimapNavigator(config["hud"])
    frame = np.zeros((200, 200, 3), np.uint8)
    cv2.circle(frame, (100, 100), 4, (255, 255, 255), -1)
    cv2.putText(frame, "WC", (6, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
    cv2.circle(frame, (65, 100), 5, (255, 255, 255), -1)
    assert radar.analyze(frame).gps_angle is None
    cv2.line(frame, (100, 84), (100, 60), (255,255,255), 3)
    cv2.line(frame, (100, 60), (145, 60), (255,255,255), 3)
    nav = radar.analyze(frame)
    assert abs(nav.gps_angle) < .03 and nav.curvature > .1
    frame[:40] = 0
    assert radar.analyze(frame) == nav


def test_detached_route_crossing_ring_is_distinct_from_icons_and_marker(config):
    radar = MinimapNavigator(config["hud"])
    frame = np.zeros((200, 200, 3), np.uint8)
    cv2.putText(frame, "P", (120, 98), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
    cv2.circle(frame, (100, 100), 4, (255,255,255), -1)
    assert not radar.analyze(frame).has_route_line
    cv2.circle(frame, (40, 100), 6, (0,0,255), -1)
    marker = radar.analyze(frame)
    assert marker.gps_angle < 0 and not marker.has_route_line
    cv2.line(frame, (130, 100), (160, 70), (255,255,255), 2)
    line = radar.analyze(frame)
    assert line.has_route_line and line.gps_angle is None


@pytest.mark.parametrize("leg", [State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF])
def test_join_road_from_courtyard_then_follow_line(config, leg):
    f, p = TaxiFSM(config), TaxiPlanner(config)
    f.enter(leg, 0)
    road = np.zeros((100, 200), np.uint8)
    road[35:75, 135:195] = 1
    scene = Scene(road, road*0, None, [], "CPU", 1)
    marker = replace(IDLE, nav=Navigation(-1))
    def step(hud, view, t, speed=0):
        intent = f.update(hud, speed, t, on_road=p.on_road(view))
        return p.decide(view, hud, intent, speed, t, recovery_enabled=f.on_delivery_leg)
    assert step(marker, scene, 0).target == 0  # isolated patch across the verge
    assert step(marker, scene, 1.3).reverse_until == 0
    road[:, 15:185] = 1
    captured = replace(scene, lane=Lane((100,60), 0, 0))
    assert step(ROAD, captured, 4, 8).target > 0
    step(ROAD, captured, 4.1, 8)
    motion = step(ROAD, captured, 4.2, 8)
    assert motion.reason == "navigate" and motion.target > 0
    assert f.state == leg and f.phase == "open"


@pytest.mark.parametrize("color", [(0, 255, 0), (0, 0, 255)])
def test_checkpoint_fallback_and_arrival_with_white_route(config, color):
    radar = MinimapNavigator(config["hud"])
    frame = np.zeros((200, 200, 3), np.uint8)
    cv2.circle(frame, (100, 100), 7, color, -1)
    cv2.line(frame, (113, 100), (160, 100), (255,255,255), 3)
    readings = [radar.analyze(frame) for _ in range(3)]
    assert all(nav.gps_angle == pytest.approx(1, abs=.02) for nav in readings)
    assert [nav.arrived_at_checkpoint for nav in readings] == [False, False, True]
    frame[:] = 0
    frame[98:102, :3] = color
    nav = radar.analyze(frame)
    assert nav.gps_angle == pytest.approx(-1, abs=.02) and not nav.arrived_at_checkpoint


def test_minimap_requires_three_consecutive_solid_central_markers(config):
    radar = MinimapNavigator(config["hud"])
    def frame(x=100, radius=6, thickness=-1):
        img = np.zeros((200,200,3), np.uint8)
        cv2.circle(img, (x,100), radius, (0,255,255), thickness)
        return img
    for invalid in (frame(radius=2), frame(radius=9, thickness=1), frame(x=112)):
        for _ in range(3):
            assert not radar.analyze(invalid).arrived_at_checkpoint
    ok = frame()
    empty = ok*0
    assert [radar.analyze(img).arrived_at_checkpoint for img in
            (ok, ok, empty, ok, ok, ok, empty)] == [False, False, False, False, False, True, False]


def test_radar_border_and_small_peripheral_icons_do_not_steer(config):
    radar = MinimapNavigator(config["hud"])
    img = np.zeros((200,200,3), np.uint8)
    img[:, :4] = (255,0,255)
    img[-4:] = (0,255,255)
    assert radar.analyze(img).route_bits == 0
    cv2.circle(img, (12,100), 4, (0,255,255), -1)
    for _ in range(3):
        nav = radar.analyze(img)
        assert nav.gps_angle is None and not nav.arrived_at_checkpoint


@pytest.mark.parametrize("hue,x,bearing", [(0, 0, -1), (10, 0, -1),
                                           (170, 197, 1), (179, 197, 1)])
def test_red_delivery_marker_at_radar_edge(config, hue, x, bearing):
    radar = MinimapNavigator(config["hud"])
    hsv = np.zeros((200, 200, 3), np.uint8)
    hsv[98:102, x:x+3] = (hue, 220, 210)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    for _ in range(4):
        nav = radar.analyze(frame)
        assert nav.gps_angle == pytest.approx(bearing, abs=.01)
        assert not nav.near_checkpoint and not nav.arrived_at_checkpoint


def test_red_delivery_marker_arrival_still_requires_size_and_three_frames(config):
    radar = MinimapNavigator(config["hud"])
    frame = np.zeros((200, 200, 3), np.uint8)
    frame[99:102, 98:102] = (0, 0, 255)
    for _ in range(3):
        assert not radar.analyze(frame).arrived_at_checkpoint
    cv2.circle(frame, (100, 100), 7, (0, 0, 255), -1)
    assert [radar.analyze(frame).arrived_at_checkpoint for _ in range(3)] == [False, False, True]


def test_pumps_and_order_rows(config):
    hud = HUDPerception(config)
    frame = np.zeros((400,600,3), np.uint8)
    for x in (100,300,500):
        cv2.ellipse(frame,(x,300),(26,14),0,0,360,(0,255,255),3)
    car = Detection("car", .9, (75,245,50,55), 8)
    pumps = sorted(hud.pumps(frame,[car]), key=lambda p:p.x)
    assert len(pumps) == 3 and [p.occupied for p in pumps] == [True,False,False]
    x,y = config["ui_clicks"]["order_row_2"]
    cv2.putText(frame,"420",(int(x*600)-20,int(y*400)+4),0,.45,(255,255,255),1)
    assert hud.available_order(frame) == "order_row_2"


def test_stop_precedes_navigation_for_all_intents(config):
    road = np.ones((100,200), np.uint8)
    road[:, :15] = road[:, -15:] = 0
    scene = Scene(road, road*0, Lane((100,60),0,0), [], "CPU", 1)
    for intent in (Intent("drive"), Intent("pump", pump_x=.5), Intent("uturn", turn_direction=1)):
        p = TaxiPlanner(config)
        assert p.decide(scene, ROAD, intent, 0, 1, red=True).reason == "red_light"
        assert p.decide(scene, ROAD, Intent("stop"), 0, 2, red=True).reason == "mission_stop"


@pytest.mark.parametrize("sign", [-1, 1])
def test_asphalt_priority_and_directional_fork(config, sign):
    p = TaxiPlanner(config)
    road = np.zeros((100, 200), np.uint8)
    road[:, 60:140] = 1
    gps = replace(IDLE, nav=Navigation(-.70*sign, has_route_line=True))
    scene = Scene(road, np.zeros_like(road), Lane((100,60), .60*sign, -sign), [], "CPU", 1)
    def steer(s):
        return p.decide(s, gps, Intent("drive"), 30, 0).steer
    steer(scene)
    steer(scene)
    # Offset is direction TO the target, not displacement of the vehicle.
    assert steer(scene)*sign > 0
    straight = replace(scene, lane=Lane((100,60), 0, 0))
    assert abs(steer(straight)) <= .20
    opposite_side = slice(140, 200) if sign > 0 else slice(0, 60)
    road[38:54, opposite_side] = 1
    assert abs(steer(straight)) <= .20
    road[38:54, :] = 0
    road[38:54, 6:194] = 1
    steer(straight)
    steer(straight)
    assert steer(straight)*sign < -.20


@pytest.mark.parametrize("leg", [State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF])
def test_lane_lost_without_pavement_holds_without_reverse(config, leg):
    p = TaxiPlanner(config)
    f = calibrated(config)
    f.enter(leg, 0)
    road = np.zeros((80,120), np.uint8)
    scene = Scene(road, road, None, [], "CPU", 1)
    def step(t):
        intent = f.update(ROAD, 0, t)
        return p.decide(scene, ROAD, intent, 0, t, recovery_enabled=f.on_delivery_leg)
    for t in (0, 1, 3, 5):
        m = step(t)
        assert m.target == m.reverse_until == 0 and m.reason == "no_confirmed_exit"


def test_join_hold_requires_two_seconds_and_consecutive_moving_frames(config):
    f = calibrated(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    for now, on_road, speed in [(0, False, 8), (.2, True, 8), (.3, True, 8),
                                (1.9, True, 8), (2., False, 8), (2.1, True, 8),
                                (2.2, True, 8), (2.3, True, 0), (2.4, True, 8), (2.5, True, 8)]:
        assert f.update(ROAD, speed, now, on_road=on_road).motion == "join_road"
    assert f.update(ROAD, 8, 2.6, on_road=True).motion == "drive"


@pytest.mark.parametrize("mode", ["join_road", "drive"])
def test_weak_distant_and_side_pavement(config, mode):
    config["camera"]["strict_corridor"] = True
    p = TaxiPlanner(config)
    road = np.zeros((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    intent = Intent(mode)
    road[33:48] = 1  # Large but separated from the near approach by grass.
    road[60:64, 98:102] = 1
    assert p.decide(scene, ROAD, intent, 4, 0).target == 0
    road[48:75, 120:175] = 1
    road[33:48] = 0
    side = p.decide(scene, ROAD, intent, 4, 1)
    assert side.target == 0  # isolated side patch does not reach the car


@pytest.mark.parametrize("mode", ["join_road", "drive"])
def test_detected_and_invisible_obstructions(config, mode):
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, Lane((100,60), 0, 0), [], "CPU", 1)
    p = TaxiPlanner(config)
    def step(t, speed):
        return p.decide(scene, ROAD, Intent(mode), speed, t)
    road[:, :15] = road[:, -15:] = 0
    for t in (0, .1, .2):
        m = step(t, 2)
    assert m.target > 7
    # One low reading without observed throttle is not a failed maneuver.
    assert step(1.5, 2).target > 0
    scene.objects.append(Detection("car", .9, (95, 40, 65, 40), 3))
    assert step(1.6, 2).reason == "close_obstacle"
    scene.objects.clear()
    scene.visual_motion = 0.
    for i in range(25):
        m = p.decide(scene, ROAD, Intent(mode), 2, 2+i/10, throttle_applied=True)
        assert m.action is None
    assert p.reverse_attempts == 1


@pytest.mark.parametrize("estimated,limit", [(False, 16), (True, 14)])
def test_yard_target_with_confirmed_or_estimated_speed(config, estimated, limit):
    p = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    def step(speed):
        return p.decide(scene, ROAD, Intent("join_road"), speed, 0, speed_estimated=estimated)
    road[:, :15] = road[:, -15:] = 0
    step(6)
    step(6)
    assert step(6).target == limit
    road[:, :110] = 0
    assert 0 < step(6).target <= limit
    assert step(None).target == 0


def test_failed_exit_stays_excluded_and_retry_is_bounded(config):
    p = TaxiPlanner(config)
    road = np.zeros((100, 200), np.uint8)
    road[:, 10:190] = 1
    scene = Scene(road, road*0, None, [], "CPU", 0, visual_motion=0.)
    for i in range(150):
        m = p.decide(scene, ROAD, Intent("join_road"), 1, i/10, throttle_applied=True)
        if m.reverse_until:
            assert m.reason == "stuck_reverse"
    assert p.reverse_attempts == config["driving"]["max_reverse_attempts"]
    assert m.target == 0 and m.reason == "stuck_unrecoverable"


def test_stuck_reverse_survives_inference_delay_and_one_missing_reading(monkeypatch):
    from threading import Lock
    from src.control import BrakeGuard
    sample = Sample(10.3, 2, 10., 0, -.8, None, "stuck_reverse", reverse_until=11.1, rear_confirmed=True)
    ctl = Control.__new__(Control)
    ctl.sample, ctl.lock, ctl.held = sample, Lock(), set()
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), None
    ctl.device = Mock()
    clock = [10.]
    monkeypatch.setattr("src.control.monotonic", lambda: clock[0])
    ctl.observe_speed(2, 10.)
    clock[0] = 10.4
    ctl.observe_speed(None, 10.3)
    keys, _ = drive_decision(sample, clock[0], 9.)
    assert keys == {"reverse", "a"} and ctl.reverse_allowed(sample, clock[0])
    ctl.apply(keys)
    clock[0] = 10.5
    ctl.observe_speed(5, 10.5)
    assert not ctl.held and not ctl.reverse_allowed(sample, clock[0])
    assert "reverse" not in drive_decision(sample, 10.81, 9.)[0]
    fresh = replace(sample, captured=11., last_valid=11.)
    assert "reverse" not in drive_decision(fresh, 11.1, 9.)[0]


def test_straight_cruise_with_target_behind(config):
    p = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, Lane((105,60), .05, 0), [], "CPU", 1)
    def drive(s, angle):
        return p.decide(s, replace(ROAD, nav=Navigation(angle, has_route_line=True)), Intent("drive"), 40, 0)
    road[:, :15] = road[:, -15:] = 0
    drive(scene, 1)
    drive(scene, 1)
    motion = drive(scene, 1)
    assert 16 <= motion.target <= 22
    assert motion.steer == drive(scene, 0).steer
    assert abs(motion.steer) < .08
    assert drive(replace(scene, lane=Lane((160,60), .6, 0)), 1).target < motion.target
    p.d["max_speed"] = 35
    assert drive(scene, 1).target == 20


@pytest.mark.parametrize("leg,sign", [(State.DRIVE_TO_PICKUP, 1), (State.DRIVE_TO_DROPOFF, -1)])
def test_uturn_trigger_alignment_and_cooldown(config, leg, sign):
    f = calibrated(config)
    f.enter(leg, 0)
    def step(t, angle):
        return f.update(replace(ROAD, nav=Navigation(angle, has_route_line=angle is not None)), 25, t)
    assert step(0, sign).motion == "drive"
    assert step(2, None).motion == "join_road"
    assert step(2.5, sign).motion == step(3, sign).motion == "join_road"
    assert step(4, .85*sign).motion == step(6.5, sign).motion == "drive"
    turn = step(6.51, sign)
    assert f.phase == "UTURN" and turn.turn_direction == sign
    assert step(6.6, -.45*sign) == turn
    assert step(7, .44*sign).motion == "camera_align"
    assert step(7.1, .44*sign).motion == "camera_align"
    assert step(7.2, .44*sign).motion == "drive"
    assert f.state == leg and f.phase == "open"
    assert step(8, sign).motion == step(16.99, sign).motion == "drive"
    assert step(17, sign) == turn


@pytest.mark.parametrize("direction", [-1, 1])
def test_turn_waits_for_traffic_and_requires_visible_path(config, direction):
    p = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    turn = Intent("uturn", turn_direction=direction)
    def step(t, speed):
        return p.decide(scene, ROAD, turn, speed, t)
    assert step(0, 15).target == 0
    scene.objects.append(Detection("car", .9, (75,40,50,40), 4))
    assert step(1, 0).reason == step(4, 0).reason == "close_obstacle"
    scene.objects.clear()
    road[:, :10] = road[:, -10:] = 0
    step(4.5, 0)
    step(4.6, 0)
    forward = step(5, 0)
    key = "d" if direction > 0 else "a"
    sample = Sample(5, 0, 5, forward.target, forward.steer, None, forward.reason)
    for analog in (False, True):
        assert drive_decision(sample, 5, 5, analog)[0] == {key, "w"}
        assert drive_decision(sample, 5.14, 5, analog)[0] == ({key, "w"} if analog else {key})
    assert step(6.5, 0).reason == "uturn_forward"
    scene.drivable_area[:] = 0
    for t in (6.51, 7.4, 9.):
        motion = step(t, 0)
        assert motion.target == motion.reverse_until == 0


def test_gamepad_and_missing_driver(config):
    fake = Mock()
    pad = open_gamepad(lambda: fake)
    pad.write(.32,0,-.7)
    fake.right_trigger_float.assert_called_with(value_float=.32)
    fake.left_trigger_float.assert_called_with(value_float=0.)
    fake.left_joystick_float.assert_called_with(x_value_float=-.7,y_value_float=0.)
    assert open_gamepad(Mock(side_effect=RuntimeError("no bus"))) is None
    sample = Sample(1,30,1,80,.3,.3,"navigate",taxi_state="DRIVE_TO_PICKUP")
    assert drive_decision(sample,1.14,1,analog=True)[0] == {"w","d"}
    assert drive_decision(sample,1.14,1)[0] == set()


def test_macro_scan_codes_coordinate_origin_and_cancellation(config):
    m = GameActions(lambda: True, config)
    m._key = Mock()
    m.send_chat_command("/gps")
    assert m._key.call_args_list == [call(0x40, on_down=m.chat_open.set), *(call(ord(c),unicode=True) for c in "/gps"), call(0x1C, on_down=m.chat_open.clear)]
    m.send_chat_command = Mock()
    m.toggle_engine()
    m.send_chat_command.assert_called_once_with("/en")
    m.enter_exit_car()
    assert m._key.call_args_list[-1:] == [call(0x21)]
    m.click_left = Mock()
    m.execute("full_tank", np.zeros((100,200,3)), (-200,100))
    x,y = config["ui_clicks"]["full_tank"]
    m.click_left.assert_called_with(-200+round(199*x),100+round(99*y))
    with pytest.raises(ActionCancelled):
        GameActions(lambda: False,config).unlock_doors()

@pytest.mark.parametrize("search_exhausted", [False, True])
def test_default_entry_runs_order_without_real_input(monkeypatch, config, tmp_path, search_exhausted):
    from src import main_drive as drive
    monkeypatch.setattr(drive, "vehicle_hud_visible", lambda frame: True)
    from contextlib import nullcontext
    from types import SimpleNamespace
    frame = np.zeros((200,400,3), np.uint8)
    mask = np.ones(frame.shape[:2], np.uint8)
    scene = Scene(mask, mask*0, Lane((200,100),0,0), [], "CPU", 1, ego_box=(146, 88, 258, 166))
    stream = Mock(region={"left": -100, "top": 40})
    mask[:, :20] = mask[:, -20:] = 0
    from time import monotonic, sleep
    from src.control import drive_decision
    import json
    from src import game_input
    issued = []
    samples = []
    turns = []
    started = monotonic()

    def capture_frame():
        if samples and samples[-1].target > 0:
            return None
        assert monotonic()-started < 8, issued
        sleep(.025)
        return frame + len(samples) % 255

    stream.read.side_effect = capture_frame
    monkeypatch.setattr(drive, "LiveScreenCapture", lambda region: nullcontext(stream))
    model = Mock()
    model.analyze.side_effect = lambda _: replace(scene, ego_box=None, camera_mode="third_person",
        camera_issue=("rear_lights_unconfirmed" if "/cmenu" in issued and "menu_enter" not in issued
                      else None if turns else "oblique_ego_view"))
    monkeypatch.setattr(drive, "Perception", lambda *args, **kwargs: model)
    meter = Mock()
    meter.read.return_value = 0
    meter.ocr.side_effect = lambda *a, **kw: ([["Заказ №123 принят", .99]], 0) if "menu_enter" in issued else ([], 0)
    monkeypatch.setattr(drive, "Speedometer", lambda *args: meter)
    sensors = Mock()
    sensors.read.side_effect = lambda *a, **kw: (ROAD if "menu_enter" in issued else
        DELIVERY_MENU if "select_delivery" in issued else TAXI_MENU if "/cmenu" in issued else IDLE)
    monkeypatch.setattr(drive, "HUDPerception", lambda cfg: sensors)
    driver = SimpleNamespace(active=True, emergency=False, done=Mock(), epoch=0,
                             gamepad=None, submit=Mock(side_effect=samples.append), observe_speed=Mock(),
                             pause_reason=None, observe_progress=Mock(), input_allowed=lambda epoch: True, throttle_released=lambda: True, consume_throttle=lambda: False)
    driver.done.is_set.return_value = False
    driver.pause = Mock(side_effect=lambda *a: setattr(driver.done.is_set, "return_value", True))
    monkeypatch.setattr(drive, "Control", lambda *args, **kwargs: nullcontext(driver))
    from src import manual_input
    driver.window = SimpleNamespace(focused=lambda: True)
    # This entry-point regression must never install live Windows hooks.
    audit = Mock()
    audit.snapshot.return_value = {"keys": [], "recent": False}
    monkeypatch.setattr(manual_input, "ManualInputMonitor", lambda *args: nullcontext(audit))
    def execute(action, frame, origin):
        issued.append(action)
        if action == "/cmenu":
            sleep(.8)  # longer than the independent input watchdog's lease
        if action in ("camera_fine", "camera_coarse"):
            sleep(.75)
            turns.append(True)
            actions.search_exhausted = search_exhausted
    actions = Mock()
    actions.execute.side_effect = execute
    monkeypatch.setattr(game_input, "GameActions", lambda *args: actions)
    log = tmp_path / "ticks.jsonl"
    drive.main(["--tick-log", str(log)])
    if search_exhausted:
        assert issued == ["camera_coarse"]
        driver.pause.assert_called_once_with("camera_misaligned", 0)
        assert all(sample.target == 0 for sample in samples)
        return
    assert issued == ["camera_coarse", "/cmenu", "select_delivery", "menu_enter"]
    assert sum(sample.reason == "input_pending" for sample in samples) >= 5
    for previous, current in zip(samples, samples[1:]):
        assert drive_decision(previous, current.captured, 0)[1] != "frame_timeout"
    assert all(json.loads(row).get("reason") != "frame_timeout" for row in log.read_text().splitlines())
    desired = [json.loads(row) for row in log.read_text().splitlines() if json.loads(row).get("event") == "desired"]
    assert desired and all(row["raw_speed"] == 0 and row["vehicle_hud_visible"] for row in desired)
    last = driver.submit.call_args.args[0]
    assert last.taxi_state == "DRIVE_TO_PICKUP" and last.target > 0 and last.backend == "SendInput"
    assert last.reason == "join_road" and last.steering == last.lane == 0 and last.target <= 16


def test_repair_during_station_queue(config):
    f = calibrated(config)
    f.enter(State.REFUEL,0,"queue")
    busy = replace(ZONE, health=.29, pumps=(Pump(.5,.8,True),))
    for t in (9.6, 9.7, 9.8, 9.9):
        f.update(busy, 0, t)
    assert f.update(busy,0,10).motion == "low_hp"
    assert f.update(IDLE,0,11).action is None and f.state == State.PAUSED



def test_pad_guard_releases_lt_on_increasing_speed(monkeypatch):
    from threading import Lock
    from src.control import BrakeGuard
    ctl = Control.__new__(Control)
    ctl.lock, ctl.held, ctl.gamepad = Lock(), set(), open_gamepad(Mock())
    from threading import Event
    ctl.active, ctl.emergency, ctl.done = True, False, Event()
    ctl.sample = Sample(10.,30,10.,0,.2,.2,"obstacle")
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), 30
    now = [10.]
    monkeypatch.setattr("src.control.monotonic", lambda: now[0])
    ctl.apply({"s","d"})
    assert ctl.gamepad.pad.left_trigger_float.call_args.kwargs["value_float"] > 0
    now[0] += .05
    ctl.observe_speed(35,now[0])
    assert ctl.held == {"d"} and not ctl.brake_allowed(now[0])
    ctl.gamepad.pad.left_trigger_float.assert_called_with(value_float=0.)

def test_profile_hud_corners(config):
    for key, expected in {
        "minimap_roi": (5,700,140,250), "health_bar_roi": (955,875,35,85),
        "fuel_bar_roi": (955,775,35,90), "speed_roi": (880,824,100,83),
    }.items():
        assert pixels(config[key], (1000,1000,3)) == expected


def test_scroll_and_menu_scan_packets(config, monkeypatch):
    import ctypes
    from pynput._util import win32
    from src import game_input
    clock = [0.]
    events = []
    def receive(count, pointer, size):
        packet = ctypes.cast(pointer, ctypes.POINTER(win32.INPUT)).contents.value.ki
        events.append((packet.wScan, packet.dwFlags, clock[0]))
        return 1
    monkeypatch.setattr(win32, "SendInput", receive)
    monkeypatch.setattr(game_input, "sleep", lambda duration: clock.__setitem__(0, clock[0]+duration))
    macros = GameActions(lambda: True, config)
    macros.execute("nearest_places", None, None)
    macros.execute("close_menu", None, None)
    assert [(k, flag) for k, flag, _ in events] == (
        [(0x50, 0x09), (0x50, 0x0B)] * 17 +
        [(0x1C, 0x08), (0x1C, 0x0A), (0x01, 0x08), (0x01, 0x0A)])
    assert [t for k, flag, t in events if k == 0x50 and flag == 9] == pytest.approx([.03*i for i in range(17)])

@pytest.mark.parametrize("name,bgr", [("health", (145,145,145)), ("fuel", (100,145,130))])
@pytest.mark.parametrize("active_height", [0, 3, 15, 30, 60])
def test_translucent_bottom_up_arc_with_margins(config, name, bgr, active_height):
    from src.hud_perception import arc_fraction
    image = np.full((100, 40, 3), 85, np.uint8)
    for y in range(80-active_height, 80):
        x = 26 - ((y-50)**2)//70
        image[y,x:x+2] = bgr
    assert arc_fraction(image, config["hud"][name+"_hsv"]) == pytest.approx(active_height/60)


def test_asymmetric_arc_and_distractors(config):
    from src.hud_perception import arc_fraction
    image = np.full((100, 40, 3), 139, np.uint8)
    image[2:10] = 220
    image[55:70, 20] = 140
    assert arc_fraction(image, config["hud"]["health_hsv"], [.1,.7]) == .25


def test_preview_panel_preserves_background_and_white_text():
    from src.ai_perception import overlay
    frame = np.full((200,650,3),200,np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    scene = Scene(mask, mask, None, [], "DirectML", 8)
    result = overlay(frame, scene, "speed 60 km/h   hp 50%   fuel 80%   gps +0.20")
    assert 0 < result[1,1,0] < 100 and 0 < result[59,1,0] < 100
    assert (result[8:30].min(axis=2) == 255).any()
    assert (result[34:58].min(axis=2) == 255).any()
    np.testing.assert_array_equal(result[70:], frame[70:])

def test_delivery_selects_second_item_without_click(config):
    macros = GameActions(lambda: True, config)
    macros.tap_menu = Mock()
    macros.execute("select_delivery", None, None)
    assert macros.tap_menu.call_args_list == [call("down"), call("enter")]


def test_personal_work_selects_fifth_item_and_is_cancellable(config):
    macros = GameActions(lambda: True, config)
    macros.tap_menu, macros._hold = Mock(), Mock()
    macros.execute("select_personal_work", None, None)
    assert macros.tap_menu.call_args_list == [call("down")]*4 + [call("enter")]
    macros.tap_menu.reset_mock()
    macros._hold.side_effect = ActionCancelled()
    with pytest.raises(ActionCancelled):
        macros.execute("select_personal_work", None, None)
    assert macros.tap_menu.call_args_list == [call("down")]


@pytest.mark.parametrize("fixture,kind,working", [
    ("taxi_menu_0625.jpg", "taxi", False),
    ("taxi_personal_active_0450.jpg", "taxi", True),
    ("delivery_start_0450.jpg", "delivery_start", None),
    ("camera_rear_parking_0609.jpg", None, None),
])
def test_actual_personal_vehicle_menu_states(fixture, kind, working):
    from pathlib import Path
    from src.hud_perception import taxi_menu_observation
    image = cv2.imread(str(Path(__file__).parent / "fixtures" / fixture))
    for frame in (image, cv2.resize(image, (1280, 720))):
        assert taxi_menu_observation(frame) == (kind, working)


def test_personal_work_is_enabled_once_and_visually_confirmed(config):
    f = calibrated(config)
    off = replace(TAXI_MENU, personal_work=False)
    assert f.update(off, 0, .5).action == "select_personal_work"
    assert f.order_id == 0 and f.order_menu_active
    assert f.update(IDLE, 0, 1).action == "/cmenu"
    assert f.update(TAXI_MENU, 0, 1.5).action == "select_delivery"
    assert f.update(IDLE, 0, 2).action is None  # absence is not a Start button
    assert f.update(DELIVERY_MENU, 0, 2.1).action == "menu_enter"
    assert f.update(ROAD, 0, 2.2, accepted=True).motion == "join_road"
    assert f.order_id == 1 and f.state == State.DRIVE_TO_PICKUP


def test_personal_work_does_not_repeat_when_activation_failed(config):
    f = calibrated(config)
    off = replace(TAXI_MENU, personal_work=False)
    assert f.update(off, 0, .5).action == "select_personal_work"
    assert f.update(off, 0, 1).action == "close_menu"
    assert f.update(IDLE, 0, 1.5).action == "/cmenu"
    result = f.update(off, 0, 2)
    assert result.motion == "personal_work_unconfirmed" and result.action is None
    assert f.state == State.PAUSED


def test_delivery_refusal_never_sends_enter_to_closed_game(config):
    f = calibrated(config)
    assert f.update(TAXI_MENU, 0, .5).action == "select_delivery"
    for t in (.9, 1., 2., 4.):
        assert f.update(IDLE, 0, t).action is None
    result = f.update(IDLE, 0, .5+config["timing"]["order_retry"])
    assert result.motion == "delivery_start_unconfirmed" and result.action is None
    assert f.order_id == 0 and f.state == State.PAUSED


def test_chat_wire_packets_ignore_layout(config, monkeypatch):
    chat = GameActions(lambda: True, config)
    packets = []
    def capture(event):
        key = event.value.ki
        packets.append((key.wVk, key.wScan, key.dwFlags))
    monkeypatch.setattr(chat, "_send", capture)
    monkeypatch.setattr(chat, "_hold", lambda duration: None)
    chat.send_chat_command("/cmenu")
    assert packets[:2] == [(0, 0x40, 8), (0, 0x40, 10)]
    assert packets[2:-2] == [(0, ord(ch), flag) for ch in "/cmenu" for flag in (4, 6)]
    assert packets[-2:] == [(0, 0x1C, 8), (0, 0x1C, 10)]
    assert not chat.chat_open.is_set()


@pytest.mark.parametrize("focused", [True, False])
def test_interrupted_chat_esc_cleanup(config, monkeypatch, focused):
    chat = GameActions(lambda: True, config)
    chat.chat_visible = lambda: True
    monkeypatch.setattr(chat, "_send", lambda event: None)
    cleanup = Mock()
    monkeypatch.setattr(chat.menu_keyboard, "send", cleanup)
    def cancel(duration):
        raise ActionCancelled()
    monkeypatch.setattr(chat, "_hold", cancel)
    chat.cleanup_allowed = lambda: focused
    with pytest.raises(ActionCancelled):
        chat.send_chat_command("/cmenu")
    if not focused:
        cleanup.assert_not_called()
        assert chat.chat_open.is_set()
        chat.cleanup_allowed = lambda: True
        chat.close_owned_chat()
    assert cleanup.call_args_list == [call("esc", True), call("esc", False)]
    assert not chat.chat_open.is_set()


def test_stale_chat_ownership_cannot_open_pause_menu(config, monkeypatch):
    chat = GameActions(lambda: True, config)
    chat.chat_open.set()
    send = Mock()
    monkeypatch.setattr(chat.menu_keyboard, "send", send)
    chat.close_owned_chat()
    send.assert_not_called()
    chat.chat_visible = lambda: True
    chat.cleanup_allowed = lambda: False
    chat.close_owned_chat()
    send.assert_not_called()


def test_visible_chat_lease_expires_before_cleanup(monkeypatch, config):
    from src.game_input import InputWorker
    worker = InputWorker(Mock(), config)
    try:
        worker.chat_open.set()
        worker.observe_chat(False, 10.)
        assert not worker.chat_open.is_set()
        worker.observe_chat(True, 11.)
        assert worker.chat_visible_until == 11.25
        worker.observe_chat(False, 11.1)
        assert worker.chat_visible_until == 0
    finally:
        worker.close()


def test_game_ui_chat_and_speedometer_anchors():
    from src.hud_perception import chat_input_visible, vehicle_hud_visible, hud_template
    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert not chat_input_visible(frame) and not vehicle_hud_visible(frame)
    template = hud_template("chat_controls.png")
    frame[256:299, 880:923] = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
    assert chat_input_visible(frame)
    assert not vehicle_hud_visible(frame)


def test_visible_engine_off_hud_reads_zero_and_vitals():
    from pathlib import Path
    from src.config import load_config, pixels
    from src.hud_perception import HUDPerception, vehicle_hud_visible, VitalFilter
    from src.speedometer import Speedometer
    frame = cv2.imread(str(Path(__file__).parent / "fixtures/hud_engine_off_0648.png"))
    cfg = load_config()
    assert vehicle_hud_visible(frame)
    assert Speedometer(pixels(cfg["speed_roi"], frame.shape)).read(frame) == 0
    raw = HUDPerception(cfg).read(frame, [], vehicle_hud=False)
    filtered = VitalFilter().update(raw, 0.)
    assert .65 < filtered.health < .75 and .65 < filtered.fuel < .80


def test_full_delivery_using_minimap_without_receipts(config):
    f = TaxiFSM(config)
    for i, expected in enumerate([None, None, "/cmenu"]):
        assert f.update(IDLE, 0, i*.1).action == expected
    assert f.update(TAXI_MENU, 0, .7).action == "select_delivery"
    assert f.update(DELIVERY_MENU, 0, 1.2).action == "menu_enter"
    assert f.update(ROAD, 0, 1.3).motion == "join_road"
    f.update(ZONE, 12, 2.)
    assert f.state == State.DRIVE_TO_PICKUP
    f.update(ZONE, 0, 2.1)
    f.update(IDLE, 0, 2.2)
    f.update(ROAD, 0, 2.3)
    assert f.state == State.PICKUP
    f.enter(State.DRIVE_TO_DROPOFF, 3., "deliver")
    for t in (3.1, 3.2, 3.3):
        f.update(IDLE, 0, t)
    assert f.phase == "deliver" and f.paid_orders == 0


def test_route_only_exit_and_obstacle_override(config):
    road = np.zeros((100, 200), np.uint8)
    scene = Scene(road, road, None, [], "CPU", 1)
    planner = TaxiPlanner(config)
    assert planner.decide(scene, IDLE, Intent("join_road"), 0, 0).target == 0
    clear = planner.decide(scene, ROAD, Intent("join_road"), 0, .1)
    assert clear.target == clear.steer == 0
    road[:, 50:150] = 1
    assert planner.decide(scene, ROAD, Intent("join_road"), 0, .15).target > 0
    scene.objects.append(Detection("car", .9, (75, 38, 40, 32), 3))
    blocked = planner.decide(scene, ROAD, Intent("join_road"), 0, .2)
    assert blocked.target == 0 and blocked.reason == "close_obstacle"

@pytest.mark.parametrize("fuel", [.16, .19])
def test_disabled_refuel_takes_delivery_at_normal_reserve(config, fuel):
    assert config["refuel"]["enabled"] is False
    f = TaxiFSM(config)
    idle, route = replace(IDLE, fuel=fuel), replace(ROAD, fuel=fuel)
    actions = [f.update(idle, 0, t).action for t in (0., .1, .2)]
    actions += [f.update(replace(TAXI_MENU, fuel=fuel), 0, .7).action,
                f.update(replace(DELIVERY_MENU, fuel=fuel), 0, 1.2).action]
    assert actions == [None, None, "/cmenu", "select_delivery", "menu_enter"]
    assert f.state == State.TAKE_ORDER
    intent = f.update(route, 0, 1.3)
    assert f.state == State.DRIVE_TO_PICKUP
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    assert TaxiPlanner(config).decide(scene, route, intent, 0, 1.3).target > 0


def test_enabled_refuel_follows_unchanged_gps_line(config):
    config["refuel"]["enabled"] = True
    f, planner = TaxiFSM(config), TaxiPlanner(config)
    hud = replace(ROAD, fuel=.11, nav=Navigation(-.21, has_route_line=True))
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, Lane((100, 44), 0, 0), [], "CPU", 1)
    actions = [f.update(hud, 0, t).action for t in (0., .1, .2, .3, 1.4, 1.9)]
    assert actions == [None, None, None, "/gps", "nearest_places", "menu_enter"]
    for t, on_road in [(2., False), (2.1, True), (11., True), (20., True)]:
        intent = f.update(hud, 0, t, on_road=on_road)
        assert f.state == State.REFUEL and f.phase == "navigate" and intent.action is None
        assert planner.decide(scene, hud, intent, 0, t).target > 0


def test_disabled_refuel_critical_start_pauses_without_menu(config):
    f = TaxiFSM(config)
    for i in range(5):
        intent = f.update(replace(IDLE, fuel=.04), 0, i*.1)
        assert intent.action is None
    assert f.state == State.PAUSED and f.pause_reason == "fuel_critical"

@pytest.mark.parametrize("mode", ["drive", "join_road"])
@pytest.mark.parametrize("offset,gps", [(-.28, .90), (.08, .35)])
def test_asphalt_sets_direction_on_straight(config, mode, offset, gps):
    road = np.zeros((100, 200), np.uint8)
    road[:, 35:165] = 1
    scene = Scene(road, road*0, Lane((100, 42), offset, 0), [], "CPU", 1)
    hud = replace(ROAD, nav=Navigation(gps, has_route_line=True))
    motion = TaxiPlanner(config).decide(scene, hud, Intent(mode), 10, 0)
    assert motion.target > 0
    assert motion.steer == pytest.approx(config["driving"]["offset_weight"]*offset)
    if offset < 0:
        assert motion.steer < 0
    else:
        assert abs(motion.steer) < .08


def test_navigation_retained_at_edge_with_valid_lane(config):
    mission = calibrated(config)
    mission.enter(State.DRIVE_TO_PICKUP, 0, "JOIN_ROAD")
    for t in (1., 1.5, 2.):
        mission.update(ROAD, 12, t, on_road=True, lane_offset=.05)
    assert mission.phase == "open"
    assert mission.update(IDLE, 12, 2.1, on_road=False, lane_offset=.41).motion == "drive"
    assert mission.phase == "open"


def test_stall_reverses_towards_asphalt_and_cancels_on_rear_obstacle(config):
    planner = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, Lane((72, 42), -.28, 0), [], "CPU", 1, visual_motion=0.)
    hud = replace(ROAD, nav=Navigation(.9, has_route_line=True))
    def tick(t):
        return planner.decide(scene, hud, Intent("join_road"), 0, t, throttle_applied=True)
    for t in (0., .1, .2):
        tick(t)
    tick(1.2)
    reverse = tick(1.8)
    assert reverse.reason == "stuck_reverse" and reverse.steer < 0 and reverse.rear_confirmed
    sample = Sample(1.8, 0, 1.8, 0, reverse.steer, -.28, reverse.reason,
                    reverse_until=reverse.reverse_until, rear_confirmed=reverse.rear_confirmed)
    assert drive_decision(sample, 1.8, 0)[0] == {"a", "reverse"}
    scene.objects.append(Detection("car", .9, (65, 85, 10, 10), 8))
    assert tick(1.9).reason == "recovery_stop"


@pytest.mark.parametrize("far_right", [75, 90])
@pytest.mark.parametrize("mode", ["drive", "join_road"])
def test_curve_returns_inside_paved_edge(config, far_right, mode):
    from src.ai_perception import lane_geometry
    mask = np.zeros((120, 200), np.uint8)
    cv2.fillPoly(mask, [np.array([(40,119),(145,119),(far_right,30),(0,30)])], 1)
    # Compute from actual asphalt; the former fixture assigned a right-hand
    # target to a left-hand mask, encoding the inverse-sign bug in the test.
    scene = Scene(mask, mask*0, lane_geometry(mask, mask*0), [], "CPU", 1)
    assert scene.lane.lane_offset < -.35
    hud = replace(ROAD, nav=Navigation(.60, has_route_line=True))
    planner = TaxiPlanner(config)
    for t in (0., .1, .2):
        motion = planner.decide(scene, hud, Intent(mode), 15, t)
    assert motion.steer < 0 and 0 < motion.target <= config["driving"]["yard_speed"]
    mask[:] = 0
    assert TaxiPlanner(config).decide(scene, hud, Intent(mode), 15, .1).target == 0


def test_recovery_holds_through_forward_mask_loss_and_limits_attempts(config):
    mask = np.ones((100, 200), np.uint8)
    scene = Scene(mask, mask*0, Lane((150, 42), .65, .5), [], "CPU", 1, visual_motion=3.)
    planner = TaxiPlanner(config)
    def tick(t, gas=False):
        return planner.decide(scene, ROAD, Intent("join_road"), 1, t, throttle_applied=gas)
    tick(0, True)
    tick(.8, True)
    mask[:60] = 0  # Forward view lost after the last launch pulse.
    assert tick(1.3).target == 0
    for start in [1.7, 4.7, 7.7]:
        reverse = tick(start)
        assert reverse.reason == "stuck_reverse" and reverse.steer > 0
        assert reverse.reverse_until == pytest.approx(start+1.2)
        assert tick(start+1.1).reason == "stuck_reverse"
        assert tick(start+1.3).reason == "recovery_stop"
    assert tick(10.7).reason == "stuck_unrecoverable"


def test_clean_straight_with_distant_car_and_alternating_route(config):
    from src.hud_perception import MinimapNavigator
    planner, radar = TaxiPlanner(config), MinimapNavigator(config["hud"])
    road = np.zeros((100, 200), np.uint8)
    road[:, 73:128] = 1
    car = Detection("car", .9, (87, 30, 5, 4), 78)
    scene = Scene(road, road*0, Lane((97, 40), -.03, .4), [car], "CPU", 1)
    for i, raw in enumerate([-.19, 1., -.19, -1., -.19, 1.]):
        angle = radar.route_bearing(raw, True)
        if i:
            assert angle == 1.
        hud = replace(ROAD, nav=Navigation(angle, has_route_line=True))
        intent = Intent("uturn", turn_direction=1) if i >= 3 else Intent("drive")
        m = planner.decide(scene, hud, intent, 12, i*.1)
        assert m.target > 0 and abs(m.steer) < .08
        if i:
            assert m.target <= 20
    for _ in range(3):
        angle = radar.route_bearing(-.19, True)
    assert angle == -.19


def test_constant_speed_demand_triggers_reverse_without_pwm_feedback(config):
    mask = np.ones((100, 200), np.uint8)
    scene = Scene(mask, mask*0, Lane((100, 45), 0, 0), [], "CPU", 1)
    planner = TaxiPlanner(config)
    for i in range(19):
        motion = planner.decide(scene, ROAD, Intent("drive"), 0, i/10,
                                throttle_applied=i % 2 == 0)
        if i < 16:
            assert motion.target == 60
        else:
            assert motion.reason == "stuck_reverse" and motion.reverse_until == pytest.approx(2.8)
            assert motion.steer != 0


def test_post_calibration_single_low_health_cannot_request_repair(config):
    mission = calibrated(config)
    for i, hp in enumerate([.07, .89, .89, .89, .89]):
        intent = mission.update(replace(IDLE, health=hp), 0, (i+1)*.1)
        assert intent.action != "/repaircar" and mission.state != State.REPAIR

    # A configured non-critical service threshold still authorizes a real repair.
    config["driving"]["repair_threshold"] = .50
    mission = calibrated(config)
    for i in range(5):
        intent = mission.update(replace(IDLE, health=.45), 0, (i+1)*.1)
        assert (intent.action == "/repaircar") == (i == 4)

@pytest.mark.parametrize("leg", [State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF])
def test_highway_run_044037_ticks_147_149(config, leg):
    f = calibrated(config)
    f.enter(leg, 0)
    near = replace(ROAD, nav=Navigation(-.1758317, .10723, True, False, has_route_line=True))
    for tick, lane in enumerate((-.13646, None, -.15417), 147):
        intent = f.update(near, 10, tick / 10, lane_offset=lane, on_road=lane is not None)
        assert f.state == leg and f.on_delivery_leg
        assert intent.action is None
    f.update(IDLE, 0, 15)
    assert f.on_delivery_leg
