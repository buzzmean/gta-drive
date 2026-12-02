from dataclasses import replace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest

from src.ai_perception import Detection, Lane, Scene
from src.config import load_config, pixels
from src.control import Control, Sample, drive_decision
from src.game_input import ActionCancelled, GameActions, open_gamepad
from src.hud_perception import HUD, HUDPerception, MinimapNavigator, Navigation, Pump, central_dialog_visible
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent, State, TaxiFSM


@pytest.fixture
def config():
    return load_config()


IDLE = HUD(.9, .8, Navigation())
ROAD = replace(IDLE, nav=Navigation(.25, .1, has_route_line=True))
ZONE = replace(IDLE, nav=Navigation(0, 0, True, True))


@pytest.mark.parametrize("on_foot", [True, False])
def test_complete_order(config, on_foot):
    f = TaxiFSM(config)
    assert f.update(IDLE, 0, 0).action == "/cmenu"
    assert f.update(IDLE, 0, .39).action is None
    assert f.update(IDLE, 0, .4).action == "select_delivery"
    assert f.update(IDLE, 0, .79).action is None
    assert f.update(IDLE, 0, .8).action == "menu_enter"
    f.update(ROAD, 0, 3)
    assert f.state == State.DRIVE_TO_PICKUP
    assert f.update(ROAD, 40, 4).motion == "join_road"
    assert f.update(ZONE, 12, 5).motion == "stop"
    assert f.state == State.PICKUP
    f.update(ZONE, 0, 6)
    if on_foot:
        assert f.update(ZONE, 0, 10).action == "exit_enter"
        assert f.update(IDLE, None, 12).action == "unlock"
        assert f.update(IDLE, None, 13).action == "exit_enter"
        assert f.update(ROAD, 0, 15).action == "engine"
    f.update(ROAD, 0, 16)
    assert f.state == State.DRIVE_TO_DROPOFF
    assert f.update(ROAD, 20, 17).motion == "drive"
    assert f.update(ZONE, 5, 18).motion == "stop"
    f.update(ZONE, 0, 19)
    f.update(IDLE, 0, 20)
    assert f.state == State.DRIVE_TO_DROPOFF
    f.update(IDLE, 0, 22)
    assert f.state == State.TAKE_ORDER
    assert f.update(IDLE, 0, 23).action == "/cmenu"


@pytest.mark.parametrize("dialog_open", [False, True])
def test_missing_delivery_route_closes_only_visible_menu(config, dialog_open):
    initial = replace(IDLE, dialog_open=dialog_open)
    f = TaxiFSM(config)
    f.update(initial, 0, 0)
    assert f.update(initial, 0, 1).action == "select_delivery"
    assert f.update(initial, 0, 2).action == "menu_enter"
    timeout = 2 + config["timing"]["order_retry"]
    assert f.update(initial, 0, timeout-.01).action is None
    assert f.update(initial, 0, timeout).action == ("close_menu" if dialog_open else None)
    assert f.update(initial, 0, timeout+1.99).action is None
    assert f.update(initial, 0, timeout+2).action == "/cmenu"
    assert f.state == State.TAKE_ORDER


@pytest.mark.parametrize("angle", [0., .25])
def test_same_gps_immediately_confirms_delivery(config, angle):
    hud = replace(ROAD, nav=Navigation(angle, has_route_line=True), dialog_open=True)
    f = TaxiFSM(config)
    f.update(hud, 0, 0)
    f.update(hud, 0, 1)
    assert f.update(hud, 0, 2).action == "menu_enter"
    assert f.update(hud, 0, 2.001).action is None
    assert f.state == State.TAKE_ORDER
    assert f.update(replace(hud, dialog_open=False), 0, 2.01) == Intent("join_road")
    assert f.state == State.DRIVE_TO_PICKUP


@pytest.mark.parametrize("leg", [State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF])
def test_arrival_requires_motion_on_each_leg(config, leg):
    f = TaxiFSM(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    f.update(ROAD, 20, 1)
    f.enter(leg, 2)
    for now, speed, hud in [(2, 0, ZONE), (10, 0, IDLE), (11, 5, ZONE),
                            (12, 5, ZONE), (13, None, ZONE), (20, 4, ZONE),
                            (21.99, 4, ZONE)]:
        assert f.update(hud, speed, now, access_blocked=True).motion == "join_road"
        assert (f.state, f.phase) == (leg, "JOIN_ROAD")
    assert f.update(ZONE, 4, 22).motion == "stop"


def test_pickup_fallback_runs_once_and_times_out(config):
    f = TaxiFSM(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    f.update(ZONE, 10, 1)
    f.update(ZONE, 0, 2)
    actions = [f.update(ZONE, 0, t).action for t in (5, 6.5, 7.5, 9, 10.99)]
    assert actions == ["exit_enter", "unlock", "exit_enter", "engine", None]
    assert f.state == State.PICKUP
    for t in (11, 12, 20, 30):
        assert f.update(ZONE, 0, t).action is None
        assert f.state == State.DRIVE_TO_DROPOFF


def test_pickup_accepts_changed_route_while_marker_still_near(config):
    f = TaxiFSM(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    f.update(ZONE, 10, 1)
    f.update(ZONE, 0, 2)
    changed = replace(ZONE, nav=replace(ZONE.nav, gps_angle=.9))
    assert f.update(changed, 0, 3).action is None
    assert f.state == State.DRIVE_TO_DROPOFF


def test_late_gps_cancels_retry(config):
    f = TaxiFSM(config)
    f.phase_to("confirm", 0)
    timeout = config["timing"]["order_retry"]
    assert f.update(IDLE, 0, timeout).action is None
    assert f.update(ROAD, 0, timeout+.1).action is None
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


def test_repair_priority_resume_and_cooldown(config):
    f = TaxiFSM(config)
    f.enter(State.DRIVE_TO_DROPOFF, 0)
    damaged = replace(ROAD, health=.29, fuel=.06)
    assert f.update(damaged, 30, 2).motion == "stop"
    assert f.state == State.REPAIR
    assert f.update(damaged, 0, 3).action == "/repaircar"
    f.update(damaged, 0, 4)
    assert f.state == State.DRIVE_TO_DROPOFF
    f.update(damaged, 0, 5)
    assert f.state == State.REFUEL


@pytest.mark.parametrize("urgent,by_timeout", [(True, False), (False, True)])
def test_station_queue_fill_and_restore(config, urgent, by_timeout):
    f = TaxiFSM(config)
    if urgent:
        f.enter(State.DRIVE_TO_DROPOFF, 0)
        f.update(replace(ROAD, fuel=.14), 30, 0)
        assert f.state == State.DRIVE_TO_DROPOFF
    low = replace(ROAD, fuel=.07 if urgent else .14)
    assert f.update(low, 0, 1).action == "/gps"
    assert f.state == State.REFUEL
    assert f.update(low, 0, 2).action == "nearest_places"
    assert f.update(low, 0, 2.39).action is None
    assert f.update(low, 0, 2.401).action == "menu_enter"
    assert f.update(low, 0, 3.8).motion == "stop"  # old job GPS still visible
    assert f.update(replace(low, nav=Navigation(-.55)), 0, 4).motion == "drive"
    occupied = replace(ZONE, pumps=tuple(Pump(x,.7,True) for x in (.2,.5,.75)))
    f.update(occupied, 8, 5)
    assert f.update(occupied, 0, 6) == Intent()
    free = replace(occupied, pumps=(*occupied.pumps[:2], Pump(.75,.7,False)))
    assert f.update(free, 0, 7) == Intent("pump", pump_x=.75)
    at_pump = replace(ZONE, fuel=.06, pumps=(Pump(.50,.83,False),))
    assert f.update(at_pump, 3, 8).action is None
    assert f.update(at_pump, 0, 9).action == "engine"
    assert f.update(at_pump, 0, 11).action == "pump_interact"
    assert f.update(at_pump, None, 12).action == "full_tank"
    assert f.update(at_pump, None, 13).action is None
    done = 25 if by_timeout else 14
    assert f.update(replace(at_pump, fuel=None if by_timeout else .95), None, done).action == "engine"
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
    assert hud.nav.gps_angle > 0 and hud.nav.curvature > 0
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
    assert .1 < nav.gps_angle < .6 and nav.curvature > .1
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
    assert line.has_route_line and line.gps_angle > 0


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
    assert step(marker, scene, 0).steer > 0
    motion = step(marker, scene, 1.2)
    assert motion.reason == "join_road" and 0 < motion.target <= 22
    assert step(marker, scene, 1.21).action == "engine"
    assert step(marker, scene, 1.3).reason == "stuck_reverse"
    assert step(ROAD, scene, 4, 8).reason == "join_road"
    captured = replace(scene, lane=Lane((100,60), 0, 0), drivable_area=np.ones_like(road))
    assert step(ROAD, replace(captured, drivable_area=road*0), 5, 8).reason == "join_road_search"
    assert step(ROAD, replace(captured, lane=Lane((170,60), .7, 0)), 6, 8).reason == "join_road"
    assert step(marker, captured, 7, 8).reason == "join_road"
    assert step(ROAD, captured, 8, 8).reason == "join_road"
    assert step(ROAD, captured, 8.1, 8).reason == "join_road"
    assert step(ROAD, captured, 8.2, 8).reason == "navigate"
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


def test_turns_obstacles_lights_and_stuck_recovery(config):
    p = TaxiPlanner(config)
    road = np.ones((100,200),np.uint8)
    scene = Scene(road, np.zeros_like(road), Lane((100,60),0,0), [], "CPU", 1)
    straight = replace(IDLE, nav=Navigation(0))
    def motion(t, speed, hud=straight, red=False):
        return p.decide(scene,hud,Intent("drive"),speed,t,red)
    cruise = motion(1,30,red=True)
    assert cruise.clear_corridor and cruise.target == min(60, config["driving"]["max_speed"])
    assert motion(2,30,ROAD).target == cruise.target
    person = Detection("person",.9,(80,30,30,40),4)
    scene.objects.append(person)
    assert motion(3,10).target == 0
    assert motion(3,10,red=True).reason == "red_light"
    scene.objects[:] = [Detection("car",.9,(90,30,30,40),16)]
    assert motion(4,8).reason == "pass"
    p.d["allow_rule_violations_when_clear"] = False
    scene.lane_lines[:] = 1
    assert motion(4,8).reason == "obstacle"
    scene.objects.clear()
    assert motion(5,20,red=True).reason == "red_light"
    motion(6,0)
    assert motion(7.19,0).reason != "stuck_reverse"
    assert motion(7.21,0).action == "engine"
    recovery = motion(9.2,0)
    assert recovery.reason == "stuck_reverse" and abs(recovery.steer) > .5
    cmd = Sample(9.1,0,9.1,0,recovery.steer,0,recovery.reason,reverse_until=recovery.reverse_until)
    assert "reverse" in drive_decision(cmd,9.11,6)[0]
    assert "reverse" not in drive_decision(replace(cmd,captured=10.4,last_valid=10.4),10.4,6)[0]
    assert motion(10.4,0).reason != "stuck_reverse"


@pytest.mark.parametrize("sign", [-1, 1])
def test_asphalt_priority_and_directional_fork(config, sign):
    p = TaxiPlanner(config)
    road = np.zeros((100, 200), np.uint8)
    road[:, 60:140] = 1
    gps = replace(IDLE, nav=Navigation(-.70*sign))
    scene = Scene(road, np.zeros_like(road), Lane((100,60), .60*sign, -sign), [], "CPU", 1)
    def steer(s):
        return p.decide(s, gps, Intent("drive"), 30, 0).steer
    assert steer(scene)*sign > 0
    straight = replace(scene, lane=Lane((100,60), 0, 0))
    assert abs(steer(straight)) <= .20
    opposite_side = slice(140, 200) if sign > 0 else slice(0, 60)
    road[38:54, opposite_side] = 1
    assert abs(steer(straight)) <= .20
    road[38:54, :] = 1
    assert steer(straight)*sign < -.20


@pytest.mark.parametrize("leg", [State.DRIVE_TO_PICKUP, State.DRIVE_TO_DROPOFF])
def test_lane_lost_without_pavement_reverses_without_throttle(config, leg):
    p = TaxiPlanner(config)
    f = TaxiFSM(config)
    f.enter(leg, 0)
    road = np.zeros((80,120), np.uint8)
    scene = Scene(road, road, None, [], "CPU", 1)
    def step(t):
        intent = f.update(ROAD, 0, t)
        return p.decide(scene, ROAD, intent, 0, t, recovery_enabled=f.on_delivery_leg)
    reverse = step(0)
    assert 1.0 <= reverse.reverse_until <= 1.2
    assert abs(reverse.steer) >= .5 and reverse.action is None
    assert step(.99).reason == "stuck_reverse"
    assert step(reverse.reverse_until).reason == "lane_lost"
    assert step(5).action is None


def test_join_hold_requires_two_seconds_and_consecutive_moving_frames(config):
    f = TaxiFSM(config)
    f.enter(State.DRIVE_TO_PICKUP, 0)
    for now, on_road, speed in [(0, False, 8), (.2, True, 8), (.3, True, 8),
                                (1.9, True, 8), (2., False, 8), (2.1, True, 8),
                                (2.2, True, 8), (2.3, True, 0), (2.4, True, 8), (2.5, True, 8)]:
        assert f.update(ROAD, speed, now, on_road=on_road).motion == "join_road"
    assert f.update(ROAD, 8, 2.6, on_road=True).motion == "drive"


@pytest.mark.parametrize("mode", ["join_road", "drive"])
def test_weak_distant_and_side_pavement(config, mode):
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
    assert 0 < side.target <= 22 and 0 < side.steer < 1


@pytest.mark.parametrize("mode", ["join_road", "drive"])
def test_detected_and_invisible_obstructions(config, mode):
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, Lane((100,60), 0, 0), [], "CPU", 1)
    p = TaxiPlanner(config)
    def step(t, speed):
        return p.decide(scene, ROAD, Intent(mode), speed, t)
    # A slow launch at 2 km/h must still count as stalled.
    assert step(0, 2).target > 7
    assert step(1.19, 2).action is None
    stalled = step(1.21, 2)
    assert stalled.target == 0 and stalled.action == "engine"
    reverse = step(1.3, 2)
    assert reverse.reason == "stuck_reverse" and abs(reverse.steer) >= .5
    assert 1 <= reverse.reverse_until - 1.3 <= 1.2
    retry = step(reverse.reverse_until, 2)
    assert 0 < retry.target <= 22 and retry.steer * reverse.steer < 0
    p.reset()
    scene.objects.append(Detection("car", .9, (95, 40, 65, 40), 3))
    blocked = step(0, 2)
    assert blocked.reason == "stuck_reverse" and blocked.steer < 0 and blocked.target == 0
    scene.objects.clear()
    p.reset()
    step(0, 14)
    assert step(.25, 2).action == "engine"
    assert step(.3, 2).reason == "stuck_reverse"
    p.reset()
    step(0, 14)
    scene.objects.append(Detection("car", .9, (75,40,50,40), 4))
    assert step(.1, 12).target == 0
    scene.objects.clear()
    assert step(.25, 2).action is None


@pytest.mark.parametrize("estimated,limit", [(False, 16), (True, 14)])
def test_yard_target_with_confirmed_or_estimated_speed(config, estimated, limit):
    p = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    def step(speed):
        return p.decide(scene, ROAD, Intent("join_road"), speed, 0, speed_estimated=estimated)
    assert step(6).target == limit
    road[:, :110] = 0
    assert 0 < step(6).target <= 14
    assert step(None).target == 0


def test_soft_forward_exit_holds_direction_despite_gps_jitter(config):
    p = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    def step(t, gps):
        hud = replace(ROAD, nav=replace(ROAD.nav, gps_angle=gps))
        return p.decide(scene, hud, Intent("join_road"), 1, t)
    step(0, .8)
    assert step(1.21, .8).action == "engine"
    reverse = step(1.3, .8)
    start = reverse.reverse_until
    assert step(start-.01, .8).reason == "stuck_reverse"
    for delta, gps in [(0, .8), (.2, -.9), (.7, .1), (1.39, -.8)]:
        t = start+delta
        forward = step(t, gps)
        assert forward.reason == "exit_forward" and forward.steer >= .6 and 0 < forward.target <= 14
        sample = Sample(t, 1, t, forward.target, forward.steer, None, forward.reason)
        for analog in (False, True):
            assert drive_decision(sample, t, t, analog)[0] == {"w", "d"}
            assert drive_decision(sample, t+.14, t, analog)[0] == {"d"}
    assert step(start+1.41, -.8).reason == "join_road"


def test_stuck_reverse_survives_inference_delay_and_one_missing_reading(monkeypatch):
    from threading import Lock
    from src.control import BrakeGuard
    sample = Sample(10.3, 2, 10., 0, -.8, None, "stuck_reverse", reverse_until=11.1)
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
        return p.decide(s, replace(ROAD, nav=Navigation(angle)), Intent("drive"), 40, 0)
    motion = drive(scene, 1)
    assert 45 <= motion.target <= 60
    assert motion.steer == drive(scene, 0).steer
    assert abs(motion.steer) < .08
    assert drive(replace(scene, lane=Lane((160,60), .6, 0)), 1).target < motion.target
    p.d["max_speed"] = 35
    assert drive(scene, 1).target == 35


@pytest.mark.parametrize("leg,sign", [(State.DRIVE_TO_PICKUP, 1), (State.DRIVE_TO_DROPOFF, -1)])
def test_uturn_trigger_alignment_and_cooldown(config, leg, sign):
    f = TaxiFSM(config)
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
    assert step(7, .44*sign).motion == "drive"
    assert f.state == leg and f.phase == "open"
    assert step(8, sign).motion == step(16.99, sign).motion == "drive"
    assert step(17, sign) == turn


@pytest.mark.parametrize("direction", [-1, 1])
def test_three_point_turn_waits_for_traffic_and_reverses_steering(config, direction):
    p = TaxiPlanner(config)
    road = np.ones((100, 200), np.uint8)
    scene = Scene(road, road*0, None, [], "CPU", 1)
    turn = Intent("uturn", turn_direction=direction)
    def step(t, speed):
        return p.decide(scene, ROAD, turn, speed, t)
    assert step(0, 15).target == 0
    scene.objects.append(Detection("car", .9, (75,40,50,40), 4))
    assert step(1, 0).reason == step(4, 0).reason == "uturn_wait"
    scene.objects.clear()
    forward = step(5, 0)
    key = "d" if direction > 0 else "a"
    sample = Sample(5, 0, 5, forward.target, forward.steer, None, forward.reason)
    for analog in (False, True):
        assert drive_decision(sample, 5, 5, analog)[0] == {key, "w"}
        assert drive_decision(sample, 5.14, 5, analog)[0] == {key}
    assert step(6.5, 0).reason == "uturn_forward"
    reverse = step(6.51, 0)
    assert reverse.reverse_until == pytest.approx(7.41)
    cmd = replace(sample, captured=6.51, last_valid=6.51, target=0, steering=reverse.steer,
                  reason=reverse.reason, reverse_until=reverse.reverse_until)
    assert drive_decision(cmd, 6.51, 5)[0] == {"reverse", "a" if direction > 0 else "d"}
    assert step(7.40, 2).reason == "uturn_reverse"
    assert step(reverse.reverse_until, 2) == forward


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
    assert m._key.call_args_list == [call(0x40), *(call(ord(c),unicode=True) for c in "/gps"), call(0x1C)]
    m.toggle_engine()
    m.enter_exit_car()
    assert m._key.call_args_list[-2:] == [call(0x1D),call(0x21)]
    m.click_left = Mock()
    m.execute("full_tank", np.zeros((100,200,3)), (-200,100))
    x,y = config["ui_clicks"]["full_tank"]
    m.click_left.assert_called_with(-200+round(199*x),100+round(99*y))
    with pytest.raises(ActionCancelled):
        GameActions(lambda: False,config).unlock_doors()

def test_default_entry_runs_order_without_real_input(monkeypatch, config):
    from src import main_drive as drive
    from contextlib import nullcontext
    from types import SimpleNamespace
    frame = np.zeros((200,400,3), np.uint8)
    mask = np.ones(frame.shape[:2], np.uint8)
    scene = Scene(mask, mask*0, Lane((200,100),0,0), [], "CPU", 1)
    stream = Mock(region={"left": -100, "top": 40})
    stream.read.side_effect = [frame]*6 + [None]
    monkeypatch.setattr(drive, "LiveScreenCapture", lambda region: nullcontext(stream))
    model = Mock()
    model.analyze.return_value = scene
    monkeypatch.setattr(drive, "Perception", lambda *args: model)
    meter = Mock()
    meter.read.return_value = 0
    monkeypatch.setattr(drive, "Speedometer", lambda *args: meter)
    sensors = Mock()
    sensors.read.side_effect = [IDLE]*3 + [ROAD]*3
    monkeypatch.setattr(drive, "HUDPerception", lambda cfg: sensors)
    driver = SimpleNamespace(active=True, emergency=False, done=Mock(), epoch=0,
                             gamepad=None, submit=Mock(), observe_speed=Mock())
    driver.done.is_set.return_value = False
    monkeypatch.setattr(drive, "Control", lambda *args, **kwargs: nullcontext(driver))
    actions = Mock()
    monkeypatch.setattr(drive, "GameActions", lambda *args: actions)
    clock = iter([1,1,2,2,3,3,4,4.5,5,6])
    monkeypatch.setattr(drive, "monotonic", lambda: next(clock))
    drive.main([])
    assert [c.args[0] for c in actions.execute.call_args_list] == ["/cmenu", "select_delivery", "menu_enter"]
    last = driver.submit.call_args.args[0]
    assert last.taxi_state == "DRIVE_TO_PICKUP" and last.target > 0 and last.backend == "SendInput"
    assert last.reason == "join_road" and last.steering == last.lane == 0 and last.target <= 16


def test_repair_during_station_queue(config):
    f = TaxiFSM(config)
    f.enter(State.REFUEL,0,"queue")
    busy = replace(ZONE, health=.29, pumps=(Pump(.5,.8,True),))
    assert f.update(busy,0,10).action == "/repaircar"
    f.update(busy,0,11)
    assert (f.state,f.phase) == (State.REFUEL,"queue")
    assert f.update(busy,0,12) == Intent()


def test_pad_guard_releases_lt_on_increasing_speed(monkeypatch):
    from threading import Lock
    from src.control import BrakeGuard
    ctl = Control.__new__(Control)
    ctl.lock, ctl.held, ctl.gamepad = Lock(), set(), open_gamepad(Mock())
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
        "fuel_bar_roi": (955,775,35,90), "speed_roi": (910,800,80,120),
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
