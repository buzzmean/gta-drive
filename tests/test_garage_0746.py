"""07:46 incident: visible garage access, rear camera, existing loaded order."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import pytest

from src.ai_perception import Detection, Perception
from src.config import load_config
from src.corridor import appearance_supported_pavement
from src.delivery_hud import DeliveryHUD
from src.hud_perception import HUD, Navigation
from src.order_receipt import ChatReceipts
from src.planner import TaxiPlanner
from src.speedometer import Speedometer
from src.taxi_fsm import Intent, State, TaxiFSM

ROOT = Path(__file__).resolve().parents[1]
HUD_ROAD = HUD(.9, .8, Navigation(0., has_route_line=True), engine_running=True)


@pytest.fixture(scope="module")
def perception():
    ai = Perception(ROOT / "models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    return ai


def frame(name="garage_rear_0746"):
    return cv2.imread(str(ROOT / "tests/fixtures" / (name+".jpg")))


@pytest.mark.parametrize("gps", [0., 1., -.9])
def test_real_garage_access_requires_three_frames_and_only_slow_straight(perception, gps):
    scene = perception.analyze(frame())
    assert scene.camera_issue is None and scene.lane is None
    planner = TaxiPlanner(load_config())
    planner.choice = 0  # A previous choice must not bypass fresh evidence.
    hud = replace(HUD_ROAD, nav=Navigation(gps, has_route_line=True))
    for t in (0., .1):
        assert planner.decide(scene, hud, Intent("join_road"), 0, t).target == 0
    motion = planner.decide(scene, hud, Intent("join_road"), 0, .2)
    assert motion.reason == "appearance_supported_access"
    assert 0 < motion.target <= 10 and motion.steer == 0
    # Auxiliary appearance evidence cannot supersede a person in the passage.
    person = Detection("person", .9, (900, 320, 100, 150), 5)
    assert planner.decide(replace(scene, objects=[person]), HUD_ROAD,
                          Intent("join_road"), 0, .3).target == 0
    # Missing semantic seeds must never be treated as permission to drive.
    assert appearance_supported_pavement(frame(), scene.drivable_area*0) is None
    # A long capture gap invalidates the consecutive-frame confirmation.
    assert planner.decide(scene, hud, Intent("join_road"), 0, 2.).target == 0


@pytest.mark.parametrize("colour", [(35, 115, 35), (220, 220, 220), (20, 20, 20)])
def test_surface_extension_does_not_cross_grass_wall_or_dark_gap(perception, colour):
    image = frame()
    image[320:410, 500:1300] = colour
    scene = perception.analyze(frame())
    support = appearance_supported_pavement(image, scene.drivable_area)
    if support is not None:
        assert not support[350:380, 850:1050].any()
    scene = replace(scene, access_road=support)
    planner = TaxiPlanner(load_config())
    for t in (0., .1, .2):
        motion = planner.decide(scene, HUD_ROAD, Intent("join_road"), 0, t)
    assert motion.target == 0


def test_rear_view_during_turn_does_not_trigger_camera_search(perception):
    scene = perception.analyze(frame("garage_moving_0746"))
    assert scene.camera_issue is None
    fsm = TaxiFSM(load_config())
    fsm.control_ready = fsm.camera_calibrated = True
    fsm.order_id = 1
    fsm.enter(State.DRIVE_TO_DROPOFF, 0, "JOIN_ROAD")
    for t in (0., .1, .2, .3):
        intent = fsm.update(HUD_ROAD, 0, t, camera_issue=scene.camera_issue)
        assert intent.action is None and intent.motion != "camera_align"
        assert fsm.state == State.DRIVE_TO_DROPOFF


def test_real_chat_identifies_loaded_order_not_new_pickup():
    reader = DeliveryHUD(Speedometer().ocr)
    messages = reader.chat(frame())
    assert messages["resumed_recipient"] == 7*3600+46*60+26
    assert messages["picked_up"] == 7*3600+46*60+4
    assert "accepted" not in messages and "paid" not in messages


@pytest.mark.parametrize("already_driving", [False, True])
def test_fresh_menu_response_restores_recipient_without_counting_payment(already_driving):
    mission = TaxiFSM(load_config())
    mission.control_ready = True
    receipts = ChatReceipts(None)
    receipts.hud = Mock(amount=None)
    receipts.hud.chat.return_value = {"picked_up": 27964}
    receipts.read(None, mission, 0)
    mission.enter(State.TAKE_ORDER, .1, "confirm")
    if already_driving:
        mission.order_id = 1
        mission.enter(State.DRIVE_TO_PICKUP, .15, "JOIN_ROAD")
    receipts.hud.chat.return_value = {"picked_up": 27964, "resumed_recipient": 27986}
    assert receipts.read(None, mission, .2) is None
    event = receipts.read(None, mission, .3)
    mission.update(HUD_ROAD, 0, .3, event=event)
    assert mission.state == State.DRIVE_TO_DROPOFF and mission.order_id == 1
    assert mission.paid_orders == 0 and not mission.foot_active
    # Repeated old response must not restore a later local order.
    mission.order_id = 2
    mission.enter(State.DRIVE_TO_PICKUP, .4, "JOIN_ROAD")
    mission.update(HUD_ROAD, 0, .5, event=receipts.read(None, mission, .5))
    assert mission.state == State.DRIVE_TO_PICKUP


def test_historical_recipient_message_cannot_restore_an_order():
    mission = TaxiFSM(load_config())
    reader = ChatReceipts(None)
    reader.hud = Mock(amount=None)
    reader.hud.chat.return_value = {"resumed_recipient": 27986}
    reader.read(None, mission, 0)
    mission.enter(State.TAKE_ORDER, .1, "confirm")
    assert reader.read(None, mission, .2) is None
    assert reader.read(None, mission, .3) is None
