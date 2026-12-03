from dataclasses import replace
from pathlib import Path

import pytest

from src.config import load_config
from src.delivery_hud import Destination
from src.delivery_landmarks import FootView
from src.hud_perception import HUD, Navigation
from src.order_receipt import ChatReceipts
from src.replay_parking import replay
from src.taxi_fsm import OrderEvent, State, TaxiFSM


ROAD = HUD(.8, .6, Navigation(.2, near_checkpoint=True, has_route_line=True))
DVR = Path.home() / "Videos/NVIDIA/Desktop"


def test_personal_chat_scopes_payment_to_new_acceptance_and_pickup():
    from unittest.mock import Mock
    mission = TaxiFSM(load_config())
    reader = ChatReceipts(None)
    reader.hud = Mock(amount=47474)
    def read(messages, t):
        reader.hud.chat.return_value = messages
        return reader.read(None, mission, t)

    read({"paid": 100}, 0)
    mission.enter(State.TAKE_ORDER, .1, "confirm")
    read({"accepted": 102, "paid": 100}, .2)
    read({"accepted": 102, "paid": 100}, .3)
    assert reader.accepted(1, .3)
    mission.order_id = 1
    mission.enter(State.DRIVE_TO_PICKUP, .4)
    read({"picked_up": 103}, .5)
    assert read({"picked_up": 103}, .6).order_id == 1
    mission.enter(State.DRIVE_TO_DROPOFF, .7, "deliver")
    assert read({"paid": 100}, 3) is None
    read({"paid": 108}, 3.1)
    event = read({"paid": 108}, 3.2)
    assert event.amount == 47474
    mission.update(ROAD, 0, 3.2, event=event)
    assert mission.paid_orders == 1
    mission.order_id = 2
    mission.enter(State.DRIVE_TO_DROPOFF, 3.3, "deliver")
    mission.update(ROAD, 0, 3.4, event=read({"paid": 108}, 3.4))
    assert mission.paid_orders == 1 and mission.phase == "deliver"


def test_foot_handoff_requires_landmarks_and_reentry_confirmation():
    mission = TaxiFSM(load_config())
    mission.order_id = 3
    mission.enter(State.DRIVE_TO_DROPOFF, 0, "deliver")
    target = Destination("recipient", .5, 2)
    at_door = replace(ROAD, destination=target, foot=FootView(True, .5, True, False, True, True))
    for t in (1, 1.1, 1.2):
        assert mission.update(replace(at_door, destination=None), 0, t).action is None
    for t in (2, 2.1, 2.2):
        command = mission.update(at_door, 0, t)
    assert command.action == "exit_enter"
    outside = replace(at_door, health=.01, fuel=0, foot=FootView(pedestrian=True))
    for t in (2.3, 2.4):
        mission.update(outside, None, t)
    assert mission.phase == "walk_to_recipient"
    assert mission.update(replace(outside, destination=None), None, 2.8).action is None
    assert mission.update(outside, None, 3).action == "walk_forward"
    mission.update(outside, None, 4, event=OrderEvent(3, "paid", 4, 108, 47474))
    assert mission.phase == "return_to_car" and mission.paid_orders == 1
    assert mission.update(outside, None, 4.1).action is None
    own = replace(outside, foot=FootView(car_x=.5, car_close=True, pedestrian=True))
    mission.update(own, None, 4.2)
    assert mission.update(own, None, 4.3).action == "exit_enter"
    for t in (4.4, 4.5):
        mission.update(at_door, 0, t)
        assert mission.foot_active
    mission.update(at_door, 0, 4.6)
    assert not mission.foot_active and mission.state == State.COMPLETE


def test_manual_delivery_dvr_0450():
    path = DVR / "Desktop 2026.12.03 - 04.50.00.33.mp4"
    if not path.exists():
        pytest.skip("Manual delivery reference unavailable")
    # Include the actual menus: the old sample set skipped them and implicitly
    # depended on blind timed Down/Enter commands against closed game frames.
    times = [0, .1, .2, .7, 1.2, 2, 2.5, 3.2, 3.5, 3.8, 4, 4.2, 10, 10.2, 10.4,
             123, 124.5, 125, 125.6, 125.8, 126, 185, 188, 189.3]
    times.extend(189.8+i*.1 for i in range(57))
    # The manual recording supplies its own camera moves. This regression
    # tests receipts and the delivery stages independently of camera actuation.
    cfg = load_config()
    cfg["camera"]["auto_align"] = False
    rows = list(replay(path, times, config=cfg))
    assert all(r["adapter"] == "dry-run" and not r["applied"] for r in rows)
    assert rows[times.index(123)]["destination"]["metres"] == 37
    assert rows[times.index(125)]["destination"]["metres"] == 3
    assert rows[times.index(126)]["state"] == "DRIVE_TO_DROPOFF"
    commands = [(r["phase"], r["action"]) for r in rows if r["action"] == "exit_enter"]
    assert commands == [("verify_exit", "exit_enter"), ("verify_seated", "exit_enter")]
    assert any(r["receipt"] and r["receipt"]["amount"] == 47474 for r in rows)
    assert any(r["state"] == "COMPLETE" for r in rows)
    assert rows[-1]["paid_orders"] == 1 and all(r["state"] != "PAUSED" for r in rows)


def test_highway_dvr_044108_does_not_authorize_an_exit(monkeypatch):
    path = DVR / "Desktop 2026.12.03 - 04.41.08.32.DVR.mp4"
    if not path.exists():
        pytest.skip("04:40:37 incident DVR unavailable")
    times = [11.8+i*.2 for i in range(44)]
    # The manual recording supplies its own camera moves. This regression
    # tests receipts and the delivery stages independently of camera actuation.
    cfg = load_config()
    cfg["camera"]["auto_align"] = False
    # This clip starts on the road after order-taking. Restore the incident's
    # DRIVE_TO_PICKUP context; do not simulate menu acceptance on road pixels.
    def incident_mission(config):
        mission = TaxiFSM(config)
        mission.order_id = 1
        mission.control_ready = True
        mission.enter(State.DRIVE_TO_PICKUP, times[0], "JOIN_ROAD")
        return mission
    monkeypatch.setattr("src.replay_parking.TaxiFSM", incident_mission)
    rows = list(replay(path, times, config=cfg))
    assert any(r["state"] == "DRIVE_TO_PICKUP" for r in rows)
    assert all(r["state"] != "PICKUP" and r["action"] != "exit_enter"
               and r["paid_orders"] == 0 and not r["applied"] for r in rows)
