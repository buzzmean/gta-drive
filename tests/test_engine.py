from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.game_input import GameActions
from src.hud_perception import HUD, Navigation, engine_running
from src.taxi_fsm import TaxiFSM, State


def test_engine_command_uses_unicode_and_submits_chat():
    actions = GameActions(lambda: True, load_config())
    sent = []
    actions._send = lambda event: sent.append((event.value.ki.wScan, event.value.ki.dwFlags))
    actions._hold = Mock()
    actions.toggle_engine()
    assert [code for code, flags in sent if flags == 4] == list(map(ord, "/en"))
    assert (0x1C, 8) in sent and (0x1C, 10) in sent
    assert not actions.chat_open.is_set()
    assert not any(code == 0x1D and flags == 8 for code, flags in sent)


@pytest.mark.parametrize("fixture,state", [("hud_engine_off_0648.png", False), ("hud_engine_running_0450.png", True)])
def test_real_engine_indicator(fixture, state):
    frame = cv2.imread(str(Path(__file__).parent / "fixtures" / fixture))
    assert engine_running(frame) is state
    frame[1000:1042, 1690:1748] = 100
    assert engine_running(frame) is None
    assert engine_running(np.zeros_like(frame)) is None


def mission_and_hud():
    mission = TaxiFSM(load_config())
    mission.control_ready = True
    mission.order_id = 1
    mission.enter(State.DRIVE_TO_PICKUP, 0, "JOIN_ROAD")
    return mission, HUD(.9, .8, Navigation(0., has_route_line=True), engine_running=False)


def test_start_once_then_require_fresh_green_frames():
    mission, hud = mission_and_hud()
    for t in (0., .1):
        intent = mission.update(hud, 0, t)
        assert intent.motion == "engine_check" and intent.action is None
    assert mission.update(hud, 0, .2).action == "engine"
    for t in (.3, .4, .5):
        assert mission.update(hud, 0, t).action is None
    for t in (.6, .7):
        assert mission.update(replace(hud, engine_running=True), 0, t).motion == "engine_check"
    assert mission.update(replace(hud, engine_running=True), 0, .8).motion == "join_road"
    assert mission.engine_wait is None
    for t in (.9, 1., 1.1):
        assert mission.update(hud, 0, t).action is None
    assert mission.state != State.PAUSED
    for i in range(12, 31):
        assert mission.update(hud, 0, i*.1).action is None
    assert mission.pause_reason == "engine_state_uncertain"


def test_no_start_when_running_and_pause_when_start_not_confirmed():
    mission, hud = mission_and_hud()
    for i in range(5):
        assert mission.update(replace(hud, engine_running=True), 0, i*.1).action is None
    for t in (.5, .6, .7):
        assert mission.update(hud, 0, t).action is None
    assert mission.state != State.PAUSED
    mission, hud = mission_and_hud()
    for t in (.5, .6):
        mission.update(hud, 0, t)
    assert mission.update(hud, 0, .7).action == "engine"
    for i in range(8, 61):
        assert mission.update(replace(hud, engine_running=None), 0, i*.1).action is None
    assert mission.state == State.PAUSED and mission.pause_reason == "engine_start_unconfirmed"


def test_stopped_recipient_does_not_restart_before_exit():
    from src.delivery_hud import Destination
    mission, hud = mission_and_hud()
    hud = replace(hud, destination=Destination("recipient", .5, 2))
    mission.state = State.DRIVE_TO_DROPOFF
    for t in (0., .1, .2):
        assert mission.engine_guard(hud, 0, t, True) is None
