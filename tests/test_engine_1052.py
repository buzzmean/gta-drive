from pathlib import Path
import cv2
import numpy as np
import pytest
from dataclasses import replace
from src.hud_perception import engine_running,HUD,Navigation
from src.taxi_fsm import TaxiFSM,State
from src.config import load_config

@pytest.mark.parametrize("t",[0,5,20])
def test_grey_icon_recognized_over_white_lane_marking(t):
    f=cv2.imread(str(Path(__file__).parent/f"fixtures/engine_1052_{t}.jpg"))
    assert engine_running(f) is False
    # Featureless road/bright overlay is not an engine icon.
    for colour in (100,180,255):
        flat=f.copy()
        flat[1000:1042,1690:1748]=colour
        assert engine_running(flat) is None


def test_stopped_engine_sends_one_start_and_waits_for_confirmation():
    fsm=TaxiFSM(load_config())
    fsm.state=State.DRIVE_TO_PICKUP
    fsm.order_id=1
    hud=HUD(.9,.9,Navigation(0.,has_route_line=True),engine_running=False)
    actions=[]
    for i in range(10):
        result=fsm.engine_guard(hud,0,i*.1,True)
        if result and result.action:actions.append(result.action)
        assert result is not None and result.motion=="engine_check"
    assert actions==["engine"]
    for i in range(3):
        result=fsm.engine_guard(replace(hud,engine_running=True),0,1+i*.1,True)
    assert result is None
