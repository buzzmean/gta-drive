from pathlib import Path

import cv2
import numpy as np
import pytest

from src.ai_perception import Perception
from src.config import load_config
from src.corridor import rear_body_profile
from src.hud_perception import HUD,Navigation,vehicle_hud_visible
from src.speedometer import Speedometer
from src.taxi_fsm import State,TaxiFSM

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_1402_frames_pass_preflight_without_any_camera_command():
    ai = Perception(ROOT/"models",cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    fsm = TaxiFSM(load_config())
    fsm.begin_camera_check()
    meter = Speedometer()
    for i,now in enumerate((0.,.453,1.016)):
        frame = cv2.imread(str(ROOT/f"tests/fixtures/rear_1402/{i}.jpg"))
        assert vehicle_hud_visible(frame)
        speed = meter.read(frame)
        assert speed == 0
        scene = ai.analyze(frame)
        assert scene.camera_issue is None and scene.rear_lamps_confirmed
        assert abs(scene.camera_axis_error) <= .025
        intent = fsm.update(HUD(.97,1.,Navigation(0,has_route_line=True)),speed,now,
                            camera_issue=scene.camera_issue,camera_body_aspect=scene.camera_body_aspect)
        assert intent.action == ("/cmenu" if i == 2 else None)
    assert fsm.state == State.TAKE_ORDER and fsm.control_ready
    assert fsm.camera_attempts == 0


@pytest.mark.parametrize("gain,bias",[(.75,0),(1.,20),(1.2,35)])
def test_local_body_shape_is_stable_across_exposure_changes(gain,bias):
    frame = cv2.imread(str(ROOT/"tests/fixtures/rear_1402/0.jpg"))
    original,box = rear_body_profile(frame)
    changed = cv2.convertScaleAbs(frame,alpha=gain,beta=bias)
    offset,other = rear_body_profile(changed)
    assert offset is not None and abs(offset-original) < .01
    assert max(abs(a-b) for a,b in zip(box,other)) < 30


def test_uniform_background_has_no_stable_bounded_body():
    for value in (0,50,100,200):
        assert rear_body_profile(np.full((1080,1920,3),value,np.uint8)) == (None,None)


@pytest.mark.parametrize("name",["front_1256.jpg","camera_side_0555.jpg"])
def test_adaptive_exposure_never_waives_rear_orientation(name):
    ai = Perception(ROOT/"models",cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    frame = cv2.imread(str(ROOT/"tests/fixtures"/name))
    for bias in (0,30):
        assert ai.analyze(cv2.convertScaleAbs(frame,alpha=1.,beta=bias)).camera_misaligned
