"""White vehicle in the 14:46 failed calibration; no real input adapters."""
import json
from pathlib import Path
import cv2
import pytest
from src.ai_perception import Perception
from src.config import load_config
from src.corridor import rear_body_profile
from src.hud_perception import HUD,Navigation
from src.taxi_fsm import State,TaxiFSM

ROOT=Path(__file__).resolve().parents[1]

def ai():
    p=Perception(ROOT/'models',cpu=True)
    p.auto_align=p.require_taillights=True
    p.axial_profile='dark_body'
    return p

def test_entire_white_car_sequence_calibrates_without_rotating_or_pitching():
    perception=ai()
    mission=TaxiFSM(load_config())
    mission.begin_camera_check()
    directory=ROOT/'tests/fixtures/rear_1447'
    rows=json.loads((directory/'index.json').read_text())['frames']
    commands=[]
    for i,row in enumerate(rows):
        frame=cv2.imread(str(directory/row['file']))
        scene=perception.analyze(frame)
        assert scene.camera_issue is None, (i,scene.camera_issue)
        assert scene.rear_lamps_confirmed
        assert abs(scene.camera_axis_error)<=.025
        # Paint omits dark bumper/roof: do not infer pitch from that patch.
        assert scene.camera_body_aspect is None
        intent=mission.update(HUD(.98,.95,Navigation(-.19,has_route_line=True)),0,
                              row['captured_s']-rows[0]['captured_s'],
                              camera_issue=scene.camera_issue,camera_body_aspect=scene.camera_body_aspect)
        if intent.action: commands.append(intent.action)
        if i==2: assert mission.state==State.TAKE_ORDER and mission.control_ready
        assert mission.state!=State.PAUSED
    assert commands==['/cmenu']
    assert mission.camera_attempts==0 and mission.camera_pitch_attempts==0

@pytest.mark.parametrize('gain,bias',[(.75,0),(1.,0),(1.,20),(1.15,20)])
def test_white_body_axis_is_exposure_stable_and_kerb_does_not_drag_it(gain,bias):
    frame=cv2.imread(str(ROOT/'tests/fixtures/rear_1447/13.jpg'))
    offset,bounds=rear_body_profile(cv2.convertScaleAbs(frame,alpha=gain,beta=bias))
    assert offset is not None and abs(offset-.015)<.008
    assert not bounds.complete_silhouette

@pytest.mark.parametrize('name',['front_1256.jpg','camera_side_0555.jpg','camera_side_0538.jpg','ego_side_0732.jpg'])
def test_bright_body_fallback_never_waives_rear_or_side_checks(name):
    frame=cv2.imread(str(ROOT/'tests/fixtures'/name))
    perception=ai()
    # Also test brightened exposure; a pale component alone cannot authorize.
    for gain,bias in ((1.,0),(.8,40),(1.,65)):
        scene=perception.analyze(cv2.convertScaleAbs(frame,alpha=gain,beta=bias))
        assert scene.camera_misaligned


def test_small_axis_excursion_does_not_forget_rear_before_smoke():
    p=ai()
    assert p.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1447/00.jpg'))).camera_issue is None
    p.allow_rear_tracking=True
    excursion=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1506/23.jpg')))
    assert excursion.camera_issue is None
    restored=p.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1506/31.jpg')))
    assert restored.camera_issue is None and restored.rear_orientation_held
