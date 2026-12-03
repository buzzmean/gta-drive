import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import pytest
from src.ai_perception import Perception
from src.manual_input import handle_manual_override
from src.config import load_config
from src.hud_perception import HUD, Navigation
from src.taxi_fsm import State, TaxiFSM

ROOT = Path(__file__).resolve().parents[1]

def make_ai():
    ai = Perception(ROOT/'models', cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = 'dark_body'
    return ai

def test_entire_1424_sequence_does_not_infer_rotation_from_exhaust():
    ai = make_ai()
    directory = ROOT/'tests/fixtures/rear_1424'
    rows = json.loads((directory/'index.json').read_text())['frames']
    held = 0
    mission = TaxiFSM(load_config())
    mission.enter(State.DRIVE_TO_PICKUP, 0.)
    mission.control_ready = mission.camera_calibrated = True
    hud = HUD(.9,.9,Navigation(-.26,has_route_line=True))
    for row in rows:
        ai.allow_rear_tracking = row['tracking_enabled']
        scene = ai.analyze(cv2.imread(str(directory/row['file'])))
        assert scene.camera_issue in (None, 'camera_pitch_low'), (row['frame_id'],scene.camera_issue)
        assert abs(scene.camera_axis_error) <= .025
        held += scene.rear_orientation_held
        intent = mission.update(hud,row['speed'],row['captured_s']-rows[0]['captured_s'],
                                on_road=True,camera_issue=scene.camera_issue,
                                camera_body_aspect=scene.camera_body_aspect)
        assert mission.state == State.DRIVE_TO_PICKUP
        assert intent.action is None
        assert intent.motion != 'camera_align'

    assert held >= 8

@pytest.mark.parametrize('name',['front_1256.jpg','camera_side_0555.jpg'])
def test_front_or_side_revokes_previously_verified_rear(name):
    ai = make_ai()
    assert ai.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1424/00.jpg'))).camera_issue is None
    ai.allow_rear_tracking = True
    scene = ai.analyze(cv2.imread(str(ROOT/'tests/fixtures'/name)))
    assert scene.camera_misaligned and not scene.rear_orientation_held
    assert not ai.rear_orientation_verified

def test_new_activation_cannot_inherit_obscured_orientation():
    ai = make_ai()
    ai.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1424/00.jpg')))
    ai.allow_rear_tracking = False
    scene = ai.analyze(cv2.imread(str(ROOT/'tests/fixtures/rear_1424/31.jpg')))
    assert scene.camera_misaligned and not scene.rear_orientation_held

@pytest.mark.parametrize('device,key,action,source,stop',[
    ('mouse',None,'move','physical',True),
    ('keyboard','w','down','physical',True),
    ('keyboard','v','down','physical',True),
    ('keyboard','pause','down','physical',False),
    ('keyboard','f9','down','physical',False),
    ('keyboard','f10','down','physical',False),
    ('mouse',None,'move','injected',False),
])
def test_manual_intervention_cancels_worker_and_revokes_epoch(device,key,action,source,stop):
    worker = SimpleNamespace(cancelled=Event())
    control = SimpleNamespace(active=True,epoch=4,pause=Mock())
    handle_manual_override(control,worker,dict(device=device,key=key,action=action,source=source))
    assert worker.cancelled.is_set() == stop
    if stop:
        control.pause.assert_called_once_with('manual_override',4)
    else:
        control.pause.assert_not_called()
