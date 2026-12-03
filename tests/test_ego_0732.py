from pathlib import Path
import cv2
import numpy as np
from src.ai_perception import Perception, _decode_objects
from src.config import load_config, DEFAULT_EGO_MASK
from src.hud_perception import HUD, Navigation
from src.taxi_fsm import TaxiFSM, State


def test_real_ego_outside_fixed_mask_is_not_an_obstacle():
    ai = Perception(Path(__file__).resolve().parents[1]/"models", cpu=True)
    ai.auto_align = ai.require_taillights = True
    frame = cv2.imread(str(Path(__file__).parent/"fixtures/ego_side_0732.jpg"))
    scene = ai.analyze(frame)
    assert scene.ego_box is not None and not scene.objects
    assert scene.camera_misaligned  # Removing ego never authorizes a side view.


def test_ego_filter_preserves_person_and_adjacent_car():
    raw = np.zeros((1,84,3), np.float32)
    for i,(box,label) in enumerate([((94,64,90,36),2),((150,60,24,30),2),((100,65,20,35),0)]):
        raw[0,:4,i]=box
        raw[0,4+label,i]=.99
    objects,_ = _decode_objects(raw,(1,1,0,0),(200,100),75,ego_mask=DEFAULT_EGO_MASK)
    assert sorted(o.name for o in objects)==['car','person']


def test_calibrated_camera_loss_stops_without_another_orbit():
    f=TaxiFSM(load_config()); hud=HUD(.9,.8,Navigation())
    for t in (0.,.1,.2): f.update(hud,0,t)
    assert f.camera_calibrated
    f.enter(State.DRIVE_TO_PICKUP,.3,'JOIN_ROAD')
    for t in (.4,.5,.6,1.3):
        result=f.update(hud,0,t,camera_issue='rear_lights_unconfirmed')
        assert result.action is None
    assert f.state==State.PAUSED and f.pause_reason=='camera_misaligned'
    f.begin_camera_check()
    assert f.camera_guard('oblique_ego_view',1.).action=='camera_coarse'
