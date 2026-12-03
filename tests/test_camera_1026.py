from pathlib import Path
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception
from src.config import load_config
from src.corridor import paired_tail_lights


def test_1026_saved_failure_frame_has_visible_rear_lenses():
    root=Path(__file__).resolve().parents[1]
    ai=Perception(root/"models",cpu=True)
    ai.auto_align=ai.require_taillights=True
    ai.allow_rear_tracking=True
    ai.ego_mask=tuple(load_config()["camera"]["ego_mask_xyxy"])
    frame=cv2.imread(str(root/"tests/fixtures/rear_1026_warm_lenses.jpg"))
    scene=ai.analyze(frame)
    assert scene.camera_raw_issue is None
    assert not scene.camera_misaligned
    assert not scene.rear_view_tracked


@pytest.mark.parametrize("hue,expected",[(0,True),(12,True),(15,True),(25,False),(35,False)])
def test_dim_warm_red_lenses_still_require_red_spectrum(hue,expected):
    hsv=np.zeros((160,256,3),np.uint8)
    hsv[105:110,30:75]=(hue,160,65)
    hsv[105:110,180:225]=(hue,160,65)
    frame=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    assert paired_tail_lights(frame,(0,0,256,160),warm=True)==expected


def test_warm_spectrum_cannot_establish_initial_calibration():
    root=Path(__file__).resolve().parents[1]
    ai=Perception(root/"models",cpu=True)
    ai.auto_align=ai.require_taillights=True
    ai.ego_mask=tuple(load_config()["camera"]["ego_mask_xyxy"])
    frame=cv2.imread(str(root/"tests/fixtures/rear_1026_warm_lenses.jpg"))
    assert ai.analyze(frame).camera_issue == "rear_lights_unconfirmed"
