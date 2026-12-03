"""Pose disappearance under exhaust is not positive camera-rotation evidence."""
import json
from pathlib import Path

import cv2
import numpy as np

from src.ai_perception import Perception
from src.telemetry import save_camera_context

ROOT = Path(__file__).resolve().parents[1]


def perception():
    ai = Perception(ROOT/"models",cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    return ai


def haze(frame, preserve_lamps):
    result = frame.copy()
    h,w = frame.shape[:2]
    roi = result[int(.43*h):int(.84*h),int(.34*w):int(.68*w)]
    roi[:] = cv2.convertScaleAbs(roi,alpha=.6,beta=80)
    if preserve_lamps:
        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        b,g,r = cv2.split(frame.astype(np.float32))
        red = (((hsv[:,:,0]<=9)|(hsv[:,:,0]>=170)) & (hsv[:,:,1]>=60)
               & (hsv[:,:,2]>=20) & (r>1.3*g) & (r>1.22*b))
        result[red] = frame[red]
    return result


def test_verified_rear_pose_survives_unknown_dark_silhouette_with_independent_lamps(monkeypatch):
    ai = perception()
    clock = [0.]
    ai.rear_view.clock = lambda:clock[0]
    frame = cv2.imread(str(ROOT/"tests/fixtures/axial_rear_1118.jpg"))
    assert ai.analyze(frame).camera_issue is None
    reference = ai.rear_view.reference
    ai.allow_rear_tracking = True
    # Isolate a body-segmentation dropout. Exposure-adaptive segmentation can
    # now recover this silhouette directly, independently of temporal tracking.
    monkeypatch.setattr("src.ai_perception.rear_body_profile",lambda frame:(None,None))
    smoky = haze(frame,True)
    for now in (.1,.5,1.5,2.5,3.5):
        clock[0] = now
        scene = ai.analyze(smoky)
        assert scene.camera_raw_issue == "rear_axis_unconfirmed"
        assert scene.camera_axis_error is None and scene.rear_lamps_confirmed
        assert scene.camera_issue is None and scene.rear_view_tracked
        assert scene.rear_tracking_inliers >= 20
        assert ai.rear_view.reference is reference  # no accumulating pose drift
    # Losing BOTH direct cues cannot renew the tracking lease indefinitely.
    clock[0] = 3.6
    missing = ai.analyze(haze(frame,False))
    assert missing.rear_view_tracked and not missing.rear_lamps_confirmed
    clock[0] = 5.6
    assert ai.analyze(haze(frame,False)).camera_misaligned


def test_real_haze_frame_cannot_establish_calibration_without_a_reference():
    ai = perception()
    ai.allow_rear_tracking = True
    frame = cv2.imread(str(ROOT/"tests/fixtures/rear_haze_1312.jpg"))
    scene = ai.analyze(frame)
    assert scene.rear_lamps_confirmed
    assert scene.camera_misaligned
    assert not scene.rear_view_tracked


def test_side_view_invalidates_reference_even_with_new_rear_evidence(monkeypatch):
    ai = perception()
    rear = cv2.imread(str(ROOT/"tests/fixtures/axial_rear_1118.jpg"))
    assert ai.analyze(rear).camera_issue is None
    ai.allow_rear_tracking = True
    side = cv2.imread(str(ROOT/"tests/fixtures/camera_side_0555.jpg"))
    assert ai.analyze(side).camera_misaligned
    assert ai.rear_view.reference is None
    monkeypatch.setattr("src.ai_perception.rear_body_profile",lambda frame:(None,None))
    assert ai.analyze(haze(rear,True)).camera_misaligned


def test_camera_context_is_bounded_and_preserves_frame_order(tmp_path):
    frame = np.zeros((30,40,3),np.uint8)
    frames = [(frame,dict(frame_id=i,camera_issue=None,rear_lamps_confirmed=np.bool_(True))) for i in range(40)]
    path = save_camera_context(tmp_path,frames,"camera_misaligned")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert [r["frame_id"] for r in data["frames"]] == list(range(8,40))
    assert all(r["rear_lamps_confirmed"] is True for r in data["frames"])
    assert len(list(tmp_path.glob("*.jpg"))) == 32
    save_camera_context(tmp_path,frames[:2],"camera_axis_unconfirmed")
    assert len(list(tmp_path.glob("*.jpg"))) == 32
    assert len(json.loads(Path(path).read_text(encoding="utf-8"))["frames"]) == 2


def test_incomplete_camera_context_does_not_leave_a_stale_manifest(tmp_path,monkeypatch):
    (tmp_path/"index.json").write_text("{}",encoding="utf-8")
    monkeypatch.setattr(cv2,"imwrite",lambda *args,**kwargs:False)
    assert save_camera_context(tmp_path,[(np.zeros((20,20,3),np.uint8),{})],"camera_misaligned") is None
    assert not (tmp_path/"index.json").exists()
