"""Rear orientation continuity through exhaust smoke; no input or desktop capture."""
from pathlib import Path
from dataclasses import replace
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception
from src.corridor import RearViewContinuity
from src.config import load_config, DEFAULT_EGO_MASK
from src.planner import TaxiPlanner
from src.hud_perception import HUD, Navigation
from src.taxi_fsm import Intent, TaxiFSM, State
ROOT = Path(__file__).resolve().parents[1]

def frame(t):
    return cv2.imread(str(ROOT/f"tests/fixtures/camera_0923/{t}.jpg"))

def test_smoke_sequence_preserves_confirmed_rear_view_and_motion():
    cfg = load_config()
    ai = Perception(ROOT/"models", cpu=True)
    ai.auto_align = ai.require_taillights = ai.allow_rear_tracking = True
    ai.ego_mask = tuple(cfg["camera"]["ego_mask_xyxy"])
    fsm = TaxiFSM(cfg)
    fsm.state = State.DRIVE_TO_DROPOFF
    fsm.control_ready = True
    planner = TaxiPlanner(cfg)
    hud = HUD(.9,.9,Navigation(gps_angle=1., has_route_line=True))
    for t in (5.25,5.5,5.75,6,6.25,6.5,7):
        ai.rear_view.clock = lambda: t
        scene = ai.analyze(frame(t))
        assert scene.camera_issue is None
        assert fsm.camera_guard(scene.camera_issue, t) is None
        assert fsm.state != State.PAUSED
        motion = planner.decide(scene,hud,Intent("join_road"),6,t)
        assert motion.reason not in ("camera_align","no_confirmed_exit")
        if scene.rear_view_tracked:
            assert scene.camera_raw_issue == "rear_lights_unconfirmed"
            assert scene.rear_tracking_inliers >= 20
            assert motion.target <= 10
        if t >= 6:
            assert motion.target > 0


def test_tracking_never_establishes_initial_calibration_or_extends_lease():
    tracker = RearViewContinuity()
    clock = [0.]
    tracker.clock = lambda: clock[0]
    tracker.update(frame(5.25),None,DEFAULT_EGO_MASK)
    clock[0] = .25
    missing = "rear_lights_unconfirmed"
    assert tracker.update(frame(5.5),missing,DEFAULT_EGO_MASK,False) == missing
    assert tracker.update(frame(5.5),missing,DEFAULT_EGO_MASK,True) is None
    clock[0] = 2.01
    assert tracker.update(frame(5.5),missing,DEFAULT_EGO_MASK,True) == missing
    assert not tracker.tracked


@pytest.mark.parametrize("kind", ["blank", "rotate", "oblique"])
def test_unknown_or_rotated_view_cannot_borrow_rear_confirmation(kind):
    tracker = RearViewContinuity()
    tracker.clock = lambda: 0.
    ref = frame(5.25)
    tracker.update(ref,None,DEFAULT_EGO_MASK)
    issue = "rear_lights_unconfirmed"
    if kind == "blank":
        candidate = np.zeros_like(ref)
    elif kind == "rotate":
        h,w = ref.shape[:2]
        candidate = cv2.warpAffine(ref,cv2.getRotationMatrix2D((w/2,h/2),20,1),(w,h))
    else:
        candidate = ref
        issue = "oblique_ego_view"
    assert tracker.update(candidate,issue,DEFAULT_EGO_MASK,True) == issue
    assert not tracker.tracked


def test_confirmed_central_exit_does_not_restart_when_evidence_source_changes(monkeypatch):
    from src.ai_perception import Scene, Lane
    from src.corridor import Candidate, Corridor
    mask = np.ones((100,200),np.uint8)
    scene = Scene(mask, mask*0,Lane((100,40),0,0),[],"CPU",0)
    planner = TaxiPlanner(load_config())
    hud = HUD(.9,.9,Navigation(gps_angle=1.,has_route_line=True))
    source = ["visible_asphalt"]
    monkeypatch.setattr("src.planner.forward_candidate",lambda s,d,*a:
                        Candidate(d,Corridor.CONFIRMED if d == 0 else Corridor.UNKNOWN,source[0]))
    for i in range(10):
        source[0] = "visible_asphalt" if i%2 == 0 else "appearance_supported_asphalt"
        motion = planner.decide(scene,hud,Intent("join_road"),5,i*.1)
        if i >= 2:
            assert motion.target > 0 and motion.reason != "confirming_exit"
