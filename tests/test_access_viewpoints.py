"""Access must survive pitch/zoom changes, but never invent traversable ground."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.ai_perception import Detection, Perception
from src.config import load_config
from src.corridor import observed_access_body
from src.hud_perception import HUD, Navigation
from src.planner import TaxiPlanner
from src.taxi_fsm import Intent

ROOT = Path(__file__).resolve().parents[1]
HUD_ROAD = HUD(.9, .8, Navigation(-.23, has_route_line=True))


@pytest.fixture(scope="module")
def ai():
    model = Perception(ROOT / "models", cpu=True)
    model.auto_align = model.require_taillights = True
    return model


def image(name):
    return cv2.imread(str(ROOT / "tests/fixtures" / (name+".jpg")))


def decide(scene):
    planner = TaxiPlanner(load_config())
    for t in (0., .1, .2):
        result = planner.decide(scene, HUD_ROAD, Intent("join_road"), 0, t)
        if t < .2:
            assert result.target == 0
    return result


@pytest.mark.parametrize("name", ["garage_rear_0746", "yard_rear_0758"])
@pytest.mark.parametrize("scale,dy", [(1., 0), (1., -20), (1., 20), (.95, 0), (1.05, 0)])
def test_real_rear_views_and_pitch_zoom_perturbations(ai, name, scale, dy):
    frame = image(name)
    h, w = frame.shape[:2]
    transform = cv2.getRotationMatrix2D((w*.5, h*.65), 0, scale)
    transform[1, 2] += dy
    frame = cv2.warpAffine(frame, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
    scene = ai.analyze(frame)
    assert scene.camera_issue is None
    result = decide(scene)
    assert result.reason == "appearance_supported_access"
    assert 0 < result.target <= 10 and result.steer == 0


@pytest.mark.parametrize("name", ["yard_side_0758", "oblique_rear_0739"])
def test_side_views_never_get_an_access_fallback(ai, name):
    scene = ai.analyze(image(name))
    assert scene.camera_issue is not None and scene.access_road is None
    assert decide(scene).target == 0


@pytest.mark.parametrize("colour", [(35, 115, 35), (220, 220, 220), (20, 20, 20)])
def test_no_crossing_a_gap_in_the_new_low_camera_view(ai, colour):
    frame = image("yard_rear_0758")
    frame[420:455, 500:1400] = colour
    scene = ai.analyze(frame)
    assert decide(scene).target == 0


def test_forward_person_blocks_adaptive_access(ai):
    scene = ai.analyze(image("yard_rear_0758"))
    scene = replace(scene, objects=[Detection("person", .95, (880, 360, 110, 150), 5)])
    assert decide(scene).target == 0


@pytest.mark.parametrize("name", ["garage_rear_0746", "yard_rear_0758"])
def test_cached_appearance_cannot_outlive_model_evidence(ai, name):
    scene = ai.analyze(image(name))
    assert scene.access_road is not None
    scene = replace(scene, drivable_area=np.zeros_like(scene.drivable_area), lane=None)
    assert decide(scene).target == 0


def test_featureless_dark_scene_does_not_invent_body_location():
    fallback = (.37, .42, .65, .84)
    assert observed_access_body(np.zeros((1080, 1920, 3), np.uint8), fallback) == fallback
