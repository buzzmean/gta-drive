from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.ai_perception import Detection, Perception, exclude_observed_body
from src.config import load_config
from src.hud_perception import HUD, Navigation
from src.planner import TaxiPlanner
from src.road_surface import marking_limits, refine_road, surface_mask, surface_tensor
from src.taxi_fsm import Intent

ROOT = Path(__file__).resolve().parents[1]


def test_all_model_shapes_warm_before_live_control(monkeypatch,tmp_path):
    from unittest.mock import Mock
    import src.ai_perception as module
    models = []
    def model(*args):
        fake = Mock()
        models.append(fake)
        return fake
    monkeypatch.setattr(module,"Model",model)
    Perception(tmp_path,surface=True,warmup=True)
    assert [m.run.call_args.args[0].shape for m in models] == [(1,3,360,640),(1,3,640,640),(1,3,288,512)]
    assert all(m.run.call_count == 1 for m in models)


def test_surface_tensor_matches_export_contract():
    frame = np.full((20,30,3),(10,20,30),np.uint8)
    tensor = surface_tensor(frame)
    assert tensor.shape == (1,3,288,512) and tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    np.testing.assert_allclose(tensor[0,:,0,0],(np.array([30,20,10])/255-[.485,.456,.406])/[.229,.224,.225],rtol=1e-6)
    logits = np.zeros((1,19,4,4),np.float32)
    assert not surface_mask(logits).any()
    logits[:,0] = 8
    assert surface_mask(logits).all()
    logits[:,8] = 12  # vegetation has priority over weak road probability
    assert not surface_mask(logits).any()


def test_second_model_alone_or_green_ground_never_opens_pavement():
    image = np.full((270,480,3),80,np.uint8)
    primary = np.zeros((270,480),np.uint8)
    semantic = np.ones_like(primary)
    result,ratio = refine_road(image,primary,semantic,(.37,.42,.65,.84))
    assert not result.any() and ratio == 0
    primary[90:180,90:160] = 1
    image[:,250:] = (30,110,30)
    result,ratio = refine_road(image,primary,semantic,(.37,.42,.65,.84))
    assert ratio > 0
    assert not result[:,330:].any()
    denied,_ = refine_road(image,primary,semantic*0,(.37,.42,.65,.84))
    np.testing.assert_array_equal(denied,primary)


def test_detected_markings_veto_new_road_outside_the_envelope():
    lines = np.zeros((270,480),np.uint8)
    for y in range(65,111):
        lines[y,180:182] = lines[y,280:282] = 1
    eligible = marking_limits(np.ones_like(lines,bool),lines,.42)
    assert eligible[90,240]
    assert not eligible[90,300] and not eligible[90,160]


@pytest.mark.parametrize("name",["dark_road_0450_40.jpg","tunnel_0450_100.jpg"])
def test_real_dark_asphalt_has_a_bounded_central_corridor(name):
    ai = Perception(ROOT/"models",cpu=True,surface=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    frame = cv2.imread(str(ROOT/"tests/fixtures"/name))
    scene = ai.analyze(frame)
    assert scene.camera_issue is None and scene.refined_road_ratio > 0
    assert abs(scene.lane.lane_offset) < .05
    planner = TaxiPlanner(load_config())
    hud = HUD(.9,.9,Navigation(0,has_route_line=True))
    for t in (0.,.1,.2):
        motion = planner.decide(scene,hud,Intent("drive"),10,t)
    assert 0 < motion.target <= 16 and abs(motion.steer) < .08
    # A model-supported corridor still cannot override a new obstacle.
    blocked = replace(scene,objects=[Detection("person",.99,(900,370,120,160),3)])
    assert planner.decide(blocked,hud,Intent("drive"),10,.3).target == 0


def test_measured_zoomed_body_filter_preserves_real_traffic_and_people():
    body = (810,494,1118,684)
    own = Detection("car",.9,(810,494,306,170),11)
    ahead = Detection("car",.9,(910,380,90,70),22)
    person = Detection("person",.9,own.box,3)
    assert exclude_observed_body([own,ahead,person],body) == [ahead,person]
    assert exclude_observed_body([own],None) == [own]
    ai = Perception(ROOT/"models",cpu=True)
    ai.auto_align = ai.require_taillights = True
    ai.axial_profile = "dark_body"
    scene = ai.analyze(cv2.imread(str(ROOT/"tests/fixtures/zoomed_rear_0450_110.jpg")))
    assert scene.camera_issue == "camera_pitch_low" and not scene.objects
