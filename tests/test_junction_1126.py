from pathlib import Path
from dataclasses import replace
import cv2
import numpy as np
import pytest
from src.ai_perception import Perception,Scene,Lane,Detection
from src.config import load_config
from src.planner import TaxiPlanner,junction_ahead
from src.hud_perception import HUD,Navigation
from src.taxi_fsm import Intent

@pytest.fixture(scope="module")
def approach():
    root=Path(__file__).resolve().parents[1]
    ai=Perception(root/"models",cpu=True)
    ai.auto_align=ai.require_taillights=ai.allow_rear_tracking=True
    ai.ego_mask=tuple(load_config()["camera"]["ego_mask_xyxy"])
    return [ai.analyze(cv2.imread(str(root/f"tests/fixtures/junction_1126_{t}.jpg"))) for t in (0,5)]


def test_1126_t_junction_slowdown_precedes_loss_of_forward_surface(approach):
    assert junction_ahead(approach[0])
    p=TaxiPlanner(load_config())
    hud=HUD(.9,.9,Navigation(.58,has_route_line=True))
    result=p.decide(approach[0],hud,Intent("drive"),15,0)
    assert 0<result.target<=12
    result=p.decide(approach[1],hud,Intent("drive"),15,.1)
    assert result.target<=12
    assert p.diagnostics.get("junction_ahead")


def test_junction_warning_cannot_open_an_unseen_path(approach):
    p=TaxiPlanner(load_config())
    hud=HUD(.9,.9,Navigation(.85,has_route_line=True))
    p.decide(approach[0],hud,Intent("drive"),10,0)
    s=replace(approach[0],drivable_area=np.zeros_like(approach[0].drivable_area),access_road=None,lane=None)
    assert p.decide(s,hud,Intent("drive"),10,.1).target==0


def test_straight_road_retains_cruise_after_junction_warning_expires():
    cfg=load_config()
    mask=np.ones((100,200),np.uint8)
    s=Scene(mask,mask*0,Lane((100,40),0,0),[],"CPU",0)
    assert not junction_ahead(s)
    p=TaxiPlanner(cfg)
    hud=HUD(.9,.9,Navigation(.4,has_route_line=True))
    assert p.decide(s,hud,Intent("drive"),20,0).target==60
    p.junction_until=5.
    assert p.decide(s,hud,Intent("drive"),10,1).target<=12
    assert p.decide(s,hud,Intent("drive"),20,5.1).target==60
