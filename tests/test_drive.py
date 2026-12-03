from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.ai_perception import blob, letterbox, mask, lane_geometry, detections, Perception, overlay
from src.control import BrakeGuard, Control, keys_for
from src.route_follower import RouteFollower, signature
from src.speedometer import Speedometer
from src.main_drive import main


def test_rgb_normalization_and_padding():
    frame = np.full((100, 200, 3), (0, 64, 255), np.uint8)
    x = blob(frame, (640, 360))
    assert x.shape == (1, 3, 360, 640) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, :, 0, 0], [1, 64/255, 0])
    x, tf = letterbox(frame)
    assert tf == (3.2, 3.2, 0, 160)
    np.testing.assert_allclose(x[0, :, 0, 0], 114/255)


def test_two_class_mask():
    logits = np.array([[[[.8, .2]], [[.2, .8]]]])
    np.testing.assert_equal(mask(logits, (4, 1)), [[0, 0, 1, 1]])


def test_yolo_mapping_and_classwise_nms():
    raw = np.zeros((1, 84, 4), np.float32)
    raw[0, :4] = np.array([320, 320, 64, 96])[:, None]
    raw[0, 6, :2] = [.9, .8]
    raw[0, 4, 2] = .7
    raw[0, 4+14, 3] = 1
    found = detections(raw, (3.2, 3.2, 0, 160), (200, 100))
    assert {obj.name for obj in found} == {"person", "car"}
    assert len(found) == 2
    assert all(obj.box == (90, 35, 20, 30) and obj.distance > 0 for obj in found)


@pytest.mark.parametrize("vehicle_class", [2, 3, 5, 7], ids=["car", "motorcycle", "bus", "truck"])
def test_ego_filtered_but_traffic_and_pedestrians_remain(vehicle_class):
    # Frame 400x200, padded with 100 pixels above and below for the detector.
    raw = np.zeros((1, 84, 6), np.float32)
    raw[0, :4] = np.array([
        [112, 206, 64, 20],    # cx/W=.28, bottom/H=.58, width/W=.16
        [300, 240, 200, 100],  # off-center but covers half the ego region
        [200, 220, 40, 20],    # narrow car ahead with bottom/H=.65
        [360, 270, 40, 40],    # vehicle alongside
        [200, 270, 80, 40],    # pedestrian satisfying the ego geometry
        [200, 270, 80, 40],    # traffic light with the same box
    ]).T
    raw[0, 4 + vehicle_class, :2] = .95
    raw[0, 4 + 2, 2:4] = .9
    raw[0, 4, 4] = .9
    raw[0, 4 + 9, 5] = .9
    found = detections(raw, (1, 1, 0, 100), (400, 200))
    assert sorted((obj.name, obj.box) for obj in found) == [
        ("car", (180, 110, 40, 20)),
        ("car", (340, 150, 40, 40)),
        ("person", (160, 150, 80, 40)),
        ("traffic light", (160, 150, 80, 40)),
    ]


def test_preview_draws_only_surviving_motorcycle():
    frame = np.zeros((640, 640, 3), np.uint8)
    raw = np.zeros((1, 84, 2), np.float32)
    raw[0, :4] = np.array([[320, 420, 160, 100], [320, 180, 40, 30]]).T
    raw[0, 4 + 3] = .95
    background = np.zeros((1, 2, 4, 4), np.float32)
    background[:, 0] = 4  # confident background for the soft road threshold
    ai = Perception.__new__(Perception)
    ai.rear_reference = None
    ai.previous_view = None
    ai.fov = 75
    ai.segment = Mock(provider="CPU")
    ai.segment.run.return_value = [background, background]
    ai.detect = Mock(provider="CPU")
    ai.detect.run.return_value = [raw]

    scene = ai.analyze(frame)
    assert [obj.box for obj in scene.objects] == [(300, 165, 40, 30)]
    preview = overlay(frame, scene)
    assert not preview[330:480, 230:411].any()  # No ego box or distance label.
    assert preview[165, 320].any()  # Top edge of the motorcycle ahead.


@pytest.mark.parametrize("cx,bottom,width,height,filtered", [
    (288, 130, 64, 20, True),   # inclusive right edge
    (289, 130, 64, 20, False),  # center just outside
    (200, 115, 64, 20, False),  # bottom just above threshold
    (200, 130, 63, 20, False),  # width just under threshold
    (302, 200, 196, 110, False),  # area below 95% height does not count
])
def test_ego_geometry_limits(cx, bottom, width, height, filtered):
    from src.ai_perception import is_ego_vehicle
    assert is_ego_vehicle("car", cx-width/2, bottom-height, cx+width/2,
                          bottom, 400, 200) == filtered


def test_lane_offset_and_heading():
    road = np.zeros((100, 200), np.uint8)
    road[:, 50:160] = 1
    lines = np.zeros_like(road)
    for y in range(100):
        shift = (66-y)//2
        lines[y, 80+shift] = lines[y, 140+shift] = 1
    lane = lane_geometry(road, lines)
    assert lane.center == (129, 28)
    assert lane.lane_offset == pytest.approx(.29)
    assert lane.lane_heading > 0
    assert lane_geometry(np.zeros_like(road), lines) is None


def test_road_softmax_cutoff_and_lane_line_threshold():
    probabilities = np.array([.01, .249, .25, .30, .51], np.float32)
    logits = np.stack((np.log1p(-probabilities), np.log(probabilities)))[None, :, None, :]
    np.testing.assert_array_equal(mask(logits, (5, 1), road=True), [[0, 0, 1, 1, 1]])
    np.testing.assert_array_equal(mask(logits, (5, 1)), [[0, 0, 0, 0, 1]])


def test_unmarked_dark_road_across_frames_with_missing_rows():
    h, w = 200, 400
    for probability, gap in [(.29, 97), (.30, 102), (.31, 112)]:
        da = np.full((1, 2, h, w), -5., np.float32)
        da[:, 0] = 0.
        da[:, 1, 92:133, 100:300] = np.log(probability / (1 - probability))
        da[:, 1, gap:gap+3] = -5.
        road = mask(da, (w, h), road=True)
        lane = lane_geometry(road, np.zeros_like(road))
        assert lane is not None
        assert lane.lane_offset == pytest.approx(.15, abs=.01)
        assert lane.lane_heading == pytest.approx(0.)


def test_ego_silhouette_and_lower_frame_cannot_supply_road_evidence():
    road = np.zeros((200, 400), np.uint8)
    road[120:, 120:280] = 1
    road[160:] = 1  # below the extended scan band
    lines = np.zeros_like(road)
    assert lane_geometry(road, lines, (120, 120, 280, 200)) is None
    road[100:120, 120:280] = 1
    assert lane_geometry(road, lines, (120, 100, 280, 200)) is None
    # A narrow visible strip above the roof is sufficient.
    road[92:104, 190:210] = 1
    assert lane_geometry(road, lines, (120, 104, 280, 200)) is not None


@pytest.mark.parametrize("ego_box", [None, (112, 90, 288, 190)])
def test_road_on_both_sides_of_car_matches_unobstructed_corridor(ego_box):
    road = np.zeros((200, 400), np.uint8)
    road[135:157, 60:340] = 1  # visible only below the old scan band
    lines = np.zeros_like(road)
    expected = lane_geometry(road, lines, ego_box)
    assert expected is not None
    road[135:157, 110:290] = 0  # segmentation gap slightly wider than the box
    original = road.copy()
    assert lane_geometry(road, lines, ego_box) == expected
    np.testing.assert_array_equal(road, original)
    road[:, 290:] = 0
    assert lane_geometry(road, lines, ego_box) is None  # no invented opposite edge


def test_road_only_in_upper_scan_band():
    road = np.zeros((200, 400), np.uint8)
    road[56:80, 125:285] = 1
    lane = lane_geometry(road, np.zeros_like(road))
    assert lane is not None and lane.center[1] == 56


@pytest.mark.parametrize("speed,target", [(10, 0), (71, 60)])
def test_brake_key_events(speed, target):
    control = Control.__new__(Control)
    control.device = Mock()
    control.held = {"w", "a"}
    control.brake_guard, control.brake_reading = BrakeGuard(), speed
    control.apply(keys_for(speed, target, -1, 0))
    control.device.send.assert_any_call("s", True)
    assert control.held == {"s"}
    control.apply(keys_for(0, 0, 1, 0))
    assert not control.held
    control.device.send.assert_called_with("s", False)


@pytest.mark.parametrize("speed,target,width_ms", [
    (0, 100, 80), (15, 100, 65), (40, 60, 44), (74, 80, 30),
    (75, 80, 0), (78, 80, 0), (80, 80, 0), (0, 5, 0),
])
def test_pwm_period_and_duty(speed, target, width_ms):
    for cycle in range(3):
        on = [ms for ms in range(275)
              if "w" in keys_for(speed, target, 0, cycle*.275+(ms+.5)/1000)]
        assert on == list(range(width_ms))


def map_image(seed):
    a = np.random.default_rng(seed).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    return cv2.GaussianBlur(a, (7, 7), 1.5)


def test_rotation_occlusion_loss_reacquisition_finish():
    maps = [map_image(i) for i in range(16)]
    follower = RouteFollower(np.stack(list(map(signature, maps))), np.zeros(16))
    transform = cv2.getRotationMatrix2D((63.5, 63.5), 57, 1)
    rotated = cv2.warpAffine(maps[2], transform, (128, 128))
    cv2.circle(rotated, (64, 64), 12, (255, 255, 255), -1)
    rotated[:16, :16] = 0
    match = follower.update(rotated, 40)
    assert match.index == 2 and match.heading == pytest.approx(-np.deg2rad(57), abs=.06)
    assert follower.update(np.zeros_like(rotated), 10).index is None
    assert not follower.update(maps[-1], 10).arrived
    assert not follower.update(maps[-1], None).arrived
    assert follower.update(maps[-1], 2).arrived


def test_real_ocr_relative_roi():
    meter = Speedometer()
    frame = np.zeros((1000, 1800, 3), np.uint8)
    for text, expected in [("057", 57), ("0", 0), ("400", 400), ("401", None),
                           ("79", 79), ("397", 397)]:
        frame.fill(0)
        cv2.putText(frame, text, (1650, 875), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                    (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(frame, (1650, 835), (1750, 890), (0, 0, 255), 2)
        assert meter.read(frame) == expected


def test_ocr_override_and_invalid_readings(monkeypatch):
    engine = Mock()
    monkeypatch.setattr("src.speedometer.RapidOCR", lambda **kwargs: engine)
    frame = np.zeros((200, 300, 3), np.uint8)
    cv2.putText(frame, "45", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,)*3, 2)
    assert Speedometer().read(frame) is None
    engine.assert_not_called()
    meter = Speedometer((0, 0, 60, 50))
    for rows, expected in [([["45", .95]], 45), ([["5O", .99]], None),
                           ([["0", .4]], None), (None, None),
                           ([["4", .99], ["5", .99]], None)]:
        engine.return_value = rows, None
        assert meter.read(frame) == expected


def test_video_preview_has_no_keyboard(tmp_path, monkeypatch):
    from src import main_drive as drive
    from src.ai_perception import Scene
    path = tmp_path/"input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    frame = np.zeros((64, 96, 3), np.uint8)
    writer.write(frame)
    writer.release()
    masks = frame[:, :, 0]
    fake = Mock()
    fake.analyze.return_value = Scene(masks, masks, None, [], "CPU", 1.)
    monkeypatch.setattr(drive, "Perception", lambda *args, **kwargs: fake)
    monkeypatch.setattr(drive, "Control", lambda: pytest.fail("keyboard in preview"))
    for name in ("namedWindow", "resizeWindow", "setWindowProperty", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "waitKey", lambda delay: -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    main(["--video", str(path), "--tick-log", str(tmp_path/"preview.jsonl")])
    fake.analyze.assert_called_once()


def test_downloaded_graphs_cpu():
    import os
    models = Path(os.environ.get("GTA_TEST_MODELS", Path(__file__).resolve().parents[1]/"models"))
    if not (models/"twinlitenet.onnx").exists() or not (models/"yolov8n.onnx").exists():
        pytest.skip("Run setup to enable real-graph integration test")
    frame = np.zeros((360, 640, 3), np.uint8)
    scene = Perception(models, cpu=True).analyze(frame)
    assert scene.provider == "CPU" and scene.milliseconds > 0
    assert scene.drivable_area.shape == scene.lane_lines.shape == frame.shape[:2]
    assert overlay(frame, scene).shape == frame.shape


def test_speed_ocr_warmup_and_recovery_after_inference_error(monkeypatch, capsys):
    engine = Mock(side_effect=[([["0", .99]], None), RuntimeError("recognizer error"),
                               ([["0", .99]], None)])
    monkeypatch.setattr("src.speedometer.RapidOCR", lambda **kwargs: engine)
    meter = Speedometer((0, 0, 80, 64))
    frame = np.zeros((64, 80, 3), np.uint8)
    cv2.putText(frame, "0", (20, 49), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,)*3, 3)
    meter.warm_up()
    assert engine.call_count == 1
    assert meter.read(frame) is None
    assert "RuntimeError: recognizer error" in capsys.readouterr().err
    assert meter.read(frame) == 0
