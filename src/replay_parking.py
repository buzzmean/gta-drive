from dataclasses import replace
"""Read the parking DVR without instantiating any keyboard, gamepad or menu adapter."""
import argparse
import json
from pathlib import Path
from time import monotonic

import cv2

from .ai_perception import Perception
from .config import load_config, pixels
from .control import Sample, drive_decision
from .hud_perception import HUDPerception, VitalFilter
from .hud_perception import vehicle_hud_visible
from .delivery_landmarks import DeliveryLandmarks
from .order_receipt import ScreenReceipts
from .planner import TaxiPlanner, red_signal
from .speedometer import SpeedHistory, Speedometer
from .taxi_fsm import Intent, State, TaxiFSM


def replay(path, times=None, *, config=None):
    cfg = load_config() if config is None else config
    ai = Perception(Path(__file__).resolve().parents[1] / "models", cpu=True,
                    surface=cfg["perception"]["surface_refinement"])
    ai.camera_mode = cfg["camera"]["mode"]
    ai.auto_align = cfg["camera"]["auto_align"]
    ai.require_taillights = cfg["camera"]["require_taillights"]
    ai.axial_profile = cfg["camera"]["axial_profile"]
    ai.axial_tolerance = cfg["camera"]["axial_tolerance"]
    ai.axial_release_tolerance = cfg["camera"]["axial_release_tolerance"]
    ai.max_body_aspect = cfg["camera"]["max_body_aspect"]
    ai.ego_mask = tuple(cfg["camera"]["ego_mask_xyxy"])
    sensors, meter = HUDPerception(cfg), Speedometer()
    meter.warm_up()
    receipts = ScreenReceipts.from_config(cfg, meter.ocr)
    speeds, planner, mission = SpeedHistory(), TaxiPlanner(cfg), TaxiFSM(cfg)
    landmarks = DeliveryLandmarks()
    vitals = VitalFilter()
    eligibility = TaxiPlanner(cfg)
    mission.begin_camera_check()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        applied_throttle = False
        epoch = None
        for t in (times if times is not None else (i/2 for i in range(28, 59))):
            if epoch is None:
                epoch = t
            frame_id = round(t * fps)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Missing video frame {frame_id}")
            captured = monotonic()
            meter.roi = pixels(cfg["speed_roi"], frame.shape)
            reading = meter.read(frame)
            speed = speeds.update(reading if vehicle_hud_visible(frame) else None, t)
            ai.allow_rear_tracking = mission.control_ready or mission.camera_pitch_active
            ai.rear_view.clock = lambda: t
            scene = ai.analyze(frame)
            model_time = monotonic()
            hud = sensors.read(frame, scene.objects, vehicle_hud=speeds.last_valid == t,
                               find_dialog=True)
            raw = hud
            if mission.foot_active:
                vitals = VitalFilter()
                hud = replace(raw, health=None, fuel=None)
            else:
                hud = vitals.update(raw, t, service=mission.vital_service)
            eligible = eligibility.decide(scene, hud, Intent("join_road"), speed, t)
            event = None
            if receipts:
                event = receipts.read(frame, mission, t, stopped=speeds.last_valid == t and speed <= 1)
                if mission.state in (State.DRIVE_TO_PICKUP, State.PICKUP, State.DRIVE_TO_DROPOFF):
                    leg = "recipient" if mission.state == State.DRIVE_TO_DROPOFF else "sender"
                    hud = replace(hud, destination=receipts.hud.destination(frame, leg))
                    hud = replace(hud, foot=landmarks.read(frame, scene, replace(raw, destination=hud.destination), speed if speeds.last_valid == t else None, mission))
            intent = mission.update(hud, speed if speeds.last_valid == t else None, t,
                                    on_road=planner.on_road(scene, joining=mission.phase == "JOIN_ROAD"), event=event,
                                    accepted=receipts is not None and receipts.accepted(mission.order_id+1, t),
                                    # Offline inference does not age the video frame.
                                    # Freshness and gaps use the media clock t;
                                    # live deadlines remain in main_drive/Control.
                                    fresh=True,
                                    camera_issue=scene.camera_issue, near_axis=scene.camera_near_axis,
                                    camera_body_aspect=scene.camera_body_aspect,
                                    lane_offset=scene.lane.lane_offset if scene.lane else None)
            red = any(o.name == "traffic light" and red_signal(frame, o.box) for o in scene.objects)
            motion = planner.decide(scene, hud, intent, speed, t, red, recovery_enabled=mission.on_delivery_leg or mission.phase == "UTURN",
                                    speed_estimated=speeds.last_valid != t,
                                    throttle_applied=applied_throttle)
            if motion.reason == "junction_turn_timeout":
                mission.pause(motion.reason)
            if mission.state == State.PAUSED:
                motion = replace(motion, target=0, steer=0, reason=mission.pause_reason, action=None)
            elif mission.foot_active:
                motion = replace(motion, target=0, steer=0, reason="foot_interaction", action=None)
            sample = Sample(t, speed, speeds.last_valid, motion.target, motion.steer, None, motion.reason,
                            taxi_state=mission.state.value, stall_recovery=motion.stall_recovery, rear_confirmed=motion.rear_confirmed, reverse_until=motion.reverse_until)
            keys, reason = drive_decision(sample, t, epoch)
            applied_throttle = "w" in keys
            yield dict(menu_kind=hud.menu_kind, personal_work=hud.personal_work, destination=vars(hud.destination) if hud.destination else None, foot=vars(hud.foot),
                       receipt=vars(event) if event else None, paid_orders=mission.paid_orders, hp=hud.health, fuel=hud.fuel, ready_frames=mission.ready_frames, lane=scene.lane.lane_offset if scene.lane else None, control_ready=mission.control_ready, eligible_join_target=eligible.target, frame_id=frame_id, media_s=t, monotonic_s=captured, frame_age_ms=(monotonic()-captured)*1000,
                       model_age_ms=(monotonic()-model_time)*1000, speed=speed, estimated=speeds.last_valid != t,
                       gps_angle=hud.nav.gps_angle, has_route_line=hud.nav.has_route_line,
                       line_quality=getattr(hud.nav, "line_quality", None), speed_source="rapidocr" if speeds.last_valid == t else "held" if speed is not None else "unknown",
                       camera_phase=getattr(mission, "camera_phase", None), camera_attempt=getattr(mission, "camera_attempts", 0),
                       camera_misaligned=getattr(scene, "camera_misaligned", None), cycle_view=getattr(mission, "cycle_view_now", False),
                       camera_issue=getattr(scene, "camera_issue", None), visual_motion=getattr(scene, "visual_motion", None), detections=len(scene.objects), state=mission.state.value, phase=mission.phase,
                       action=motion.action or intent.action, recovery=sorted(getattr(planner, "failed", ())),
                       target=motion.target, steer=motion.steer, reason=motion.reason,
                       simulated_keys=sorted(keys), adapter="dry-run", applied=[], control_reason=reason,
                       corridor=getattr(planner, "diagnostics", None))
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    for row in replay(parser.parse_args().video):
        print(json.dumps(row), flush=True)
