from dataclasses import replace
from .hud_perception import chat_input_visible, vehicle_hud_visible
if __name__ == "__main__":
    from .run_console import run_logged

    def launch():
        from .main_drive import main
        main()

    raise SystemExit(run_logged(launch))

import argparse
from contextlib import ExitStack
from copy import copy
from collections import deque
from pathlib import Path
from time import monotonic

import cv2

from .ai_perception import Perception, create_preview_window, overlay
from .capture import LiveScreenCapture, VideoFileCapture, crop, rectangle
from .control import Control, Sample
from .watchdog import GameWindow, ProgressWatchdog
from .telemetry import TickLog, save_camera_context
from .route_follower import RouteFollower
from .speedometer import SpeedHistory, Speedometer
from .config import DEFAULT_CONFIG, load_config, pixels
from .game_input import InputWorker, MOUSE_TURNS
from .hud_perception import HUDPerception, VitalFilter
from .delivery_landmarks import DeliveryLandmarks
from .order_receipt import ScreenReceipts
from .planner import TaxiPlanner, plan, red_signal
from .taxi_fsm import Intent, TaxiFSM, State


def report_control(sample, speed, keys, reason):
    spd = "?" if speed is None else str(speed)
    if speed is not None and sample.last_valid < sample.captured:
        spd += "~"
    lane = "?" if sample.lane is None else f"{sample.lane:+.2f}"
    if sample.taxi_state:
        hp = "?" if sample.health is None else f"{sample.health:.0%}"
        fuel = "?" if sample.fuel is None else f"{sample.fuel:.0%}"
        gps = "?" if sample.gps_angle is None else f"{sample.gps_angle:+.2f}"
        print(f"state={sample.taxi_state} spd={spd} tgt={sample.target:.0f} hp={hp} fuel={fuel} "
              f"gps={gps} lane={lane} ctrl={sample.backend} reason={reason}", flush=True)
        return
    held = "+".join(k.upper() for k in ("w", "a", "s", "d") if k in keys)
    da = "?" if sample.da_ratio is None else f"{sample.da_ratio:.0%}"
    print(f"spd={spd} tgt={sample.target:.1f} lane={lane} da={da} keys={held or 'RELEASED'} reason={reason}",
          flush=True)


def cancelled_input_mission(mission, snapshot, action, now):
    """Cancel effects, never refund the budget of already sent camera input."""
    if action in MOUSE_TURNS:
        mission.invalidate()
        mission.camera_observation_gap(now)
        return mission
    mission = snapshot
    if mission.state == State.TAKE_ORDER:
        mission.phase_to("open", now)
    mission.invalidate()
    return mission


def main(argv=None):
    parser = argparse.ArgumentParser(description="GTA screen driving assistant")
    parser.add_argument("--mode", choices=("taxi", "lane"), help="Default: taxi (lane with --route)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--paid-goal", type=int, default=0, help="Pause after this many confirmed payments and returns to vehicle")
    parser.add_argument("--route-only", action="store_true", help="Stop at the current delivery destination; no exit or loading actions")
    parser.add_argument("--tick-log", type=Path, default=Path("logs/ticks.jsonl"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--ai-preview", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1]/"models")
    parser.add_argument("--region", type=rectangle, help="Desktop left,top,width,height")
    parser.add_argument("--speed-roi", type=rectangle, help="HUD x,y,width,height inside captured frame")
    parser.add_argument("--target-speed", type=float)
    parser.add_argument("--fov", type=float, default=75., help="Horizontal camera FOV in degrees")
    parser.add_argument("--route", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    taxi = (args.mode or ("lane" if args.route else "taxi")) == "taxi"
    if taxi and args.route:
        parser.error("--route is for --mode lane; taxi reads live GPS")
    if args.target_speed is None:
        args.target_speed = cfg["driving"]["max_speed"] if taxi else 45.
    cfg["driving"]["max_speed"] = args.target_speed
    preview = args.ai_preview or args.video is not None
    if not 0 < args.fov < 180 or not 0 <= args.target_speed <= 500:
        parser.error("Check --fov and --target-speed")
    hud = Speedometer(args.speed_roi)
    hud.warm_up()
    speeds = SpeedHistory()
    lane_missing_since = None
    print("Warming ONNX models before enabling input...",flush=True)
    ai = Perception(args.models, args.cpu, args.fov,
                    surface=taxi and cfg["perception"]["surface_refinement"], warmup=True)
    route, roi = RouteFollower.load(args.route) if args.route else (None, None)
    if taxi:
        ai.camera_mode = cfg["camera"]["mode"]
        ai.auto_align = cfg["camera"]["auto_align"]
        ai.require_taillights = cfg["camera"]["require_taillights"]
        ai.axial_profile = cfg["camera"]["axial_profile"]
        ai.axial_tolerance = cfg["camera"]["axial_tolerance"]
        ai.axial_release_tolerance = cfg["camera"]["axial_release_tolerance"]
        ai.max_body_aspect = cfg["camera"]["max_body_aspect"]
        ai.ego_mask = tuple(cfg["camera"]["ego_mask_xyxy"])
        taxi_hud = HUDPerception(cfg)
        vitals = VitalFilter()
        vitals_epoch = None
        mission = TaxiFSM(cfg)
        mission.route_only = args.route_only
        receipts = ScreenReceipts.from_config(cfg, hud.ocr)
        landmarks = DeliveryLandmarks()
        planner = TaxiPlanner(cfg)
        mission_time = 0.
        previous_time = previous_epoch = None
        unknown_since = None
        saved_unknown = False
    with ExitStack() as stack:
        capture = stack.enter_context(VideoFileCapture(args.video) if args.video else LiveScreenCapture(args.region))
        frame_id = 0
        manual = None
        previous_view = None
        scene_capture_time = None
        camera_history = deque(maxlen=32)
        if preview:
            control = None
            if taxi:
                trace = stack.enter_context(TickLog(args.tick_log, **cfg['telemetry']))
            window = "GTA AI preview"
            create_preview_window(window)
            cv2.resizeWindow(window, 800, 450)
            cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
            stack.callback(cv2.destroyAllWindows)
        else:
            trace = stack.enter_context(TickLog(args.tick_log, **cfg['telemetry']))
            control = stack.enter_context(Control(
                report_control, prefer_gamepad=taxi and cfg["controls"]["backend"] == "analog",
                require_gamepad=taxi and cfg["controls"]["backend"] == "analog",
                analog_settings=cfg["controls"],
                window=GameWindow(cfg['supervision']['game_executables']),
                progress=ProgressWatchdog(cfg['supervision']) if taxi else None))
            control.trace = trace
            from .manual_input import ManualInputMonitor, handle_manual_override
            worker = None
            def report_manual(row):
                handle_manual_override(control, worker, row)
                trace.record("manual_input", frame_id=frame_id, **row)
                detail = row.get("key", "mouse")
                print(f"MANUAL {detail} {row['action']} count={row.get('count', 1)}", flush=True)
            manual = stack.enter_context(ManualInputMonitor(control.window.focused, report_manual))
            if taxi:
                worker = InputWorker(control, cfg)
                stack.callback(worker.close)
                pending = None
                origin = capture.region["left"], capture.region["top"]
            print("PAUSED. Pause/Break toggles driving. F9 (also Alt+F9) stops after activation; F10 always stops.", flush=True)
        while control is None or not control.done.is_set():
            if manual is not None:
                manual.poll()
            captured = monotonic()
            frame = capture.read()
            if frame is None:
                break
            frame_id += 1
            if not preview and control.active and not control.emergency and (not taxi or (pending is None and (mission.state == State.CALIBRATE or mission.on_delivery_leg or mission.phase == "UTURN"))):
                h, w = frame.shape[:2]
                view = cv2.resize(frame[h//3:3*h//4, w//5:4*w//5], (96, 48))
                if previous_view is not None and cv2.norm(view, previous_view, cv2.NORM_INF) == 0:
                    # Do not renew a lease using duplicate scene pixels.
                    continue
                previous_view = view
            hud.roi = args.speed_roi or pixels(cfg["speed_roi"], frame.shape)
            raw_speed = reading = hud.read(frame)
            hud_anchor = vehicle_hud_visible(frame) if taxi else None
            if taxi and not hud_anchor:
                reading = None
            speed = speeds.update(reading, captured)
            if speeds.last_valid != captured:
                reading = None
            if control is not None:
                control.observe_speed(reading, captured)
            if control and control.emergency:
                if taxi:
                    mission.stopped = True
                    mission.control_ready = False
                    worker.cancelled.set()
                control.submit(Sample(captured, speed, speeds.last_valid, 0, 0, None, "emergency"))
                continue
            ai.allow_rear_tracking = bool(taxi and control is not None and control.active
                                          and control.epoch == previous_epoch
                                          and (mission.control_ready or mission.camera_pitch_active))
            scene = ai.analyze(frame)
            if taxi and control is not None and control.active:
                camera_history.append((frame.copy(),dict(frame_id=frame_id,captured_s=captured,
                    camera_issue=scene.camera_issue,camera_raw_issue=scene.camera_raw_issue,
                    camera_axis_error=scene.camera_axis_error, camera_axis_source=scene.camera_axis_source, camera_box_corrected=scene.camera_box_corrected, view_roof=scene.view_roof,rear_lamps_confirmed=scene.rear_lamps_confirmed,
                    camera_body_aspect=scene.camera_body_aspect,
                    rear_view_tracked=scene.rear_view_tracked,rear_tracking_inliers=scene.rear_tracking_inliers,
                    rear_orientation_held=scene.rear_orientation_held, lane_geometry_held=scene.lane_geometry_held,
                    rear_orientation_verified=scene.rear_orientation_verified, camera_axis_locked=scene.camera_axis_locked,
                    tracking_enabled=ai.allow_rear_tracking,speed=reading)))
            else:
                camera_history.clear()
            flow_dt = captured-scene_capture_time if scene_capture_time is not None else 0.
            flow_per_s = (scene.visual_motion/flow_dt if scene.visual_motion is not None and 0 < flow_dt <= .6 else None)
            scene_capture_time = captured
            model_time = monotonic()
            if taxi:
                raw_hud = taxi_hud.read(frame, scene.objects, vehicle_hud=reading is not None,
                                            find_pumps=mission.state == State.REFUEL or preview,
                                            find_dialog=True)
                hud_time = capture.cap.get(cv2.CAP_PROP_POS_MSEC)/1000 if args.video else captured
                if control is not None and control.active and control.epoch != vitals_epoch:
                    vitals = VitalFilter()
                    vitals_epoch = control.epoch
                if mission.foot_active:
                    vitals = VitalFilter()
                    instruments = replace(raw_hud, health=None, fuel=None)
                else:
                    instruments = vitals.update(raw_hud, hud_time, service=mission.vital_service)
            track_route = route is not None and (preview or control.active)
            match = route.update(crop(frame, roi), reading) if track_route else None
            if preview:
                status = [f"speed {speed if speed is not None else '?'} km/h"]
                if taxi:
                    view_time = capture.cap.get(cv2.CAP_PROP_POS_MSEC)/1000 if args.video else captured
                    guard = mission.camera_guard(scene.camera_issue, view_time,
                                                 scene.lane.lane_offset if scene.lane else None,
                                                 scene.camera_near_axis, body_aspect=scene.camera_body_aspect)
                    if guard:
                        status.append(guard.motion)
                        sample = Sample(captured, speed, speeds.last_valid, 0, 0, None, guard.motion,
                                        frame_id=frame_id, model_time=model_time)
                        trace.emit(sample, "desired", adapter="dry-run", action=guard.action, applied=[],
                                   camera_misaligned=scene.camera_misaligned, camera_phase=mission.camera_phase,
                                   attempt=mission.camera_attempts, cycle_view=mission.cycle_view_now)
                    for label, value in (("hp", instruments.health), ("fuel", instruments.fuel)):
                        status.append(f"{label} {value:.0%}" if value is not None else f"{label} ?")
                    gps = instruments.nav.gps_angle
                    status.append(f"gps {gps:+.2f}" if gps is not None else "gps ?")
                if match:
                    status.append(f"route {match.index}  {match.score:.2f}  arrived={match.arrived}")
                out = overlay(frame, scene, "   ".join(status))
                if taxi:
                    for name, color, thickness in (
                        ("minimap_roi", (255,200,40), 1), ("speed_roi", (255,200,40), 1),
                        ("fuel_bar_roi", (0,255,255), 2), ("health_bar_roi", (255,255,255), 2),
                    ):
                        x,y,w,h = hud.roi if name == "speed_roi" else pixels(cfg[name], frame.shape)
                        cv2.rectangle(out, (x,y), (x+w-1,y+h-1), color, thickness)
                    for pump in instruments.pumps:
                        point = round(pump.x*frame.shape[1]), round(pump.y*frame.shape[0])
                        cv2.circle(out, point, 7, (0,0,255) if pump.occupied else (255,255,0), 2)
                cv2.imshow(window, out)
                if cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            elif taxi:
                worker.observe_chat(chat_input_visible(frame), captured)
                turning = pending is not None and pending[0] in MOUSE_TURNS
                completed = worker.poll()
                if completed is not None:
                    action, snapshot, issued, epoch = pending
                    pending = None
                    trace.emit(issued, "input_applied" if completed else "input_cancelled", action=action,
                               camera_search_units=worker.camera_units, camera_search_seconds=worker.camera_seconds,
                               camera_search_exhausted=worker.camera_exhausted.is_set())
                    if completed and turning and worker.camera_exhausted.is_set():
                        mission.pause("camera_misaligned")
                        control.pause(mission.pause_reason, epoch)
                        continue
                    if not completed and action in ("exit_enter", "engine"):
                        mission.pause("engine_input_uncertain" if action == "engine" else "vehicle_input_uncertain")
                        control.pause(mission.pause_reason, epoch)
                    elif not completed:
                        mission = cancelled_input_mission(mission, snapshot, action, mission_time)
                        planner.reset()
                    if epoch != control.epoch:
                        mission.reset_camera()
                if not control.active or captured < control.epoch:
                    if control.pause_reason:
                        worker.cancelled.set()
                        mission.pause(control.pause_reason)
                    previous_time = None
                    planner.reset()
                    continue
                if control.epoch != previous_epoch:
                    mission.resume()
                    mission.invalidate()
                    mission.begin_camera_check()
                    previous_time = None
                    planner.reset()
                previous_epoch = control.epoch
                if previous_time is not None:
                    if pending is None and completed is None:
                        mission_time += captured-previous_time
                    if captured-previous_time > .6:
                        mission.invalidate()
                        worker.cancelled.set()
                        mission.camera_observation_gap(mission_time)
                previous_time = captured
                if monotonic()-captured <= .6:
                    issue = mission.vital_issue(instruments, captured, reading)
                    if issue:
                        worker.cancelled.set()
                        mission.pause(issue)
                        control.pause(issue, previous_epoch)
                        continue
                event = None
                if receipts and monotonic()-captured <= .6:
                    event = receipts.read(frame, mission, captured, stopped=reading is not None and reading <= 1)
                    if event:
                        event = replace(event, observed=mission_time-(captured-event.observed))
                    if mission.state in (State.DRIVE_TO_PICKUP, State.PICKUP, State.DRIVE_TO_DROPOFF):
                        leg = "recipient" if mission.state == State.DRIVE_TO_DROPOFF else "sender"
                        instruments = replace(instruments, destination=receipts.hud.destination(frame, leg))
                        instruments = replace(instruments, foot=landmarks.read(frame, scene, replace(raw_hud, destination=instruments.destination), reading, mission))
                if monotonic()-captured > .6:
                    worker.cancelled.set()
                    mission.invalidate()
                    mission.camera_observation_gap(mission_time)
                    sample = Sample(captured, speed, speeds.last_valid, 0, 0, None, "frame_timeout",
                                    frame_id=frame_id, model_time=model_time)
                    trace.emit(sample, "desired", reason="frame_timeout", target=0, steer=0,
                               raw_speed=raw_speed, vehicle_hud_visible=hud_anchor,
                               state=mission.state.value, phase=mission.phase, control_ready=False, ready_frames=0,
                               hp=instruments.health, fuel=instruments.fuel, raw_hp=raw_hud.health, raw_fuel=raw_hud.fuel,
                               ego_mask_xyxy=ai.ego_mask, calibrate_blockers=["frame_timeout"],
                               corridor={"state": "UNKNOWN", "reason": "stale", "candidates": []},
                               speed=speed, estimated=reading is None, nav=vars(instruments.nav))
                    control.submit(sample)
                    continue
                worker.valid_until = captured + .6
                if pending is not None and pending[0] == "engine" and reading != 0:
                    worker.cancelled.set()
                if pending is not None and not turning and pending[0] != "close_chat" and ((ai.auto_align and scene.camera_issue and not mission.order_menu_active and pending[0] != "engine") or
                        (mission.state == State.TAKE_ORDER and not mission.stationary_hud(instruments, reading))):
                    worker.cancelled.set()
                    mission.invalidate()
                if mission.on_delivery_leg and speed is None:
                    mission.invalidate()
                before = copy(mission)
                if turning and pending is not None:
                    aligned_view = scene.camera_issue is None
                    if pending[0].startswith("camera_pitch_"):
                        aligned_view = aligned_view and scene.camera_body_aspect is not None and scene.camera_body_aspect <= cfg["camera"]["pitch_target_aspect"]
                    if scene.camera_near_axis:
                        worker.slow_turn.set()
                    else:
                        worker.slow_turn.clear()
                    if aligned_view:
                        worker.end_turn.set()
                    elif pending[0] in ("camera_coarse", "camera_fine") and scene.camera_issue in ("rear_axis_left", "rear_axis_right", "rear_axis_unconfirmed", "camera_pitch_low"):
                        worker.end_turn.set()
                    elif not cfg["camera"]["continuous_search"] and pending[0] == "camera_coarse" and scene.camera_near_axis:
                        worker.end_turn.set()
                    if reading != 0 or instruments.dialog_open:
                        worker.cancelled.set()
                    if aligned_view:
                        mission.camera_good_frames = min(2, mission.camera_good_frames+1)
                    else:
                        mission.camera_good_frames = 0
                if pending is not None or (completed is not None and not turning):
                    intent = Intent("input_pending")
                else:
                    fsm_speed = reading if reading is None or mission.state in (State.CALIBRATE, State.TAKE_ORDER) else speed
                    intent = mission.update(instruments, fsm_speed, mission_time,
                                            on_road=planner.on_road(scene, joining=mission.phase == "JOIN_ROAD"),
                                            event=event, camera_issue=scene.camera_issue, near_axis=scene.camera_near_axis,
                                            camera_body_aspect=scene.camera_body_aspect,
                                            vital_time=captured, input_ready=control.input_allowed(previous_epoch) and control.throttle_released(),
                                            lane_offset=scene.lane.lane_offset if scene.lane else None,
                                            accepted=receipts is not None and receipts.accepted(mission.order_id+1, captured))
                red = any(obj.name == "traffic light" and obj.distance <= cfg["driving"]["lookahead_m"]
                          and red_signal(frame, obj.box) for obj in scene.objects)
                motion = planner.decide(scene, instruments, intent, speed, captured, red,
                                        recovery_enabled=mission.on_delivery_leg or mission.phase == "UTURN", speed_estimated=reading is None,
                                        throttle_applied=control.consume_throttle())
                if args.paid_goal and mission.state == State.COMPLETE and mission.paid_orders >= args.paid_goal:
                    mission.pause("paid_goal_reached")
                if mission.foot_active:
                    motion = replace(motion, target=0, steer=0, reason="foot_interaction", action=None)
                if motion.reason in ("stuck_unrecoverable", "junction_turn_timeout") or mission.state == State.PAUSED:
                    worker.cancelled.set()
                    mission.pause(motion.reason)
                    control.pause(mission.pause_reason, previous_epoch)
                    camera_context = None
                    if mission.pause_reason in ("camera_misaligned","camera_axis_unconfirmed"):
                        camera_context = save_camera_context(args.tick_log.parent/"last-camera-pause",camera_history,mission.pause_reason)
                    diagnostic = args.tick_log.parent / f"pause-{int(captured*1000)}-{frame_id}.jpg"
                    saved = cv2.imwrite(str(diagnostic), frame)
                    trace.emit(Sample(captured, speed, speeds.last_valid, 0, 0, None, mission.pause_reason,
                                      frame_id=frame_id, model_time=model_time), "mission_paused",
                               reason=mission.pause_reason, order_id=mission.order_id,
                               previous_state=before.state.value, previous_phase=before.phase, paid_orders=mission.paid_orders,
                               receipt=vars(event) if event else None, diagnostic_frame=str(diagnostic) if saved else None,
                               camera_context=camera_context,
                               destination=vars(instruments.destination) if instruments.destination else None)
                    continue
                if motion.reason != "no_confirmed_exit" or before.order_id != mission.order_id:
                    unknown_since, saved_unknown = None, False
                elif unknown_since is None:
                    unknown_since = captured
                elif not saved_unknown and captured-unknown_since >= 2.:
                    # Keep one full-resolution example, even if focus is lost
                    # later. Never capture the newly focused application.
                    if control.input_allowed(previous_epoch):
                        diagnostic = args.tick_log.parent / "last-no-confirmed-exit.jpg"
                        saved_unknown = cv2.imwrite(str(diagnostic), frame)
                        if saved_unknown:
                            trace.emit(Sample(captured, speed, speeds.last_valid, 0, 0, None, motion.reason,
                                              frame_id=frame_id, model_time=model_time), "corridor_snapshot",
                                       diagnostic_frame=str(diagnostic), order_id=mission.order_id,
                                       phase=mission.phase, corridor=planner.diagnostics)
                stage = {State.DRIVE_TO_PICKUP: 1, State.PICKUP: 2,
                         State.DRIVE_TO_DROPOFF: 3, State.COMPLETE: 4}.get(mission.state, 0)
                following_route = mission.on_delivery_leg or (mission.state == State.REFUEL and mission.phase in ('navigate', 'queue'))
                moving = (following_route and reading is not None and reading >= 3
                          and flow_per_s is not None and flow_per_s >= cfg["driving"]["recovery_flow_px_per_s"]
                          and not scene.camera_misaligned)
                destination = instruments.destination
                expected_leg = "recipient" if mission.state == State.DRIVE_TO_DROPOFF else "sender"
                progress_metres = (destination.metres if destination is not None and destination.leg == expected_leg else None)
                control.observe_progress(previous_epoch, captured, mission.order_id, stage, moving,
                                         instruments.nav.route_bits, progress_metres)
                if motion.reason != "lane_lost":
                    lane_missing_since = None
                elif lane_missing_since is None:
                    lane_missing_since = captured
                sample = Sample(captured, speed, speeds.last_valid, motion.target, motion.steer,
                                      scene.lane.lane_offset if scene.lane else None, motion.reason,
                                      lane_missing_since, taxi_state=mission.state.value,
                                      health=instruments.health, fuel=instruments.fuel,
                                      gps_angle=instruments.nav.gps_angle,
                                      backend=getattr(control.gamepad, "backend", "vgamepad") if control.gamepad else "SendInput",
                                      stall_recovery=motion.stall_recovery, rear_confirmed=motion.rear_confirmed, reverse_until=motion.reverse_until, reverse_limit=cfg["driving"]["reverse_limit"],
                                      frame_id=frame_id, model_time=model_time)
                trace.emit(sample, "desired", speed=speed, speed_source="rapidocr" if reading is not None else
                           ("held" if speed is not None else "unknown"), estimated=reading is None,
                           raw_speed=raw_speed, vehicle_hud_visible=hud_anchor,
                           nav=vars(instruments.nav), corridor=planner.diagnostics, state=mission.state.value,
                           phase=mission.phase, target=motion.target, steer=motion.steer, reason=motion.reason,
                           manual_input=manual.snapshot() if manual is not None else None,
                           camera_mode=ai.camera_mode, control_ready=mission.control_ready,
                           ego_mask_xyxy=ai.ego_mask, raw_hp=raw_hud.health, raw_fuel=raw_hud.fuel,
                           calibrate_blockers=(["input_pending"] if intent.motion == "input_pending" else
                                               mission.calibrate_blockers) if mission.state == State.CALIBRATE else [],
                           ready_frames=mission.ready_frames, hp=instruments.health, fuel=instruments.fuel,
                           lane=sample.lane, ego_box=scene.ego_box, ego_tracked=scene.ego_tracked,
                           camera_good_frames=mission.camera_good_frames, camera_near_axis=scene.camera_near_axis,
                           camera_axis_error=scene.camera_axis_error, camera_axis_source=scene.camera_axis_source, camera_box_corrected=scene.camera_box_corrected, view_roof=scene.view_roof,
                           camera_body_aspect=scene.camera_body_aspect, camera_pitch_attempts=mission.camera_pitch_attempts,
                           camera_pitch_active=mission.camera_pitch_active,
                           route_path=instruments.nav.route_path[::max(1,len(instruments.nav.route_path)//16)],
                           visual_motion_per_s=flow_per_s, route_only=mission.route_only,
                           refined_road_ratio=scene.refined_road_ratio,
                           rear_lamps_confirmed=scene.rear_lamps_confirmed,
                           camera_loss_frames=mission.camera_loss_frames,
                           rear_lights_missing_s=(None if mission.rear_lights_missing_since is None else
                                                  max(0., mission_time-mission.rear_lights_missing_since)),
                           camera_search_units=worker.camera_units, camera_search_seconds=worker.camera_seconds,
                           dialog_open=instruments.dialog_open, menu_kind=instruments.menu_kind,
                           personal_work=instruments.personal_work, order_menu_active=mission.order_menu_active,
                           engine_running=instruments.engine_running, engine_start_pending=mission.engine_wait is not None,
                           camera_misaligned=scene.camera_misaligned, camera_issue=scene.camera_issue,
                           camera_raw_issue=scene.camera_raw_issue, rear_view_tracked=scene.rear_view_tracked,
                           rear_tracking_inliers=scene.rear_tracking_inliers,
                           rear_orientation_held=scene.rear_orientation_held, lane_geometry_held=scene.lane_geometry_held,
                           rear_orientation_verified=scene.rear_orientation_verified, camera_axis_locked=scene.camera_axis_locked,
                           camera_phase=mission.camera_phase, attempt=mission.camera_attempts, cycle_view=mission.cycle_view_now,
                           visual_motion=scene.visual_motion, order_id=mission.order_id, paid_orders=mission.paid_orders,
                           action=motion.action or intent.action, previous_state=before.state.value,
                           previous_phase=before.phase, expected=mission.expected_observation,
                           transition_reason=mission.transition_reason(before.state, before.phase, event, intent),
                           receipt=vars(event) if event else None,
                           receipt_age_s=mission_time-event.observed if event else None,
                           observations_age_ms=1000*(monotonic()-captured), foot=vars(instruments.foot),
                           destination=vars(instruments.destination) if instruments.destination else None)
                control.submit(sample)
                action = motion.action or intent.action
                if pending is None and mission.state == State.CALIBRATE and worker.chat_open.is_set():
                    action = "close_chat"
                if action:
                    if action == "close_menu" and not instruments.dialog_open:
                        continue
                    if action in MOUSE_TURNS:
                        if mission.camera_attempts == 1:
                            worker.reset_camera_search()
                        # Bounded, overwritten slots preserve rejected views for
                        # diagnosis even when NVIDIA recording is not running.
                        folder = args.tick_log.parent / "camera-align"
                        folder.mkdir(parents=True, exist_ok=True)
                        diagnostic = folder / f"attempt-{mission.camera_attempts:02d}.jpg"
                        cv2.imwrite(str(diagnostic), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        print(f"CAMERA_ALIGN {mission.camera_attempts}/{cfg['camera']['max_attempts']} "
                              f"action={action} issue={scene.camera_issue} "
                              f"near_axis={scene.camera_near_axis} frame={diagnostic}", flush=True)
                    if monotonic()-captured > .6:
                        mission = before
                        mission.invalidate()
                        mission.camera_observation_gap(mission_time)
                        trace.emit(sample, "input_skipped", action=action, reason="frame_timeout")
                        continue
                    worker.start(action, frame, origin, previous_epoch)
                    pending = action, before, sample, previous_epoch
            else:
                if scene.lane is not None or not control.active:
                    lane_missing_since = None
                elif lane_missing_since is None:
                    lane_missing_since = captured
                target, steering, reason = plan(scene, args.target_speed, match, speed, frame)
                if route is not None and match is None:
                    target, reason = 0., "route_lost"
                control.submit(Sample(captured, speed, speeds.last_valid, target, steering,
                                      scene.lane.lane_offset if scene.lane else None, reason,
                                      lane_missing_since,
                                      da_ratio=cv2.countNonZero(scene.drivable_area) / scene.drivable_area.size))
                if match and match.arrived and reading == 0 and control.active:
                    print("arrived=True", flush=True)
                    break
