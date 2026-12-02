import argparse
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from time import monotonic

import cv2

from .ai_perception import Perception, create_preview_window, overlay
from .capture import LiveScreenCapture, VideoFileCapture, crop, rectangle
from .control import Control, Sample
from .telemetry import TickLog
from .route_follower import RouteFollower
from .speedometer import SpeedHistory, Speedometer
from .config import DEFAULT_CONFIG, load_config, pixels
from .game_input import GameActions, ActionCancelled
from .hud_perception import HUDPerception
from .order_receipt import ScreenReceipts
from .planner import TaxiPlanner, plan, red_signal
from .taxi_fsm import TaxiFSM, State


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


def main(argv=None):
    parser = argparse.ArgumentParser(description="GTA screen driving assistant")
    parser.add_argument("--mode", choices=("taxi", "lane"), help="Default: taxi (lane with --route)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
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
    speeds = SpeedHistory()
    lane_missing_since = None
    ai = Perception(args.models, args.cpu, args.fov)
    route, roi = RouteFollower.load(args.route) if args.route else (None, None)
    if taxi:
        taxi_hud = HUDPerception(cfg)
        mission = TaxiFSM(cfg)
        receipts = ScreenReceipts(cfg["order_receipts"], hud.ocr) if cfg.get("order_receipts") else None
        planner = TaxiPlanner(cfg)
        mission_time = 0.
        previous_time = previous_epoch = None
    with ExitStack() as stack:
        capture = stack.enter_context(VideoFileCapture(args.video) if args.video else LiveScreenCapture(args.region))
        frame_id = 0
        previous_view = None
        if preview:
            control = None
            window = "GTA AI preview"
            create_preview_window(window)
            cv2.resizeWindow(window, 800, 450)
            cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
            stack.callback(cv2.destroyAllWindows)
        else:
            trace = stack.enter_context(TickLog(args.tick_log))
            control = stack.enter_context(Control(report_control, prefer_gamepad=taxi))
            control.trace = trace
            if taxi:
                actions = GameActions(lambda: control.active and not control.emergency
                                      and control.epoch == previous_epoch, cfg)
                origin = capture.region["left"], capture.region["top"]
            print("PAUSED. F8 toggles driving. F10 brakes until stopped.", flush=True)
        while control is None or not control.done.is_set():
            captured = monotonic()
            frame = capture.read()
            if frame is None:
                break
            frame_id += 1
            if not preview and control.active and not control.emergency and (not taxi or mission.on_delivery_leg or mission.phase == "UTURN"):
                h, w = frame.shape[:2]
                view = cv2.resize(frame[h//3:3*h//4, w//5:4*w//5], (96, 48))
                if previous_view is not None and cv2.norm(view, previous_view, cv2.NORM_INF) == 0:
                    # Do not renew a lease using duplicate scene pixels.
                    continue
                previous_view = view
            hud.roi = args.speed_roi or pixels(cfg["speed_roi"], frame.shape)
            reading = hud.read(frame)
            speed = speeds.update(reading, captured)
            if speeds.last_valid != captured:
                reading = None
            if control is not None:
                control.observe_speed(reading, captured)
            if control and control.emergency:
                if taxi:
                    mission.stopped = True
                control.submit(Sample(captured, speed, speeds.last_valid, 0, 0, None, "emergency"))
                continue
            scene = ai.analyze(frame)
            model_time = monotonic()
            if taxi:
                instruments = taxi_hud.read(frame, scene.objects, vehicle_hud=reading is not None,
                                            find_pumps=mission.state == State.REFUEL or preview,
                                            find_dialog=mission.state == State.TAKE_ORDER and mission.phase in ("confirm", "retry"))
            track_route = route is not None and (preview or control.active)
            match = route.update(crop(frame, roi), reading) if track_route else None
            if preview:
                status = [f"speed {speed if speed is not None else '?'} km/h"]
                if taxi:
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
                if not control.active or captured < control.epoch:
                    previous_time = None
                    planner.reset()
                    continue
                if control.epoch != previous_epoch:
                    previous_time = None
                    planner.reset()
                previous_epoch = control.epoch
                if previous_time is not None:
                    mission_time += captured-previous_time
                previous_time = captured
                blocked = scene.lane is None or any(
                    obj.distance <= cfg["driving"]["stop_distance_m"] and obj.name != "traffic light"
                    for obj in scene.objects)
                if monotonic()-captured > .6:
                    sample = Sample(captured, speed, speeds.last_valid, 0, 0, None, "frame_timeout",
                                    frame_id=frame_id, model_time=model_time)
                    trace.emit(sample, "desired", reason="frame_timeout", target=0, steer=0,
                               state=mission.state.value, phase=mission.phase,
                               corridor={"state": "UNKNOWN", "reason": "stale", "candidates": []},
                               speed=speed, estimated=reading is None, nav=vars(instruments.nav))
                    control.submit(sample)
                    continue
                event = receipts.read(frame, mission, mission_time) if receipts else None
                before = copy(mission)
                intent = mission.update(instruments, reading, mission_time, access_blocked=blocked,
                                        on_road=planner.on_road(scene), event=event,
                                        accepted=not receipts or receipts.accepted(mission.order_id+1))
                red = any(obj.name == "traffic light" and obj.distance <= cfg["driving"]["lookahead_m"]
                          and red_signal(frame, obj.box) for obj in scene.objects)
                motion = planner.decide(scene, instruments, intent, speed, captured, red,
                                        recovery_enabled=mission.on_delivery_leg, speed_estimated=reading is None,
                                        throttle_applied=control.consume_throttle())
                if motion.reason != "lane_lost":
                    lane_missing_since = None
                elif lane_missing_since is None:
                    lane_missing_since = captured
                sample = Sample(captured, speed, speeds.last_valid, motion.target, motion.steer,
                                      scene.lane.lane_offset if scene.lane else None, motion.reason,
                                      lane_missing_since, taxi_state=mission.state.value,
                                      health=instruments.health, fuel=instruments.fuel,
                                      gps_angle=instruments.nav.gps_angle,
                                      backend="vgamepad" if control.gamepad else "SendInput",
                                      reverse_until=motion.reverse_until, reverse_limit=cfg["driving"]["reverse_limit"],
                                      frame_id=frame_id, model_time=model_time)
                trace.emit(sample, "desired", speed=speed, speed_source="rapidocr" if reading is not None else
                           ("held" if speed is not None else "unknown"), estimated=reading is None,
                           nav=vars(instruments.nav), corridor=planner.diagnostics, state=mission.state.value,
                           phase=mission.phase, target=motion.target, steer=motion.steer, reason=motion.reason,
                           visual_motion=scene.visual_motion, order_id=mission.order_id, action=intent.action)
                control.submit(sample)
                action = motion.action or intent.action
                if action:
                    try:
                        if action == "close_menu":
                            latest = capture.read()
                            if latest is None:
                                break
                            check = taxi_hud.read(latest, (), vehicle_hud=False, find_dialog=True)
                            if not check.dialog_open:
                                continue
                        actions.execute(action, frame, origin)
                        trace.emit(sample, "menu_applied", action=action, order_id=mission.order_id)
                        # Start the next menu wait after the last physical key-up.
                        mission.since += monotonic() - captured
                    except ActionCancelled:
                        trace.emit(sample, "menu_cancelled", action=action)
                        mission = before
                        planner.reset()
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


if __name__ == "__main__":
    main()
