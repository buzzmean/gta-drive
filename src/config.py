import json
from pathlib import Path

DEFAULT_EGO_MASK = (.37, .42, .65, .84)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.json"


def pixels(roi, shape):
    h, w = shape[:2]
    x, y, width, height = roi
    left, top = int(x*w), int(y*h)
    return left, top, max(1, round((x+width)*w)-left), max(1, round((y+height)*h)-top)


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8-sig") as file:
        config = json.load(file)
    controls = config.setdefault("controls", {})
    controls.setdefault("backend", "keyboard_smooth")
    if controls["backend"] not in ("analog", "keyboard", "keyboard_smooth"):
        raise ValueError("controls.backend must be analog, keyboard or keyboard_smooth")
    for key, default in (("throttle_rise_per_s", .6), ("throttle_fall_per_s", 2.),
                         ("brake_rise_per_s", 2.), ("steering_rate_per_s", 1.2)):
        value = controls.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not .05 <= value <= 10:
            raise ValueError(f"Invalid controls.{key}")
    # Normalize file coordinates once. Existing profiles used xywh.
    fmt = config.pop("roi_format", "xywh")
    if fmt not in ("xyxy", "xywh"):
        raise ValueError(f"Unknown ROI format: {fmt}")
    for section, key in [(config,k) for k in ("minimap_roi", "health_bar_roi", "fuel_bar_roi", "speed_roi")] + [(config["hud"],"pump_roi")]:
        roi = section[key]
        if fmt == "xyxy":
            x, y, right, bottom = roi
            section[key] = roi = [x, y, right-x, bottom-y]
        x, y, width, height = roi
        if not (0 <= x < x+width <= 1 and 0 <= y < y+height <= 1):
            raise ValueError(f"Invalid normalized ROI: {roi}")
    for x, y in [*config["ui_clicks"].values(), config["hud"]["map_center"]]:
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Invalid normalized point")
    refuel = config.setdefault("refuel", {})
    if not isinstance(refuel, dict) or type(refuel.setdefault("enabled", False)) is not bool:
        raise ValueError("refuel.enabled must be a boolean")
    safety = config.setdefault("supervision", {})
    for key, default in (("fuel_low_after_order", .12), ("fuel_critical", .05), ("hp_critical", .30),
                         ("damage_drop", .25), ("damage_window_s", 2.), ("no_progress_s", 120.),
                         ("critical_failures", 5), ("game_executables", ["gta_sa.exe", "amazing.exe", "amazing_game.exe"])):
        safety.setdefault(key, default)
    safety.setdefault("vital_frames", 5)
    if not (type(safety["vital_frames"]) is int and safety["vital_frames"] >= 1 and 0 < safety["fuel_critical"] < safety["fuel_low_after_order"] <= 1
            and 0 < safety["hp_critical"] <= 1 and 0 < safety["damage_drop"] <= 1
            and safety["damage_window_s"] > 0 and safety["no_progress_s"] > 0
            and type(safety["critical_failures"]) is int and safety["critical_failures"] > 0
            and isinstance(safety["game_executables"], list) and safety["game_executables"]
            and all(isinstance(s, str) and s.lower().endswith(".exe") for s in safety["game_executables"])):
        raise ValueError("Invalid supervision settings")
    log = config.setdefault("telemetry", {})
    log.setdefault("max_bytes", 30*1024*1024)
    log.setdefault("backups", 4)
    if not (type(log["max_bytes"]) is int and log["max_bytes"] >= 256
            and type(log["backups"]) is int and 1 <= log["backups"] <= 20):
        raise ValueError("Invalid log rotation settings")
    preflight = config.setdefault("preflight", {"frames": 3, "max_gap": .6, "min_hp": .30, "min_fuel": .15})
    if not (type(preflight["frames"]) is int and preflight["frames"] >= 3
            and 0 < preflight["max_gap"] <= .6
            and all(0 <= preflight[k] < 1 for k in ("min_hp", "min_fuel"))):
        raise ValueError("Invalid preflight settings")
    camera = config.setdefault("camera", {})
    perception = config.setdefault("perception", {})
    if type(perception.setdefault("surface_refinement", True)) is not bool:
        raise ValueError("perception.surface_refinement must be boolean")
    camera.setdefault("mode", "third_person")
    camera.setdefault("auto_align", True)
    camera.setdefault("require_taillights", True)
    camera.setdefault("strict_corridor", False)
    camera.setdefault("axial_profile", "dark_body")
    camera.setdefault("axial_tolerance", .025)
    camera.setdefault("axial_release_tolerance", max(.035,camera["axial_tolerance"]))
    camera.setdefault("max_body_aspect", 1.65)
    camera.setdefault("pitch_target_aspect", 1.40)
    camera.setdefault("pitch_dy", 80)
    camera.setdefault("pitch_attempts", 6)
    if (not 1.3 <= camera["max_body_aspect"] <= 2.
            or not 1.1 <= camera["pitch_target_aspect"] < camera["max_body_aspect"]
            or type(camera["pitch_dy"]) is not int or not 20 <= camera["pitch_dy"] <= 150
            or type(camera["pitch_attempts"]) is not int or not 1 <= camera["pitch_attempts"] <= 8):
        raise ValueError("Invalid camera pitch limits")
    if (camera["axial_profile"] not in (None, "dark_body") or not .01 <= camera["axial_tolerance"] <= .04
            or not camera["axial_tolerance"] <= camera["axial_release_tolerance"] <= .05):
        raise ValueError("Invalid camera axial profile")
    camera.setdefault("continuous_search", True)
    camera.setdefault("search_timeout_seconds", 20.)
    if any(type(camera[key]) is not bool for key in ("auto_align", "require_taillights", "strict_corridor", "continuous_search")):
        raise ValueError("Camera switches must be booleans")
    left, top, right, bottom = camera.setdefault("ego_mask_xyxy", DEFAULT_EGO_MASK)
    if not (0 < left < .5 < right < 1 and .36 <= top < bottom <= 1):
        raise ValueError("Invalid camera ego_mask_xyxy")
    camera.setdefault("coarse_dx", 480)
    camera.setdefault("fine_dx", 135)
    camera.setdefault("max_attempts", 24 if camera["mode"] == "third_person" else 5)
    camera.setdefault("settle_seconds", .5)
    camera.setdefault("rear_lights_timeout_seconds", .8)
    camera.setdefault("search_pause_seconds", .10)
    camera.setdefault("mouse_step_units", 12)
    camera.setdefault("mouse_step_interval", .008)
    if not (camera["mode"] in ("hood", "third_person")
            and type(camera["max_attempts"]) is int and 1 <= camera["max_attempts"] <= 32
            and all(type(camera[k]) is int for k in ("fine_dx", "coarse_dx"))
            and 0 < camera["fine_dx"] < camera["coarse_dx"] <= 1000
            and .3 <= camera["settle_seconds"] <= 2
            and .3 <= camera["rear_lights_timeout_seconds"] <= 1.5
            and 1 <= camera["search_timeout_seconds"] <= 30
            and .05 <= camera["search_pause_seconds"] <= .5
            and type(camera["mouse_step_units"]) is int and 1 <= camera["mouse_step_units"] <= 30
            and .004 <= camera["mouse_step_interval"] <= .05):
        raise ValueError("Invalid camera alignment settings")
    d = config["driving"]
    turn_speed=d.setdefault("junction_turn_speed",10.)
    turn_timeout=d.setdefault("junction_turn_timeout_s",8.)
    if not 5 <= turn_speed <= 12 or not 3 <= turn_timeout <= 15:
        raise ValueError("Invalid junction turn settings")
    junction_speed = d.setdefault("junction_speed", 12.)
    junction_hold = d.setdefault("junction_hold_s", 5.)
    if (isinstance(junction_speed,bool) or not isinstance(junction_speed,(int,float)) or not 1 <= junction_speed <= 20
            or isinstance(junction_hold,bool) or not isinstance(junction_hold,(int,float)) or not .5 <= junction_hold <= 10):
        raise ValueError("Invalid driving junction limits")
    delay = d.setdefault("unknown_exit_recovery_s", 3.)
    if isinstance(delay, bool) or not isinstance(delay, (int,float)) or not 1 <= delay <= 10:
        raise ValueError("Invalid driving.unknown_exit_recovery_s")
    flow = d.setdefault("recovery_flow_px_per_s", 1.)
    if isinstance(flow, bool) or not isinstance(flow, (int,float)) or not .1 <= flow <= 30:
        raise ValueError("Invalid driving.recovery_flow_px_per_s")
    value = d.setdefault("recovery_progress_m", 4.)
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not 2 <= value <= 30:
        raise ValueError("Invalid driving.recovery_progress_m")
    if not 0 < d.setdefault("parking_access_speed", 12) <= 14:
        raise ValueError("Invalid parking access speed")
    if not (.15 < d.setdefault("edge_return_offset", .35) < 1
            and type(d.setdefault("max_reverse_attempts", 3)) is int and d["max_reverse_attempts"] > 0):
        raise ValueError("Invalid edge return or recovery settings")
    if not (0 < d.setdefault("yard_speed", 16) <= 18 and
            1.2 <= d.setdefault("exit_turn_seconds", 1.4) <= 1.6):
        raise ValueError("Invalid yard speed or exit turn duration")
    if not (0 < d["urgent_fuel"] <= d["fuel_threshold"] < d["full_fuel"] <= 1
            and 0 < d["repair_threshold"] <= 1 and 0 < d["max_speed"] <= 400):
        raise ValueError("Invalid driving thresholds")
    for value in config["timing"].values():
        if not value > 0:
            raise ValueError("Timings must be positive")
    for key, default in (("menu_step_delay", .4), ("empty_order_retry", 2.), ("down_interval", .03)):
        config["timing"].setdefault(key, default)
    hud = config["hud"]
    for key in ("health_arc_span", "fuel_arc_span"):
        span = hud.get(key)
        if span is not None and not (len(span) == 2 and 0 <= span[0] < span[1] <= 1):
            raise ValueError(f"Invalid vertical arc range: {key}")
    if not (0 < hud["arrival_radius"] < hud["near_radius"] <= 1
            and 0 < d["reverse_limit"] < 10 and 0 < d["reverse_seconds"] <= 1.2):
        raise ValueError("Invalid navigation or reverse limits")
    for key in ("health_hsv", "fuel_hsv", "route_hsv", "marker_hsv", "pump_hsv", "order_text_hsv"):
        lo, hi = hud[key]
        if len(lo) != 3 or len(hi) != 3 or not all(0 <= a <= b <= limit for a,b,limit in zip(lo,hi,(179,255,255))):
            raise ValueError(f"Invalid HSV range: {key}")
    width, height = hud["order_text_size"]
    for key in hud["order_rows"]:
        x,y = config["ui_clicks"][key]
        if not (0 <= x-width/2 < x+width/2 <= 1 and 0 <= y-height/2 < y+height/2 <= 1):
            raise ValueError(f"Order row outside frame: {key}")
    return config
