from collections import deque
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass, replace
from statistics import median
from math import atan2, pi

import cv2
import numpy as np

from .delivery_hud import Destination
from .delivery_landmarks import FootView
from .config import pixels
from .capture import crop


@lru_cache(maxsize=2)
def hud_template(name):
    return cv2.imread(str(Path(__file__).with_name('assets') / 'delivery' / name), 0)


def chat_input_visible(frame):
    h, w = frame.shape[:2]
    region = frame[:round(h*.38), :round(w*.55)]
    gray = cv2.cvtColor(cv2.resize(region, (1056, 410)), cv2.COLOR_BGR2GRAY)
    score = cv2.matchTemplate(gray, hud_template('chat_controls.png'), cv2.TM_CCOEFF_NORMED).max()
    return bool(score >= .85)


def vehicle_hud_visible(frame):
    h, w = frame.shape[:2]
    region = frame[round(h*.898):round(h*.925), round(w*.902):round(w*.935)]
    gray = cv2.cvtColor(cv2.resize(region, (64, 30)), cv2.COLOR_BGR2GRAY)
    template = hud_template('speed_unit.png')
    score = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max()
    if score >= .65:
        return True
    # The gauge is translucent: passing white road paint changes its low
    # frequency background while the km/h glyphs remain at the same place.
    # Compare local letter structure, rather than lowering the raw threshold.
    def structure(image):
        image = image.astype(np.float32)
        return image-cv2.GaussianBlur(image,(0,0),3.)
    score = cv2.matchTemplate(structure(gray),structure(template),cv2.TM_CCOEFF_NORMED).max()
    return bool(score >= .70)


def engine_running(frame):
    """Read icon colour: True=green, False=grey, None=unreadable.

    Grey alone does not prove a stopped engine; temporal interpretation is
    owned by the FSM (the icon can change while the engine is running).
    """
    if not vehicle_hud_visible(frame):
        return None
    h, w = frame.shape[:2]
    roi = frame[round(h*1000/1080):round(h*1042/1080), round(w*1690/1920):round(w*1748/1920)]
    roi = cv2.resize(roi, (58, 42))
    hue, sat, value = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    green = (hue >= 35) & (hue <= 90) & (sat >= 80) & (value >= 90)
    template = hud_template("engine_icon.png")
    th, tw = template.shape
    best = (0., None)
    locations = set()
    for level in (100, 140, 180):
        grey = (sat <= 70) & (value >= level)
        mask = (green | grey).astype(np.uint8)*255
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED))
        locations.add((x, y))
        support = template > 0
        on = green[y:y+th, x:x+tw][support].mean()
        off = grey[y:y+th, x:x+tw][support].mean()
        state = True if on >= .85 else False if off >= .85 else None
        if score > best[0]:
            best = score, state
    if best[0] >= .70:
        return best[1]
    # White road paint beneath the translucent HUD can obscure the negative
    # template background. Require the actual icon boundary, not grey pixels.
    grey_image = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, _, _, location = cv2.minMaxLoc(cv2.matchTemplate(grey_image, template, cv2.TM_CCOEFF_NORMED))
    locations.add(location)
    support = template > 0
    boundaries = []
    for dy, dx in ((0,1),(0,-1),(1,0),(-1,0)):
        edge = support & ~np.roll(support, (dy,dx), (0,1))
        edge[[0,-1]] = False
        edge[:,[0,-1]] = False
        yy, xx = np.where(edge)
        boundaries.append((yy,xx,dy,dx))
    for x,y in locations:
        patch = grey_image[y:y+th,x:x+tw].astype(np.float32)
        differences = np.concatenate([patch[yy,xx]-patch[yy-dy,xx-dx]
                                      for yy,xx,dy,dx in boundaries])
        if (len(differences) and (differences > 10).mean() >= .70
                and np.median(differences) >= 15):
            on = green[y:y+th,x:x+tw][support].mean()
            off = ((sat <= 70) & (value >= 90))[y:y+th,x:x+tw][support].mean()
            if on >= .85:
                return True
            if off >= .85:
                return False
    return None


def color_mask(image, bounds):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), tuple(bounds[0]), tuple(bounds[1]))


def arc_fraction(image, bounds, span=None):
    rows = color_mask(image, bounds).any(axis=1)
    height = len(rows)
    if span is None:
        active = np.flatnonzero(rows)
        if not active.size:
            return 0.
        # A bottom-up gauge keeps its bottom endpoint even at low fill.
        # Mirror its lower margin for a centered ROI.
        bottom = int(active[-1]) + 1
        if bottom <= height // 2:
            return float(rows.mean())
        top = height - bottom
    else:
        top = min(height - 1, round(span[0] * height))
        bottom = max(top + 1, round(span[1] * height))
    return float(rows[top:bottom].mean())


@dataclass(frozen=True)
class Navigation:
    gps_angle: float | None = None
    curvature: float = 0.
    near_checkpoint: bool = False
    arrived_at_checkpoint: bool = False
    route_bits: int = 0
    has_route_line: bool = False
    line_quality: str = "absent"
    route_path: tuple = ()  # ordered image coordinates, starting near the player


def trace_route(component, center, far_radius):
    """Follow white connectivity from the player, not every ring intersection.

    Radial averaging mixes the outbound line with a later parallel/returning
    part of the same route. A shortest-path tree preserves their ordering.
    Work only inside the local radar neighbourhood; icons remain excluded by
    component selection in MinimapNavigator.
    """
    h, w = component.shape
    y, x = np.nonzero(component)
    if not len(x):
        return ()
    radius = np.hypot((x/w-center[0])*2, (y/h-center[1])*2)
    seed = int(np.argmin(radius))
    start = int(y[seed]), int(x[seed])
    yy, xx = np.indices(component.shape)
    domain = ((component > 0) & (np.hypot((xx/w-center[0])*2,
                                         (yy/h-center[1])*2) <= far_radius+.08))
    if not domain[start]:
        return ()
    previous = {start: None}
    queue = deque([start])
    last = start
    while queue:
        last = row, col = queue.popleft()
        for dy, dx in ((-1,0),(0,-1),(0,1),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)):
            node = row+dy, col+dx
            if (0 <= node[0] < h and 0 <= node[1] < w
                    and domain[node] and node not in previous):
                previous[node] = last
                queue.append(node)
    path = []
    while last is not None:
        path.append((last[1], last[0]))
        last = previous[last]
    return tuple(reversed(path))


class MinimapNavigator:
    def __init__(self, config):
        self.c = config
        self.arrival_frames = 0
        self.behind_angle = None
        self.forward_frames = 0

    def route_bearing(self, angle, has_line):
        if not has_line:
            self.behind_angle = None
            self.forward_frames = 0
            return angle
        if angle is not None and abs(angle) >= .85:
            if self.behind_angle is None:
                self.behind_angle = angle
            self.forward_frames = 0
        elif self.behind_angle is not None:
            self.forward_frames += 1
            if self.forward_frames >= 3:
                self.behind_angle = None
        return self.behind_angle if self.behind_angle is not None else angle

    def analyze(self, minimap):
        c = self.c
        h, w = minimap.shape[:2]
        cx, cy = c["map_center"]
        def polar(x, y):
            dx, dy = (x/w-cx)*2, (cy-y/h)*2
            return np.hypot(dx, dy), np.arctan2(dx, dy)

        def inner_mask(color):
            mask = color_mask(minimap, color)
            mask[:4] = mask[-4:] = 0
            mask[:, :4] = mask[:, -4:] = 0
            return mask

        # Delivery checkpoints can be clipped by the radar border. Both ends
        # of OpenCV's hue range represent red.
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        red = (cv2.inRange(hsv, (0, 160, 150), (10, 255, 255))
               | cv2.inRange(hsv, (170, 160, 150), (179, 255, 255)))
        green = cv2.inRange(hsv, (40, 160, 150), (85, 255, 255))
        delivery_angle = None
        for color in (red, green):
            count, labels, stats, centers = cv2.connectedComponentsWithStats(color)
            candidates = []
            for i in range(1, count):
                _, _, width, height, size = stats[i]
                if (size >= 12 and max(width, height) <= 3 * min(width, height)
                        and size >= .55 * width * height):
                    candidates.append(i)
            if candidates:
                best = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
                delivery_distance, delivery_angle = polar(*centers[best])
                marker_mask = cv2.compare(labels, int(best), cv2.CMP_EQ)
                break
        else:
            marker_mask = inner_mask(c["marker_hsv"])
        markers, _ = cv2.findContours(marker_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        locations = []
        central_marker = False
        large_area = w*h*c.get("arrival_min_area", .0015)
        for contour in markers:
            area = cv2.contourArea(contour)
            if area < w*h*c["marker_min_area"] or area <= 0:
                continue
            x, y, mw, mh = cv2.boundingRect(contour)
            if x <= 4 or y <= 4 or x+mw >= w-4 or y+mh >= h-4:
                continue
            hull = np.zeros((mh, mw), np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(contour) - (x, y), 255)
            filled = cv2.countNonZero(marker_mask[y:y+mh, x:x+mw] & hull)
            if filled < .75 * cv2.countNonZero(hull):
                continue
            m = cv2.moments(contour)
            location = polar(m["m10"]/m["m00"], m["m01"]/m["m00"])
            if area < large_area and location[0] > c["near_radius"]:
                continue
            locations.append(location)
            if area >= large_area:
                radii, _ = polar(contour[:, 0, 0], contour[:, 0, 1])
                central_marker |= bool(np.all(radii <= c["arrival_radius"]))
        distance, marker_angle = min(locations, default=(float("inf"), None))
        if delivery_angle is not None:
            distance, marker_angle = delivery_distance, delivery_angle
        self.arrival_frames = min(3, self.arrival_frames+1) if central_marker else 0
        arrived = self.arrival_frames == 3
        route = inner_mask(c["route_hsv"])
        _, labels, stats, _ = cv2.connectedComponentsWithStats(route)
        y, x = np.nonzero(route)
        route.fill(0)
        angle, curve = marker_angle, 0.
        has_line = False
        quality = "absent"
        path = ()
        if x.size:
            radii, angles = polar(x, y)
            ids = labels[y, x]
            ring = (radii >= c["near_lookahead"]) & (radii <= c["far_lookahead"])
            # A detached player arrow can be the closest white component.
            # Only seed components that actually continue into the lookahead ring.
            widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
            span = np.maximum(2*widths/w, 2*heights/h)
            touches_ring = np.isin(ids, ids[ring])
            length = np.maximum(widths, heights)
            thin = stats[:, cv2.CC_STAT_AREA] <= .35 * length.astype(float)**2
            seeds = np.flatnonzero((radii <= c["route_seed_radius"]) & touches_ring & thin[ids] & (span[ids] >= .18))
            anchored = bool(seeds.size)
            if not seeds.size:
                # From a courtyard the visible route may cross the ring without
                # reaching the arrow. Require a long, thin stroke in that case.
                seeds = np.flatnonzero(ring & (span[ids] >= .30) & thin[ids])
            if seeds.size:
                has_line = True
                quality = "center_connected" if anchored else "ring_only"
                chosen = ids[seeds[np.argmin(radii[seeds])]]
                keep = ids == chosen
                route[y[keep], x[keep]] = 255
                path = trace_route(route, c["map_center"], c["far_lookahead"])
                in_ring = keep & ring
                radii, angles = radii[in_ring], angles[in_ring]
                def bearing(radius):
                    # The first encounter along the route is the next turn;
                    # another stroke crossing this ring may be a block away.
                    if path:
                        px, py = np.asarray(path).T
                        pr, pa = polar(px, py)
                        hits = np.flatnonzero(pr >= radius)
                        if hits.size:
                            k = int(hits[0])
                            band = pa[max(0,k-2):k+3]
                            return atan2(float(np.sin(band).mean()), float(np.cos(band).mean()))
                    delta = np.abs(radii-radius)
                    band = angles[delta <= delta.min()+.04]
                    return atan2(float(np.sin(band).mean()), float(np.cos(band).mean()))
                a, b = bearing(c["near_lookahead"]), bearing(c["far_lookahead"])
                curve = abs((b-a+pi) % (2*pi)-pi) / (pi/2)
                angle = a if radii.min() <= c["near_lookahead"]+.06 else None
        tiles = cv2.resize(route | marker_mask, (16,16), interpolation=cv2.INTER_AREA)
        bits = int.from_bytes(np.packbits(tiles >= c["route_tile_intensity"]).tobytes(), "big")
        steering = None if angle is None else float(np.clip(angle/(pi/2), -1, 1))
        return Navigation(self.route_bearing(steering, has_line), min(1., curve), distance <= c["near_radius"], arrived, bits, has_line, quality, path)


@dataclass(frozen=True)
class Pump:
    x: float
    y: float
    occupied: bool


@dataclass(frozen=True)
class HUD:
    health: float | None
    fuel: float | None
    nav: Navigation
    pumps: tuple = ()
    order_row: str | None = None
    dialog_open: bool = False
    destination: Destination | None = None
    foot: FootView = FootView()
    menu_kind: str | None = None
    personal_work: bool | None = None
    engine_running: bool | None = None


def taxi_menu_observation(frame):
    """Recognize controls before allowing Enter, including personal-work state."""
    image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    def score(name, rect):
        x1, y1, x2, y2 = rect
        return float(cv2.matchTemplate(gray[y1:y2, x1:x2], hud_template(name),
                                       cv2.TM_CCOEFF_NORMED).max())
    if (score('taxi_menu_title.png', (205, 35, 435, 140)) >= .85
            and np.mean(gray[160:270, 260:380] <= 85) >= .65):
        start = score('personal_work_start.png', (240, 160, 400, 190))
        stop = score('personal_work_stop.png', (240, 160, 400, 190))
        active = (stop > start) if max(start, stop) >= .88 and abs(stop-start) >= .05 else None
        return 'taxi', active
    if (score('delivery_title.png', (220, 110, 420, 180)) >= .85
            and score('delivery_begin.png', (240, 200, 330, 240)) >= .85):
        return 'delivery_start', None
    return None, None


def central_dialog_visible(frame):
    """Require a bounded dark panel at screen center with visible UI content."""
    # The phone-shaped taxi menu joins the dark vehicle in the threshold mask,
    # so it is not necessarily a standalone rectangular external contour.
    normalized = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray_ui = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    title = cv2.matchTemplate(gray_ui[35:140, 205:435], hud_template('taxi_menu_title.png'),
                             cv2.TM_CCOEFF_NORMED).max()
    if title >= .85 and np.mean(gray_ui[160:270, 260:380] <= 85) >= .65:
        return True
    h, w = frame.shape[:2]
    scale = min(1., 640 / w)
    if scale < 1:
        frame = cv2.resize(frame, (640, max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, 85)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (.18*w <= width <= .85*w and .12*h <= height <= .88*h
                and x < w/2 < x+width and y < h/2 < y+height):
            continue
        if cv2.contourArea(contour) < .90*width*height:
            continue
        panel = frame[y:y+height, x:x+width]
        if np.mean(dark[y:y+height, x:x+width] != 0) < .65:
            continue
        # A plain shadow or car body has no menu text or green action button.
        foreground = color_mask(panel, ((0, 0, 170), (179, 80, 255)))
        glyphs, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        text_parts = [cv2.boundingRect(g) for g in glyphs]
        if any(sum(abs(ty-y0) <= max(2, gh/2) for _, ty, _, _ in text_parts) >= 4
               for _, y0, _, gh in text_parts if 2 <= gh <= height*.20):
            return True
        green = color_mask(panel, ((35, 75, 85), (90, 255, 255)))
        buttons, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for button in buttons:
            _, _, bw, bh = cv2.boundingRect(button)
            if bw >= 2*bh and cv2.contourArea(button) >= max(.006*width*height, .65*bw*bh):
                return True
    return False


class VitalFilter:
    """One sample per captured frame, independent histories for the two arcs."""
    def __init__(self):
        self.bars = {name: deque(maxlen=3) for name in ("health", "fuel")}
        self.accepted = {}
        self.rising = {}
        self.transient_drop = {}

    def update(self, hud, now, *, service=None):
        result = {}
        for name, history in self.bars.items():
            value = getattr(hud, name)
            dt = now-history[-1][0] if history else 0.
            if history and not 0 < dt <= .6:
                history.clear()
                self.accepted.pop(name, None)
                self.rising.pop(name, None)
                self.transient_drop.pop(name, None)
            if value is None:
                self.rising.pop(name, None)
                result[name] = None
                continue
            primed = len(history) == 3
            history.append((now, value))
            values = [v for _, v in history]
            current = median(values) if len(values) == 3 else value
            baseline = self.accepted.get(name, current)
            # A brief occlusion can push the median down for two frames. Do
            # not treat recovery to the previously trusted level as a refill
            # or repair and hold that artificial low value for eight seconds.
            if primed and current < baseline:
                self.transient_drop.setdefault(name, (now, baseline))
            drop = self.transient_drop.get(name)
            recovering = bool(drop and now-drop[0] <= .6 and baseline < current <= drop[1]+.025)
            if drop and (now-drop[0] > .6 or (recovering and current >= drop[1]-.025)):
                self.transient_drop.pop(name, None)
            if primed and name != service and not recovering and current > baseline+.003*dt:
                start, level = self.rising.get(name, (now, current))
                if abs(current-level) > .025:
                    start, level = now, current
                self.rising[name] = start, level
                if now-start < 8.:
                    current = min(current, baseline+.003*dt)
            else:
                self.rising.pop(name, None)
            self.accepted[name] = result[name] = current
        return replace(hud, **result)


class HUDPerception:
    def __init__(self, config):
        self.config = config
        self.nav = MinimapNavigator(config["hud"])

    def pumps(self, frame, objects):
        h, w = frame.shape[:2]
        c = self.config["hud"]
        roi = pixels(c["pump_roi"], frame.shape)
        mask = color_mask(crop(frame, roi), c["pump_hsv"])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pumps = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if not c["pump_min_area"] <= area/(w*h) <= c["pump_max_area"]:
                continue
            perimeter = cv2.arcLength(contour, True)
            if 4*pi*area/max(1., perimeter**2) < c["pump_min_roundness"]:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            x, y = x + roi[0], y + roi[1]
            occupied = False
            for obj in objects:
                if obj.name not in ("car", "truck", "bus", "motorcycle"):
                    continue
                ox, oy, ow, oh = obj.box
                if ox < x+bw and x < ox+ow and y-bh <= oy+oh <= y+2*bh:
                    occupied = True
                    break
            pumps.append(Pump((x+bw/2)/w, (y+bh/2)/h, occupied))
            if len(pumps) == 3:
                break
        return tuple(pumps)

    def available_order(self, frame):
        c = self.config["hud"]
        for key in c["order_rows"]:
            x, y = self.config["ui_clicks"][key]
            width, height = c["order_text_size"]
            roi = pixels((x-width/2, y-height/2, width, height), frame.shape)
            mask = color_mask(crop(frame, roi), c["order_text_hsv"])
            density = cv2.countNonZero(mask) / mask.size
            if c["order_text_min"] <= density <= c["order_text_max"]:
                return key
        return None

    def read(self, frame, objects, *, vehicle_hud, find_pumps=False, find_orders=False, find_dialog=False):
        c = self.config["hud"]
        def read_bar(name):
            roi = pixels(self.config[name+"_bar_roi"], frame.shape)
            return arc_fraction(crop(frame, roi), c[name+"_hsv"], c.get(name+"_arc_span"))
        minimap = crop(frame, pixels(self.config["minimap_roi"], frame.shape))
        hp, fuel = read_bar("health"), read_bar("fuel")
        if not vehicle_hud:
            # A missed digit is acceptable only while the speedometer's static
            # unit label remains visible. Background pixels cannot be vitals.
            if not vehicle_hud_visible(frame):
                hp = fuel = None
            else:
                hp, fuel = hp or None, fuel or None
        kind, personal_work = taxi_menu_observation(frame) if find_dialog else (None, None)
        return HUD(hp, fuel, self.nav.analyze(minimap),
                   self.pumps(frame, objects) if find_pumps else (),
                   self.available_order(frame) if find_orders else None,
                   bool(kind) or (find_dialog and central_dialog_visible(frame)),
                   menu_kind=kind, personal_work=personal_work, engine_running=engine_running(frame))
