"""Windows menu actions and optional Xbox output."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from .control import ScanKeyboard


class XboxController:
    def __init__(self, pad, clock=monotonic, settings=None):
        self.pad = pad
        self.clock = clock
        self.last = clock()
        self.axes = (0., 0., 0.)
        self.longitudinal = ""
        self.settings = settings or dict(throttle_rise_per_s=.6, throttle_fall_per_s=2.,
                                        brake_rise_per_s=2., steering_rate_per_s=1.2)
        pad.reset()
        pad.update()

    def set_throttle(self, value):
        self.pad.right_trigger_float(value_float=max(0., min(1., value)))

    def set_brake(self, value):
        self.pad.left_trigger_float(value_float=max(0., min(1., value)))

    def set_steer(self, value):
        self.pad.left_joystick_float(x_value_float=max(-1., min(1., value)), y_value_float=0.)

    def drive(self, throttle, brake, reverse, steer, *, immediate=False):
        if sum(value > 0 for value in (throttle, brake, reverse)) > 1:
            raise ValueError("Conflicting longitudinal inputs")
        # GTA maps both actions onto LT. The controller authorizes them separately.
        now = self.clock()
        dt = max(0., min(.032, now-self.last))
        self.last = now
        gas, stop, turn = self.axes
        mode = "reverse" if reverse else "brake" if brake else ""
        if mode and mode != self.longitudinal:
            stop = 0.
        self.longitudinal = mode
        def approach(old, target, rate):
            return old + max(-rate*dt, min(rate*dt, target-old))
        if immediate:
            values = (throttle, brake or reverse, steer)
        else:
            longitudinal = brake or reverse
            # Never blend RT with LT, nor keep LT after reverse/brake veto.
            values = (0. if longitudinal else approach(gas, throttle, self.settings[
                          "throttle_rise_per_s" if throttle > gas else "throttle_fall_per_s"]),
                      approach(stop, longitudinal, self.settings["brake_rise_per_s"]) if longitudinal else 0.,
                      approach(turn, steer, self.settings["steering_rate_per_s"]))
        self.write(*values)
        return self.axes

    def write(self, throttle, brake, steer):
        self.axes = (max(0., min(1., throttle)), max(0., min(1., brake)), max(-1., min(1., steer)))
        throttle, brake, steer = self.axes
        self.set_throttle(throttle)
        self.set_brake(brake)
        self.set_steer(steer)
        self.pad.update()


class KeyboardAxes:
    """Pulse-density scan-code transport. Called by the 125 Hz control worker.

    This is digital output, not a virtual analog device. Fractional demand is
    integrated over time into short taps; no sleeps, bursts or stale backlog.
    """
    def __init__(self, keyboard, clock=monotonic):
        self.keyboard, self.clock = keyboard, clock
        self.last = clock()
        self.values = [0., 0., 0.]
        self.held = set()
        self.budget = {k: 0. for k in ("w", "s", "a", "d")}

    def reset(self):
        self.values = [0., 0., 0.]
        self.update()

    def right_trigger_float(self, *, value_float):
        self.values[0] = value_float

    def left_trigger_float(self, *, value_float):
        self.values[1] = value_float

    def left_joystick_float(self, *, x_value_float, y_value_float):
        self.values[2] = x_value_float

    def update(self):
        now = self.clock()
        dt = max(0., min(.016, now-self.last))
        self.last = now
        gas, brake, steer = self.values
        demands = {"w": gas if not brake else 0., "s": brake,
                   "a": max(0., -steer), "d": max(0., steer)}
        wanted = set()
        for key, duty in demands.items():
            # Always leave neutral intervals; safety releases clear all credit.
            duty = min(.8, duty)
            if duty <= 0:
                self.budget[key] = 0.
                continue
            self.budget[key] = min(.024, self.budget[key] + duty*dt)
            if key in self.held:
                self.budget[key] -= dt
                if self.budget[key] > 0:
                    wanted.add(key)
            elif self.budget[key] >= .016:
                wanted.add(key)
        for key in sorted(self.held-wanted):
            self.keyboard.send(key, False)
            self.held.remove(key)
        for key in sorted(wanted-self.held):
            self.keyboard.send(key, True)
            self.held.add(key)


class SmoothKeyboardController(XboxController):
    backend = "keyboard_smooth"

    def __init__(self, keyboard, clock=monotonic, settings=None):
        super().__init__(KeyboardAxes(keyboard, clock), clock, settings)


def open_gamepad(factory=None, *, required=False, settings=None):
    try:
        if factory is None:
            import vgamepad
            factory = vgamepad.VX360Gamepad
        return XboxController(factory(), settings=settings)
    except (ImportError, OSError, RuntimeError, AssertionError, AttributeError) as exc:
        if required:
            raise RuntimeError("Analog input unavailable: install ViGEmBus, then retry. "
                               "No keyboard fallback was started.") from exc
        print(f"Xbox unavailable ({exc}); using SendInput.", flush=True)
        return None


MOUSE_TURNS = ("camera_coarse", "camera_fine", "camera_axis_left", "camera_axis_right",
               "camera_pitch_positive", "camera_pitch_negative")


class ActionCancelled(Exception):
    pass


class GameActions:
    def __init__(self, allowed, config):
        self.allowed = allowed
        self.cfg = config
        self.menu_keyboard = ScanKeyboard()
        self.chat_open = Event()
        self.cleanup_allowed = allowed
        self.chat_visible = lambda: False
        self.camera_feedback = None
        self.search_exhausted = False

    def _check(self):
        if not self.allowed():
            raise ActionCancelled()

    def _hold(self, duration):
        # Check focus and cancellation while the synthetic key/button is down.
        remaining = duration
        while remaining > 0:
            interval = min(.008, remaining)
            sleep(interval)
            remaining -= interval
            self._check()

    @staticmethod
    def _send(event):
        from pynput._util.win32 import SendInput
        if SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError("Menu SendInput failed")

    def _key(self, scan, *, on_down=None, unicode=False):
        from pynput._util.win32 import INPUT, KEYBDINPUT
        self._check()
        event = INPUT(type=INPUT.KEYBOARD)
        event.value.ki.wVk = 0
        event.value.ki.wScan = scan
        event.value.ki.dwFlags = KEYBDINPUT.UNICODE if unicode else KEYBDINPUT.SCANCODE
        self._send(event)
        try:
            if on_down is not None:
                on_down()
            if not unicode:
                self._hold(self.cfg["timing"]["key_hold"])
        finally:
            event.value.ki.dwFlags |= KEYBDINPUT.KEYUP
            self._send(event)

    def send_chat_command(self, cmd):
        try:
            self._key(0x40, on_down=self.chat_open.set)  # F6
            self._hold(self.cfg["timing"]["chat_open"])
            units = cmd.encode("utf-16-le")
            for i in range(0, len(units), 2):
                self._key(int.from_bytes(units[i:i+2], "little"), unicode=True)
            self._key(0x1C, on_down=self.chat_open.clear)  # Enter submits and closes chat.
        finally:
            self.close_owned_chat()

    def close_owned_chat(self):
        if self.chat_open.is_set() and self.cleanup_allowed() and self.chat_visible():
            self.menu_keyboard.send("esc", True)
            try:
                sleep(self.cfg["timing"]["key_hold"])
            finally:
                self.menu_keyboard.send("esc", False)
            self.chat_open.clear()

    def tap_menu(self, key, hold=None):
        self._check()
        self.menu_keyboard.send(key, True)
        try:
            self._hold(self.cfg["timing"]["key_hold"] if hold is None else hold)
        finally:
            self.menu_keyboard.send(key, False)

    def nearest_places(self):
        half_interval = self.cfg["timing"]["down_interval"] / 2
        for _ in range(17):
            self.tap_menu("down", half_interval)
            sleep(half_interval)
        self.tap_menu("enter")

    def toggle_engine(self):
        self.send_chat_command("/en")

    def enter_exit_car(self):
        self._key(0x21)

    def _mouse(self, down, up):
        from pynput._util.win32 import INPUT
        self._check()
        event = INPUT(type=INPUT.MOUSE)
        event.value.mi.dwFlags = down
        self._send(event)
        try:
            self._hold(self.cfg["timing"]["key_hold"])
        finally:
            event.value.mi.dwFlags = up
            self._send(event)

    def unlock_doors(self):
        self._mouse(0x20, 0x40)

    def click_left(self, x, y):
        from pynput._util.win32 import INPUT
        api = ctypes.windll.user32
        self._check()
        left, top, width, height = (api.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        move = INPUT(type=INPUT.MOUSE)
        move.value.mi.dx = round((x-left)*65535/max(1, width-1))
        move.value.mi.dy = round((y-top)*65535/max(1, height-1))
        move.value.mi.dwFlags = 0x8000 | 0x4000 | 0x0001
        self._send(move)
        self._mouse(0x02, 0x04)

    def turn_camera(self, dx, dy=0):
        from pynput._util.win32 import INPUT
        step = self.cfg["camera"]["mouse_step_units"]
        steps = max(1, (max(abs(dx),abs(dy))+step-1)//step)
        for i in range(steps):
            self._check()
            move = INPUT(type=INPUT.MOUSE)
            move.value.mi.dwFlags = 0x0001
            move.value.mi.dx = round(dx*(i+1)/steps)-round(dx*i/steps)
            move.value.mi.dy = round(dy*(i+1)/steps)-round(dy*i/steps)
            self._send(move)
            account = getattr(self, "camera_account", None)
            if account is not None:
                account(abs(move.value.mi.dx)+abs(move.value.mi.dy))
            self._hold(self.cfg["camera"]["mouse_step_interval"])

    def execute(self, action, frame, origin):
        if action in MOUSE_TURNS:
            if action in ("camera_pitch_positive","camera_pitch_negative"):
                self.turn_camera(0,self.cfg["camera"]["pitch_dy"]*(1 if action.endswith("positive") else -1))
            elif action in ("camera_axis_left", "camera_axis_right"):
                self.turn_camera(self.cfg["camera"]["fine_dx"] * (-1 if action.endswith("left") else 1))
            elif self.cfg["camera"]["continuous_search"] and self.camera_feedback is not None:
                self.search_camera()
            else:
                self.turn_camera(self.cfg["camera"]["fine_dx" if action == "camera_fine" else "coarse_dx"])
        elif action == "cycle_camera":
            self._key(0x2F)
        elif action.startswith("/"):
            self.send_chat_command(action)
        elif action == "engine":
            self.toggle_engine()
        elif action == "exit_enter":
            self.enter_exit_car()
        elif action in ("look_left", "look_right"):
            self.turn_camera(-120 if action == "look_left" else 120)
        elif action == "walk_forward":
            self.tap_menu("w", .14)
        elif action == "unlock":
            self.unlock_doors()
        elif action == "close_menu":
            self.tap_menu("esc")
        elif action == "menu_enter":
            self.tap_menu("enter")
        elif action == "select_delivery":
            self.tap_menu("down")
            self.tap_menu("enter")
        elif action == "select_personal_work":
            for _ in range(4):
                self.tap_menu("down")
                self._hold(self.cfg["timing"]["down_interval"])
            self.tap_menu("enter")
        elif action == "nearest_places":
            self.nearest_places()
        else:
            x, y = self.cfg["ui_clicks"][action]
            h, w = frame.shape[:2]
            self.click_left(origin[0]+round(x*(w-1)), origin[1]+round(y*(h-1)))

    def search_camera(self):
        """Continuous cancellable motion; the frame producer controls its rate.

        A small velocity ramp avoids abrupt changes at coarse/fine boundaries.
        The budget survives candidate interruptions within one calibration.
        """
        from pynput._util.win32 import INPUT
        camera = self.cfg["camera"]
        deadline = monotonic()+self.camera_time_left()
        velocity, remainder = 0., 0.
        while self.camera_remaining() > 0 and monotonic() < deadline:
            self._check()
            goal = camera["mouse_step_units"]
            if self.camera_feedback():
                goal *= camera["fine_dx"]/camera["coarse_dx"]
            velocity += max(-1., min(1., goal-velocity))
            remainder += velocity
            dx = min(int(remainder), self.camera_remaining())
            remainder -= dx
            if dx:
                move = INPUT(type=INPUT.MOUSE)
                move.value.mi.dwFlags = 0x0001
                move.value.mi.dx = dx
                self._send(move)
                self.camera_account(dx)
            self._hold(camera["mouse_step_interval"])
        self._check()
        self.search_exhausted = True

class InputWorker:
    """One in-flight action. Only the producer thread submits or polls it."""

    def __init__(self, control, config):
        self.control = control
        self.config = config
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="game-input")
        self.closing = Event()
        self.cancelled = Event()
        self.end_turn = Event()
        self.slow_turn = Event()
        self.camera_exhausted = Event()
        self.reset_camera_search()
        self.chat_open = Event()
        self.pending = None
        self.valid_until = 0.
        self.chat_visible_until = 0.

    def reset_camera_search(self):
        self.camera_units = 0
        self.camera_seconds = 0.

    def account_camera(self, dx):
        self.camera_units += abs(dx)

    def observe_chat(self, visible, captured):
        self.chat_visible_until = captured + .25 if visible else 0.
        if self.pending is None and not visible:
            self.chat_open.clear()

    def start(self, action, frame, origin, epoch):
        if self.pending is not None:
            raise RuntimeError("Input action already pending")

        self.cancelled.clear()
        self.end_turn.clear()
        self.camera_exhausted.clear()
        if action == "camera_fine":
            self.slow_turn.set()
        else:
            self.slow_turn.clear()

        def allowed():
            return (not self.cancelled.is_set() and not self.closing.is_set() and not self.end_turn.is_set() and self.control.input_allowed(epoch)
                    and monotonic() <= self.valid_until)

        def run():
            try:
                if not allowed():
                    raise ActionCancelled()
                actions = GameActions(allowed, self.config)
                actions.chat_open = self.chat_open
                actions.cleanup_allowed = allowed
                actions.chat_visible = lambda: monotonic() <= self.chat_visible_until
                actions.camera_feedback = self.slow_turn.is_set
                actions.camera_account = self.account_camera
                camera = self.config.get("camera", {})
                actions.camera_remaining = lambda: camera["coarse_dx"]*camera["max_attempts"]-self.camera_units
                actions.camera_time_left = lambda: max(0., camera["search_timeout_seconds"]-self.camera_seconds)
                if self.chat_open.is_set():
                    actions.close_owned_chat()
                    if self.chat_open.is_set():
                        raise ActionCancelled()
                if action != "close_chat":
                    started = monotonic()
                    try:
                        actions.execute(action, frame, origin)
                    finally:
                        if action in MOUSE_TURNS:
                            self.camera_seconds += monotonic()-started
                    if getattr(actions, "search_exhausted", False) is True:
                        self.camera_exhausted.set()
                return True
            except OSError as exc:
                print(f'Input failed: {exc}', flush=True)
                return False
            except ActionCancelled:
                return (action in MOUSE_TURNS and self.end_turn.is_set() and not self.cancelled.is_set()
                        and self.control.input_allowed(epoch))

        self.pending = self.pool.submit(run)

    def poll(self):
        if self.pending is None or not self.pending.done():
            return None
        future, self.pending = self.pending, None
        return future.result()

    def close(self):
        self.closing.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
