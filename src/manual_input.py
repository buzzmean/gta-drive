"""Game-focused physical input audit. Never captures text or suppresses input."""
from collections import deque
from threading import Lock
from time import monotonic


KEYS = {0x57: "w", 0x41: "a", 0x53: "s", 0x44: "d", 0x46: "f", 0x56: "v",
        0x20: "space", 0x0D: "enter", 0x1B: "esc", 0x13: "pause", 0x79: "f10",
        0x78: "f9", 0x10: "shift", 0x11: "ctrl", 0x12: "alt",
        0xA0: "shift", 0xA1: "shift", 0xA2: "ctrl", 0xA3: "ctrl",
        0xA4: "alt", 0xA5: "alt", 0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down"}


class ManualInputMonitor:
    def __init__(self, focused, emit, clock=monotonic):
        self.focused, self.emit, self.clock = focused, emit, clock
        self.lock = Lock()
        self.events = deque(maxlen=512)
        self.held = set()
        self.last = self.last_mouse = None
        self.position = None
        self.moves = None
        self.total = self.dropped = 0
        self.listeners = []

    def append(self, row):
        if len(self.events) == self.events.maxlen:
            self.dropped += 1
        self.events.append(row)

    def eligible(self, injected):
        if injected:
            return False
        if not self.focused():
            with self.lock:
                self.held.clear()
                self.position = None
            return False
        return True

    def keyboard_filter(self, msg, data):
        # LLKHF_INJECTED / LLKHF_LOWER_IL_INJECTED: includes our SendInput.
        if not self.eligible(data.flags & 0x12) or msg not in (0x100, 0x101, 0x104, 0x105):
            return True
        down = msg in (0x100, 0x104)
        name = KEYS.get(data.vkCode, "other")  # No characters, Unicode or typed text.
        now = self.clock()
        with self.lock:
            if down and name in self.held:
                return True  # OS key repeat is not a new intervention.
            self.held.add(name) if down else self.held.discard(name)
            self.total += 1
            self.last = now
            self.append(dict(observed_s=now, device="keyboard", key=name,
                             action="down" if down else "up", source="physical"))
        return True

    def mouse_filter(self, msg, data):
        # LLMHF_INJECTED / LLMHF_LOWER_IL_INJECTED.
        if not self.eligible(data.flags & 0x03):
            return True
        now = self.clock()
        with self.lock:
            self.total += 1
            self.last = self.last_mouse = now
            if msg == 0x200:
                xy = (int(data.pt.x), int(data.pt.y))
                dx, dy = (0, 0) if self.position is None else (xy[0]-self.position[0], xy[1]-self.position[1])
                self.position = xy
                if self.moves is None:
                    self.moves = dict(observed_s=now, device="mouse", action="move", source="physical",
                                      count=0, dx=0, dy=0)
                self.moves["count"] += 1
                self.moves["dx"] += dx
                self.moves["dy"] += dy
            else:
                actions = {0x201: "left_down", 0x202: "left_up", 0x204: "right_down", 0x205: "right_up",
                           0x207: "middle_down", 0x208: "middle_up", 0x20A: "wheel", 0x20E: "wheel_horizontal"}
                self.append(dict(observed_s=now, device="mouse", action=actions.get(msg, "button"), source="physical"))
        return True

    def poll(self, force=False):
        now = self.clock()
        with self.lock:
            if self.moves and (force or now-self.moves["observed_s"] >= .25):
                self.moves["end_s"] = now
                self.append(self.moves)
                self.moves = None
            rows = list(self.events)
            self.events.clear()
        for row in rows:
            self.emit(row)
        return rows

    def snapshot(self):
        now = self.clock()
        focused = self.focused()
        with self.lock:
            if not focused:
                self.held.clear()
                self.position = None
            return dict(keys=sorted(self.held), recent=bool(focused and self.last is not None and now-self.last <= 1.),
                        mouse_recent=bool(focused and self.last_mouse is not None and now-self.last_mouse <= 1.),
                        last_observed_s=self.last, events_total=self.total, dropped=self.dropped)

    def __enter__(self):
        from pynput import keyboard, mouse
        self.listeners = [keyboard.Listener(win32_event_filter=self.keyboard_filter),
                          mouse.Listener(win32_event_filter=self.mouse_filter)]
        try:
            for listener in self.listeners:
                listener.start()
                listener.wait()
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for listener in self.listeners:
            listener.stop()
        for listener in self.listeners:
            if listener.ident is not None:
                listener.join()
        self.poll(force=True)


def handle_manual_override(control, worker, row):
    """Physical intervention revokes the active camera/input epoch."""
    physical = row.get("source") == "physical"
    mouse = row.get("device") == "mouse"
    key = (row.get("device") == "keyboard" and row.get("action") == "down"
           and row.get("key") not in ("pause", "f9", "f10", "alt"))
    if physical and (mouse or key) and control.active:
        if worker is not None:
            worker.cancelled.set()
        control.pause("manual_override", control.epoch)
