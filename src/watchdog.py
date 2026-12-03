"""Foreground identity and monotonic progress checks for live input."""
import ctypes
from ctypes import wintypes
from collections import deque
from pathlib import PureWindowsPath
from math import isfinite
from statistics import median


class GameWindow:
    def __init__(self, names):
        self.names = {name.casefold() for name in names}
        self.hwnd = self.pid = None
        self.api = ctypes.windll.user32
        self.kernel = ctypes.windll.kernel32
        self.api.GetForegroundWindow.restype = wintypes.HWND
        self.api.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.api.IsIconic.argtypes = self.api.IsWindowVisible.argtypes = [wintypes.HWND]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]

    def foreground(self):
        hwnd = self.api.GetForegroundWindow()
        pid = wintypes.DWORD()
        if hwnd and self.api.IsWindowVisible(hwnd) and not self.api.IsIconic(hwnd):
            self.api.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return hwnd, pid.value

    def bind(self):
        self.hwnd = self.pid = None
        hwnd, pid = self.foreground()
        if not pid:
            return False
        process = self.kernel.OpenProcess(0x1000, False, pid)
        if not process:
            return False
        try:
            path = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(path))
            if not self.kernel.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
                return False
            if PureWindowsPath(path.value).name.casefold() not in self.names:
                return False
            self.hwnd, self.pid = hwnd, pid
            return self.focused()
        finally:
            self.kernel.CloseHandle(process)

    def focused(self):
        return bool(self.hwnd) and self.foreground() == (self.hwnd, self.pid)


class ProgressWatchdog:
    def __init__(self, config):
        self.timeout = config["no_progress_s"]
        self.reset(0.)

    def reset(self, now):
        self.driving = False
        self.last_progress = now
        self.milestone = (0, 0)
        self.recent_routes = deque(maxlen=64)
        self.distances = deque(maxlen=3)
        self.distance_best = self.distance_best_time = self.distance_stamp = None

    def observe(self, now, order, stage, moving, route_bits, metres=None):
        if stage not in (1, 3):
            self.reset(now)
            return
        if not self.driving:
            self.reset(now)
            self.driving = True
        # Menu retries and camera state changes never advance this watermark.
        if now-self.last_progress >= self.timeout:
            return
        if (order, stage) > self.milestone:
            self.milestone = order, stage
            self.last_progress = now
            self.recent_routes.clear()
            self.distances.clear()
            self.distance_best = self.distance_best_time = self.distance_stamp = None
        if moving and metres is not None and isfinite(metres) and 0 <= metres <= 100000:
            if self.distance_stamp is None or not 0 < now-self.distance_stamp <= .6:
                self.distances.clear()
            self.distance_stamp = now
            self.distances.append(metres)
            if len(self.distances) == 3:
                distance = median(self.distances)
                if self.distance_best is None:
                    self.distance_best, self.distance_best_time = distance, now
                else:
                    decrease = self.distance_best-distance
                    # Do not reward one missing digit, a repeated reading or
                    # jitter back and forth around an already reached minimum.
                    plausible = max(5.,30*(now-self.distance_best_time))
                    if 3 <= decrease <= plausible:
                        self.distance_best, self.distance_best_time = distance, now
                        self.last_progress = now
        else:
            self.distances.clear()
            self.distance_stamp = None
        if moving and route_bits and all((old ^ route_bits).bit_count() >= 4 for old in self.recent_routes):
            if self.recent_routes:
                self.last_progress = now
            self.recent_routes.append(route_bits)

    def tick(self, now, frame_id, reason):
        return self.driving and now-self.last_progress >= self.timeout
