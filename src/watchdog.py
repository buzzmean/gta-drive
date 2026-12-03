"""Foreground identity and monotonic progress checks for live input."""
import ctypes
from ctypes import wintypes
from collections import deque
from pathlib import PureWindowsPath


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
        self.limit = config["critical_failures"]
        self.reset(0.)

    def reset(self, now):
        self.last_progress = now
        self.milestone = (0, 0)
        self.recent_routes = deque(maxlen=64)
        self.failures = 0
        self.failed_frame = None

    def observe(self, now, order, stage, moving, route_bits):
        # Menu retries and camera state changes never advance this watermark.
        if now-self.last_progress >= self.timeout:
            return
        if (order, stage) > self.milestone:
            self.milestone = order, stage
            self.last_progress = now
            self.recent_routes.clear()
        if moving and route_bits and all((old ^ route_bits).bit_count() >= 4 for old in self.recent_routes):
            if self.recent_routes:
                self.last_progress = now
            self.recent_routes.append(route_bits)

    def tick(self, now, frame_id, reason):
        if reason in ("camera_misaligned", "frame_timeout"):
            if self.failed_frame != frame_id:
                self.failures += 1
                self.failed_frame = frame_id
        elif frame_id != self.failed_frame:
            self.failures = 0
        return now-self.last_progress >= self.timeout or self.failures >= self.limit
