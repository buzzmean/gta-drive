from contextlib import AbstractContextManager

import cv2
import numpy as np


def rectangle(value):
    x, y, w, h = map(int, value.split(","))
    if min(w, h) <= 0:
        raise ValueError("ROI needs positive width and height")
    return x, y, w, h


def crop(frame, roi):
    x, y, w, h = roi
    if min(x, y) < 0 or y + h > frame.shape[0] or x + w > frame.shape[1]:
        raise ValueError(f"ROI {roi} outside frame {frame.shape}")
    return frame[y:y+h, x:x+w]


class LiveScreenCapture(AbstractContextManager):
    def __init__(self, region=None):
        import mss
        self.screen = mss.mss()
        self.region = (dict(zip(("left", "top", "width", "height"), region))
                       if region else self.screen.monitors[1])

    def read(self):
        return cv2.cvtColor(np.asarray(self.screen.grab(self.region)), cv2.COLOR_BGRA2BGR)

    def __exit__(self, *exc):
        self.screen.close()


class VideoFileCapture(AbstractContextManager):
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def __exit__(self, *exc):
        self.cap.release()
