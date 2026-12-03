"""Read the numeric Amazing Online HUD with RapidOCR's ONNX recognizer."""
import re
import sys
import traceback
from collections import deque
from statistics import median

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .capture import crop


SPEED_HOLD_SECONDS = .8


class SpeedHistory:
    def __init__(self):
        self.value = None
        self.last_valid = float("-inf")
        self.window = deque(maxlen=5)

    def update(self, reading, captured):
        while self.window and captured >= self.window[0][0] + .5:
            self.window.popleft()
        if reading is not None and 0 <= reading <= 400:
            self.window.append((captured, reading))
            values = [value for _, value in self.window]
            reference = self.value if captured < self.last_valid + .5 else reading
            # A new speed level needs three supporting samples, even at startup
            # when the window is not yet full.
            jump_limit = min(25., 10.+100.*max(0., captured-self.last_valid))
            if abs(reading - reference) > jump_limit:
                center = median(values)
                support = [v for v in values if abs(v - reading) <= jump_limit]
                if len(support) < 3 or abs(reading - center) > jump_limit:
                    return self.value
                reference = center
            self.value = round(median(v for v in values if abs(v - reference) <= jump_limit))
            self.last_valid = captured
        return self.value if captured <= self.last_valid + SPEED_HOLD_SECONDS else None


def default_roi(frame):
    h, w = frame.shape[:2]
    x, y = int(.88 * w), int(.824 * h)
    return x, y, max(1, round(.98 * w) - x), max(1, round(.907 * h) - y)


def digit_line(image):
    # Requiring brightness in all three channels rejects colored gauge needles.
    image = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    white = cv2.inRange(image, (190, 190, 190), (255, 255, 255))
    # Reconnect strokes interrupted by the colored needle without merging
    # neighboring digits across the dark background.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
    colored = np.ptp(image, axis=2) > 40
    white[colored] = closed[colored]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    glyphs = [(i, y, h) for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
              if h >= 12 and .10*h <= w <= 1.4*h and area >= 36
              and 0 < x and x+w < white.shape[1] and 0 < y and y+h < white.shape[0]]
    if not glyphs:
        return None
    _, top, height = max(glyphs, key=lambda g: g[2])
    ids = [i for i, y, h in glyphs
           if h >= .65 * height and abs((y+h/2) - (top+height/2)) <= .35 * height]
    mask = np.isin(labels, ids).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(mask)
    # OCR expects one text line. Give the dark glyphs a clean light margin.
    line = cv2.bitwise_not(mask[y:y+h, x:x+w])
    return cv2.copyMakeBorder(line, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


class Speedometer:
    def __init__(self, roi=None):
        self.roi = roi
        self.ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

    def warm_up(self):
        # Exercise the actual recognizer before live control and its OCR deadline start.
        line = np.full((64, 80), 255, np.uint8)
        cv2.putText(line, "0", (20, 49), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
        self.ocr(line, use_det=False, use_cls=False, use_rec=True)

    def read(self, frame):
        try:
            return self._read(frame)
        except Exception:
            print("Speed OCR failed; retrying on the next frame.", file=sys.stderr, flush=True)
            traceback.print_exc()
            return None

    def _read(self, frame):
        line = digit_line(crop(frame, self.roi or default_roi(frame)))
        if line is None:
            return None
        rows, _ = self.ocr(line, use_det=False, use_cls=False, use_rec=True)
        if not rows or len(rows) != 1:
            return None
        text, confidence = rows[0]
        text = text.strip()
        if confidence < .80 or not re.fullmatch(r"[0-9]{1,3}", text):
            return None
        value = int(text)
        return value if value <= 400 else None
