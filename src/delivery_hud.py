"""Amazing Online delivery labels and personal chat receipts, calibrated at 1920x1080."""
from dataclasses import dataclass
from pathlib import Path
import re

import cv2


@dataclass(frozen=True)
class Destination:
    leg: str
    x: float
    metres: int | None


class DeliveryHUD:
    def __init__(self, ocr):
        folder = Path(__file__).with_name("assets") / "delivery"
        self.templates = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                          for p in folder.glob("*.png")}
        self.ocr = ocr
        self.amount = None

    def text(self, image):
        line = cv2.resize(255-image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        line = cv2.copyMakeBorder(line, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        rows, _ = self.ocr(line, use_det=False, use_cls=False, use_rec=True)
        return rows[0][0].strip() if rows and rows[0][1] >= .78 else ""

    def chat(self, frame):
        chat = cv2.resize(frame[:round(frame.shape[0]*.23), :round(frame.shape[1]*.48)], (922, 248))
        self.amount = None
        hsv = cv2.cvtColor(chat, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (29, 100, 65), (55, 255, 255))
        result = {}
        for stage, dy in (("accepted", 1), ("picked_up", 9), ("paid", 0), ("resumed_recipient", 0)):
            template = self.templates[stage]
            scores = cv2.matchTemplate(mask[:, 88:499], template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (_, y) = cv2.minMaxLoc(scores)
            if score < .85:
                continue
            if stage == "paid":
                amount = self.payment(mask[y:y+17])
                if amount is None:
                    continue
                self.amount = amount
            clock = chat[max(0, y+dy):y+dy+16, 32:84]
            stamp = self.text(cv2.inRange(clock, (160,)*3, (255,)*3))
            if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d", stamp):
                h, m, s = map(int, stamp.split(":"))
                result[stage] = 3600*h + 60*m + s
        return result

    def payment(self, row):
        positions = []
        for key in ("thousands", "rubles", "paid_suffix"):
            _, score, _, (x, _) = cv2.minMaxLoc(cv2.matchTemplate(
                row[:, 480:], self.templates[key], cv2.TM_CCOEFF_NORMED))
            if score < .80:
                return None
            positions.append(480+x)
        thousands, rubles, suffix = positions
        start = thousands+self.templates["thousands"].shape[1]
        if not (489 < thousands <= 520 and start < rubles < suffix):
            return None
        high = self.text(row[:, 484:thousands])
        low = self.text(row[:, start:rubles])
        if high.isdigit() and low.isdigit() and len(low) <= 3:
            return 1000*int(high)+int(low) or None
        return None

    def destination(self, frame, leg):
        # The yellow world marker anchors the label and its distance. Ignore
        # numerals from chat, the radar, buildings and the speedometer.
        image = frame if frame.shape[:2] == (1080, 1920) else cv2.resize(frame, (1920, 1080))
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (15, 110, 150), (37, 255, 255))
        contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        template = self.templates[leg]
        th, tw = template.shape
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (16 <= w <= 42 and 18 <= h <= 55):
                continue
            cx = x+w//2
            left, right = max(0, cx-tw//2-14), min(1920, cx+tw//2+15)
            roi = image[y+h:min(1080,y+h+65), left:right]
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            white = cv2.inRange(roi, (170,)*3, (255,)*3)
            _, score, _, (tx, ty) = cv2.minMaxLoc(cv2.matchTemplate(white, template, cv2.TM_CCOEFF_NORMED))
            if score < .70:
                continue
            mid = left+tx+tw//2
            top = y+h+ty+th
            digits = cv2.inRange(image[top:top+20, mid-36:mid+37], (170,)*3, (255,)*3)
            # Match the entire centred string including its unit. A suffix
            # from a multi-digit distance must never become a short distance.
            if cv2.countNonZero(digits[:, :20]) + cv2.countNonZero(digits[:, 53:]) == 0:
                for name, metres in (("2", 2), ("2b", 2), ("3", 3)):
                    glyph = self.templates[f"metres_{name}"]
                    score = cv2.matchTemplate(cv2.copyMakeBorder(digits[:, 18:55], 2, 2, 0, 0, 0), glyph, cv2.TM_CCOEFF_NORMED).max()
                    if score >= .85:
                        return Destination(leg, mid/1920, metres)
            match = re.fullmatch(r"(\d{1,4})\s*[мМmM][.]?", self.text(digits))
            return Destination(leg, mid/1920, int(match[1]) if match else None)
        return None

