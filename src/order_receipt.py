"""Optional calibrated screen receipt. Require a visible server order identifier."""
import re

from .capture import crop
from .config import pixels
from .taxi_fsm import OrderEvent, State


class ScreenReceipts:
    def __init__(self, profile, ocr):
        # The profile is populated from a verified QA capture, not guessed text.
        self.roi = profile["roi_xywh"]
        self.patterns = {stage: re.compile(profile[stage])
                         for stage in ("accepted", "picked_up", "delivered")}
        if any("id" not in p.groupindex for p in self.patterns.values()):
            raise ValueError("Receipt expressions must capture the server order ID as (?P<id>...)")
        self.ocr = ocr
        self.previous = self.bound = None
        self.seen = set()
        self.observed_at = None
        self.consumed = set()

    def read(self, frame, mission, now):
        image = crop(frame, pixels(self.roi, frame.shape))
        rows, _ = self.ocr(image, use_det=False, use_cls=False, use_rec=True)
        matches = []
        if rows and len(rows) == 1 and rows[0][1] >= .9:
            for stage, pattern in self.patterns.items():
                m = pattern.fullmatch(rows[0][0].strip())
                if m and m["id"]:
                    matches.append((stage, m["id"]))
        token = matches[0] if len(matches) == 1 else None
        previous, self.previous = self.previous, token
        if previous != token:
            self.observed_at = now
        if token is None:
            return None
        stage, identifier = token
        if stage == "accepted":
            if mission.state == State.TAKE_ORDER and mission.phase in ("confirm", "retry"):
                if previous == token and identifier not in self.seen:
                    self.bound = (identifier, mission.order_id+1)
                    self.seen.add(identifier)
            elif self.bound != (identifier, mission.order_id):
                self.seen.add(identifier)
            return None
        if previous == token and self.bound == (identifier, mission.order_id) and token not in self.consumed:
            self.consumed.add(token)
            return OrderEvent(mission.order_id, stage, self.observed_at)
        return None

    def accepted(self, next_job):
        return self.bound is not None and self.bound[1] == next_job
