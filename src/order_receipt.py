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
                         for stage in ("accepted", "picked_up", "paid") if stage in profile}
        if any("id" not in p.groupindex for p in self.patterns.values()):
            raise ValueError("Receipt expressions must capture the server order ID as (?P<id>...)")
        self.ocr = ocr
        self.previous = self.bound = None
        self.seen = set()
        self.observed_at = self.last_read = None
        self.consumed = set()
        self.bound_at = float('-inf')

    def read(self, frame, mission, now, *, stopped=True):
        if mission.stopped:
            self.previous = None
            return None
        image = crop(frame, pixels(self.roi, frame.shape))
        rows, _ = self.ocr(image, use_det=False, use_cls=False, use_rec=True)
        matches = []
        if rows and len(rows) == 1 and rows[0][1] >= .9:
            for stage, pattern in self.patterns.items():
                m = pattern.fullmatch(rows[0][0].strip())
                if m and m["id"]:
                    matches.append((stage, m["id"]))
        token = matches[0] if len(matches) == 1 else None
        if self.last_read is None or not 0 < now-self.last_read <= .6:
            self.previous = None
        self.last_read = now
        previous, self.previous = self.previous, token
        if previous != token or self.observed_at is None:
            self.observed_at = now
        if token is None:
            return None
        stage, identifier = token
        if stage == "accepted":
            if mission.state == State.TAKE_ORDER and mission.phase in ("confirm", "retry"):
                if (previous == token and identifier not in self.seen and
                        mission.since <= self.observed_at <= now and now-self.observed_at <= 1.):
                    self.bound = (identifier, mission.order_id+1)
                    self.bound_at = now
                    self.seen.add(identifier)
            elif (mission.state == State.DRIVE_TO_PICKUP and now-mission.since <= 1.
                  and previous == token and identifier not in self.seen):
                # GPS can confirm the order one frame before its text is stable.
                self.bound = (identifier, mission.order_id)
                self.seen.add(identifier)
            elif mission.state != State.DRIVE_TO_PICKUP and self.bound != (identifier, mission.order_id):
                self.seen.add(identifier)
            return None
        expected = ((stage == "picked_up" and mission.state == State.PICKUP)
                    or (stage == "paid" and mission.state == State.DRIVE_TO_DROPOFF and mission.phase == "deliver" and stopped))
        if expected and stopped and self.observed_at >= mission.since and previous == token and self.bound == (identifier, mission.order_id) and token not in self.consumed:
            self.consumed.add(token)
            return OrderEvent(mission.order_id, stage, self.observed_at)
        return None

    def accepted(self, next_job, now=None):
        return (self.bound is not None and self.bound[1] == next_job
                and (now is None or 0 <= now-self.bound_at <= 1.))
