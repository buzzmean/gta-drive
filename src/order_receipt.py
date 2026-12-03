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

    @classmethod
    def from_config(cls, config, ocr):
        profile = config["order_receipts"]
        if profile.get("profile") == "amazing_0450":
            return ChatReceipts(ocr)
        return cls(profile, ocr) if profile.get("verified") else None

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

class ChatReceipts:
    """Bind new timestamped personal messages to one local order generation."""
    def __init__(self, ocr):
        from .delivery_hud import DeliveryHUD
        self.hud = DeliveryHUD(ocr)
        self.previous = None
        self.seen = set()
        self.pending = {}
        self.bound = None
        self.pickup_stamp = None
        self.event = None
        self.last = None
        self.observed_job = None
        self.job_start = None

    def observe(self, frame, mission, now):
        if mission.order_id != self.observed_job:
            self.observed_job, self.job_start = mission.order_id, now
        tokens = set(self.hud.chat(frame).items())
        if self.previous is None:
            self.seen.update(tokens)  # Existing chat is history.
        continuous = self.last is not None and 0 < now-self.last <= .6
        if not continuous:
            self.pending.clear()
        for token in tokens:
            if token in self.seen:
                continue
            stage, stamp = token
            # Multiple frames may show a line for minutes. Assign scope at
            # first appearance, including messages visible during menu input.
            if token not in self.pending:
                self.pending[token] = (mission.order_id, mission.state, mission.phase, now)
            if not continuous or token not in self.previous:
                continue
            order, state, phase, first = self.pending[token]
            self.seen.add(token)
            if now-first > 1:
                continue
            # A fresh response to the delivery menu can restore an already
            # loaded job. Historical pickup lines are deliberately ignored.
            if stage == "resumed_recipient":
                requesting = state == State.TAKE_ORDER and phase in ("confirm", "retry")
                just_started = (state == State.DRIVE_TO_PICKUP and order == mission.order_id
                                and first-self.job_start <= 3.)
                if requesting or just_started:
                    job = order+1 if requesting else order
                    self.bound = (job, stamp, now)
                    self.pickup_stamp = stamp
                    self.event = OrderEvent(job, stage, now, stamp)
                continue
            if (stage == "accepted" and state == State.TAKE_ORDER and phase in ("confirm", "retry")
                    and mission.order_id in (order, order+1)):
                self.bound = (order+1, stamp, now)
                self.pickup_stamp = None
            elif (stage == "accepted" and state == State.DRIVE_TO_PICKUP and order == mission.order_id
                  and first-self.job_start <= 1 and (not self.bound or self.bound[0] != order)):
                self.bound = (order, stamp, now)
                self.pickup_stamp = None
            if not self.bound or self.bound[0] != order:
                continue
            anchor = self.bound[1] if stage == "picked_up" else self.pickup_stamp
            if anchor is None or not 0 < (stamp-anchor) % 86400 < 3600:
                continue
            if stage == "picked_up" and state in (State.DRIVE_TO_PICKUP, State.PICKUP):
                self.pickup_stamp = stamp
                self.event = OrderEvent(order, stage, now, stamp)
            elif stage == "paid" and state == State.DRIVE_TO_DROPOFF:
                self.event = OrderEvent(order, stage, now, stamp, self.hud.amount)
        self.previous, self.last = tokens, now
        self.pending = {k:v for k,v in self.pending.items() if k in tokens and k not in self.seen}

    def read(self, frame, mission, now, *, stopped=True):
        self.observe(frame, mission, now)
        return self.event if self.event and 0 <= now-self.event.observed <= 1 else None

    def accepted(self, next_job, now):
        return self.bound is not None and self.bound[0] == next_job and 0 <= now-self.bound[2] <= 1.
