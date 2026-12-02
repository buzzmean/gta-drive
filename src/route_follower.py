from dataclasses import dataclass
from math import atan2, cos, pi, sin

import cv2
import numpy as np


def signature(image):
    """Sample concentric rings clockwise. Each ring has zero mean."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    radius = min(w, h) / 2
    angles = np.arange(120) * (2*pi/120)
    rings = radius * np.linspace(.27, .88, 16)[:, None]
    x = ((w-1)/2 + rings*np.cos(angles)).astype(np.float32)
    y = ((h-1)/2 + rings*np.sin(angles)).astype(np.float32)
    values = cv2.remap(gray, x, y, cv2.INTER_LINEAR).astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    values /= max(float(np.linalg.norm(values)), 1e-6)
    return values


@dataclass(frozen=True)
class Match:
    index: int | None
    score: float
    heading: float
    steering: float
    finishing: bool
    arrived: bool


class RouteFollower:
    def __init__(self, signatures, steering):
        if (signatures.ndim != 3 or signatures.shape[1:] != (16, 120)
                or len(signatures) < 2 or steering.shape != (len(signatures),)
                or not np.isfinite(signatures).all() or not np.isfinite(steering).all()):
            raise ValueError("Invalid route arrays")
        self.refs = np.fft.rfft(signatures, axis=2).conj()
        self.steering = steering
        self.index = None
        self.heading = None
        self.finishing = False
        self.arrived = False

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["signatures"], data["steering"]), tuple(data["roi"])

    def best(self, query, start, end):
        best = (-1., start, 0)
        for pos in range(start, end, 64):
            product = (self.refs[pos:min(pos+64, end)] * query).sum(axis=1)
            corr = np.fft.irfft(product, n=120, axis=1)
            i, angle = np.unravel_index(corr.argmax(), corr.shape)
            if corr[i, angle] > best[0]:
                best = float(corr[i, angle]), int(pos+i), int(angle)
        return best

    def update(self, image, speed):
        score = 1.
        if not self.finishing:
            query = np.fft.rfft(signature(image), axis=1)
            local = self.index is not None
            if local:
                score, idx, angle = self.best(query, max(0, self.index-3),
                                              min(len(self.refs), self.index+9))
            if not local or score < .55:
                score, idx, angle = self.best(query, 0, len(self.refs))
                if score < .60:
                    return Match(None, score, 0., 0., False, False)
            current = (angle*pi/60 + pi) % (2*pi) - pi
            if self.heading is None:
                self.heading = current
            else:
                delta = current-self.heading
                self.heading += .35 * atan2(sin(delta), cos(delta))
                self.heading = atan2(sin(self.heading), cos(self.heading))
            self.index = idx
            self.finishing = idx == len(self.refs)-1
        self.arrived |= self.finishing and speed is not None and speed <= 2
        steer = float(np.clip(self.steering[self.index] + self.heading, -1, 1))
        return Match(self.index, score, self.heading, steer, self.finishing, self.arrived)
