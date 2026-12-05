"""Truncated fractional Kelvin–Voigt springpot (not fractional SLS)."""

import math
from collections import deque
import numpy as np


class FractionalKelvinVoigt:
    """Truncated Grünwald–Letnikov springpot, referenced to zero initial angle."""

    def __init__(self, shape, dt, coefficient, alpha, history_seconds):
        if not (
            math.isfinite(dt)
            and dt > 0
            and np.isfinite(coefficient).all()
            and np.all(np.asarray(coefficient) >= 0)
            and math.isfinite(alpha)
            and 0 < alpha < 1
            and math.isfinite(history_seconds)
            and history_seconds >= dt
        ):
            raise ValueError(
                "fractional model requires C >= 0, 0 < alpha < 1, and history >= dt"
            )
        self.shape = shape
        self.capacity = math.ceil(history_seconds / dt) + 1
        self.factor = np.asarray(coefficient, dtype=float) * dt ** (-alpha)
        self.weights = np.empty(self.capacity)
        self.weights[0] = 1.0
        for j in range(1, self.capacity):
            self.weights[j] = self.weights[j - 1] * (1.0 - (alpha + 1.0) / j)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.capacity)

    def update(self, angles):
        self.history.appendleft(np.array(angles, copy=True))
        history = np.asarray(self.history)
        derivative = np.tensordot(self.weights[: len(history)], history, axes=(0, 0))
        factor = np.asarray(self.factor)
        return factor[:, None] * derivative if factor.ndim else factor * derivative
