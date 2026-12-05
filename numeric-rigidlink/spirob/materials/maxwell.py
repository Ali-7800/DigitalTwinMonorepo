"""Maxwell branch laws and relaxation spectra."""

import math
import numpy as np


class GeneralizedMaxwell:
    """Exact linear-ramp update of parallel Maxwell branches per joint axis."""

    def __init__(self, shape, dt, stiffnesses, relaxation_times):
        self.shape = shape
        self.dt = dt
        self.stiffnesses = np.asarray(stiffnesses, dtype=float)
        self.relaxation_times = np.asarray(relaxation_times, dtype=float)
        if (
            dt <= 0
            or not math.isfinite(dt)
            or self.stiffnesses.ndim not in (1, 2)
            or not len(self.stiffnesses)
            or self.stiffnesses.shape[0] != len(self.relaxation_times)
            or not np.isfinite(self.stiffnesses).all()
            or np.any(self.stiffnesses < 0)
            or not np.isfinite(self.relaxation_times).all()
            or np.any(self.relaxation_times <= 0)
        ):
            raise ValueError(
                "Maxwell branches need matching nonnegative stiffnesses and positive times"
            )
        a = np.exp(-dt / self.relaxation_times)
        self.decay = a[:, None, None]
        gains = self.stiffnesses * (
            self.relaxation_times * (-np.expm1(-dt / self.relaxation_times)) / dt
        ).reshape((-1,) + (1,) * (self.stiffnesses.ndim - 1))
        self.gain = gains.reshape(
            (len(gains),) + gains.shape[1:] + (1,) * (2 - (gains.ndim - 1))
        )
        self.reset()

    def reset(self):
        self.previous = np.zeros(self.shape)
        self.branches = np.zeros((len(self.stiffnesses), *self.shape))

    def update(self, angles):
        angles = np.asarray(angles)
        self.branches = self.decay * self.branches + self.gain * (
            angles - self.previous
        )
        self.previous = angles.copy()
        return self.branches.sum(axis=0)


def relaxation_spectrum(
    alpha, tau, fractional_order, second_branch_ratio, second_relaxation_time_s
):
    ratios, times = [alpha], [tau]
    if fractional_order < 1:
        # Midpoint quantiles of the positive Mittag-Leffler relaxation spectrum.
        p = (np.arange(32) + 0.5) / 32
        angle = np.pi * fractional_order
        times = tau * (np.sin(angle * p) / np.sin(angle * (1 - p))) ** (
            1 / fractional_order
        )
        ratios = np.full(32, alpha / 32)
    elif second_branch_ratio:
        ratios.append(second_branch_ratio)
        times.append(second_relaxation_time_s)
    return ratios, times
