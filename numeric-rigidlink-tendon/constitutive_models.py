"""Rotational viscoelasticity for the reduced-order force-controlled SpiRob.

The notes describe rod couples B*kappa. For a link length L and joint angle
theta, kappa ~= theta/L, so a rod bending stiffness B maps to a joint spring
constant B/L in N m/rad. The constants here are joint constants, not fitted TPU
material properties. The original XPBD drive supplies the equilibrium spring;
these models add only the history-dependent generalized bending torques.
"""

from __future__ import annotations

import math
import warp as wp

import numpy as np

try:
    from .spirob_3d import SpiRob
except ImportError:
    from spirob_3d import SpiRob


@wp.kernel
def maxwell_efforts(q: wp.array(dtype=float), coords: wp.array(dtype=int),
                    dofs: wp.array(dtype=int), decay: wp.array(dtype=float),
                    gain: wp.array2d(dtype=float), previous: wp.array(dtype=float),
                    branches: wp.array2d(dtype=float), efforts: wp.array(dtype=float)):
    i = wp.tid()
    angle = q[coords[i]]
    delta = angle - previous[i]
    moment = float(0.0)
    for b in range(decay.shape[0]):
        branch = decay[b] * branches[b, i] + gain[b, i // 2] * delta
        branches[b, i] = branch
        moment += branch
    previous[i] = angle
    efforts[dofs[i]] = -moment


@wp.kernel
def fractional_efforts(q: wp.array(dtype=float), coords: wp.array(dtype=int),
                       dofs: wp.array(dtype=int), weights: wp.array(dtype=float),
                       factor: wp.array(dtype=float), history: wp.array2d(dtype=float),
                       head: int, count: int, efforts: wp.array(dtype=float)):
    i = wp.tid()
    history[head, i] = q[coords[i]]
    derivative = float(0.0)
    for j in range(count):
        index = (head + history.shape[0] - j) % history.shape[0]
        derivative += weights[j] * history[index, i]
    efforts[dofs[i]] = -factor[i // 2] * derivative


class Linear:
    """The equilibrium spring is supplied by the XPBD joint drive."""

    def __init__(self, shape, dt):
        pass

    def reset(self):
        pass

    def apply(self, robot):
        pass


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
        times = self.relaxation_times
        self.decay = wp.array(np.exp(-dt / times), dtype=float)
        moduli = self.stiffnesses.reshape(len(times), -1)
        gains = moduli * (times * -np.expm1(-dt / times) / dt)[:, None]
        self.gain = wp.array(np.broadcast_to(gains, (len(times), shape[0])).copy(), dtype=float)
        self.previous = wp.zeros(math.prod(shape), dtype=float)
        self.branches = wp.zeros((len(times), math.prod(shape)), dtype=float)

    def reset(self):
        self.previous.zero_()
        self.branches.zero_()

    def apply(self, robot):
        wp.launch(maxwell_efforts, dim=self.previous.size,
                  inputs=[robot.plot_q, robot.bend_q, robot.bend_dofs, self.decay,
                          self.gain, self.previous, self.branches, robot.control.joint_f],
                  device=robot.model.device)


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
        factor = np.asarray(coefficient) * dt ** (-alpha)
        self.factor = wp.array(np.broadcast_to(factor, (shape[0],)).copy(), dtype=float)
        weights = np.empty(self.capacity)
        weights[0] = 1.0
        for j in range(1, self.capacity):
            weights[j] = weights[j - 1] * (1.0 - (alpha + 1.0) / j)
        self.weights = wp.array(weights, dtype=float)
        self.history = wp.empty((self.capacity, math.prod(shape)), dtype=float)
        self.reset()

    def reset(self):
        self.head = 0
        self.count = 0

    def apply(self, robot):
        self.count = min(self.count + 1, self.capacity)
        wp.launch(fractional_efforts, dim=math.prod(self.shape),
                  inputs=[robot.plot_q, robot.bend_q, robot.bend_dofs, self.weights,
                          self.factor, self.history, self.head, self.count, robot.control.joint_f],
                  device=robot.model.device)
        self.head = (self.head + 1) % self.capacity


class ViscoelasticSpiRob(SpiRob):
    def __init__(self, *, material_factory, **kwargs):
        super().__init__(**kwargs)
        self.material = material_factory((self.n - 1, 2), self.dt)

    def reset(self):
        super().reset()
        self.material.reset()
        self.control.joint_f.zero_()

    def update_soft_limits(self):
        super().update_soft_limits()
        self.material.apply(self)
