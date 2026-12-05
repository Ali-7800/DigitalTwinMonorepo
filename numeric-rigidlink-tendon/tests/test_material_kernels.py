import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "numeric-rigidlink"))
from spirob.materials.warp_joint import FractionalKelvinVoigt, GeneralizedMaxwell


class MaterialKernelTests(unittest.TestCase):
    def test_history_torques_and_reset(self):
        dt = 0.125
        with wp.ScopedDevice("cpu"):
            q = wp.zeros(2, dtype=float)
            dofs = wp.array([0, 1], dtype=int)
            effort = wp.zeros(2, dtype=float)
            robot = SimpleNamespace(plot_q=q, bend_q=dofs, bend_dofs=dofs,
                                    control=SimpleNamespace(joint_f=effort),
                                    model=SimpleNamespace(device=q.device))
            maxwell = GeneralizedMaxwell((1, 2), dt, [2.0], [1.0])
            fractional = FractionalKelvinVoigt((1, 2), dt, 1.0, 0.5, 2 * dt)
            for _ in range(2):
                moment = previous = 0.0
                samples = []
                for angle in [0.1, 0.3, 0.3, -0.1, 0.0]:
                    q.assign([angle, -angle])
                    moment = np.exp(-dt) * moment - 2 * np.expm1(-dt) / dt * (angle - previous)
                    previous = angle
                    maxwell.apply(robot)
                    np.testing.assert_allclose(effort.numpy(), [-moment, moment], atol=1e-6)
                    samples.insert(0, angle)
                    derivative = np.dot([1, -0.5, -0.125][:len(samples)], samples[:3]) / np.sqrt(dt)
                    fractional.apply(robot)
                    np.testing.assert_allclose(effort.numpy(), [-derivative, derivative], atol=1e-6)
                maxwell.reset()
                fractional.reset()
