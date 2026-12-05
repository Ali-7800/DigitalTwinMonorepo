"""Guard the model-independent fitting interface and both Newton injection points."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np


class InjectionTests(unittest.TestCase):
    def test_fit_actuator_gain_without_loading_robot_or_solver(self):
        program = """
import sys
import cma
import numpy as np
from fitting.run import optimize
from fitting.parameters import ParameterSpace
from fitting.objective import trajectory_score
from fitting.parallel import candidate_evaluator
from fitting.observations import prepare_trial

command = np.array([0., 1., 2.])
measured = 3 * command
space = ParameterSpace([True])
search = cma.CMAEvolutionStrategy(space.encode([1.]), 0.6,
                                  {'seed': 11, 'verbose': -9, 'popsize': 6})
def evaluate(population, label):
    return [np.mean((candidate[0] * command - measured) ** 2) for candidate in population]
history = optimize(search, evaluate, space.decode, 30)
assert min(row[-1] for row in history) < 1e-4
assert all(pkg not in sys.modules for pkg in ('spirob', 'newton', 'warp', 'solvers'))
"""
        subprocess.run(
            [sys.executable, "-c", program],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_scene_and_substep_body_loads(self):
        import warp as wp
        from scene import SceneObject
        from solvers.newton import SpiRob

        wp.set_device("cpu")
        calls = []

        def add_sphere(builder):
            return builder.add_shape_sphere(
                body=-1,
                radius=0.01,
                xform=wp.transform(wp.vec3(0.1, 0.1, 0.1), wp.quat_identity()),
            )

        def body_load(robot, state, dt):
            calls.append(dt)
            np.testing.assert_array_equal(state.body_f.numpy(), 0)
            np.testing.assert_array_equal(robot.control.joint_f.numpy(), 0)

        robot = SpiRob(
            scene_objects=[SceneObject("probe", add_sphere)],
            apply_body_loads=body_load,
            substeps=2,
        )
        self.assertIn("probe", robot.scene_handles)
        robot.advance_frame(np.ones(6))
        self.assertEqual(calls, [robot.dt] * 2)
