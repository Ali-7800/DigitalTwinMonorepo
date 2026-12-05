"""Independent dynamics checks for the corrected Newton integration path."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import warp as wp
from click.testing import CliRunner

from spirob.config import load_config, validate_runtime
from spirob.paths import ROOT
from solvers.implicit import SolverImplicitDrive


def oscillator(*, inertia=1.0, stiffness=4.0, damping=0.5, angle=0.0, speed=0.0):
    wp.set_device("cpu")
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia))
    joint = builder.add_joint_revolute(
        parent=-1,
        child=body,
        axis=newton.Axis.Y,
        target_ke=stiffness,
        target_kd=damping,
        limit_lower=-10.0,
        limit_upper=10.0,
    )
    builder.add_articulation([joint])
    model = builder.finalize()
    a, b, control = model.state(), model.state(), model.control()
    a.joint_q.assign(np.array([angle], np.float32))
    a.joint_qd.assign(np.array([speed], np.float32))
    newton.eval_fk(model, a.joint_q, a.joint_qd, a)
    return model, a, b, control, SolverImplicitDrive(model)


class ImplicitNewtonTests(unittest.TestCase):
    def test_linear_oscillator_matches_backward_euler_including_stiff_damping(self):
        for inertia, stiffness, damping, dt in (
            (1.0, 4.0, 0.0, 0.01),
            (1.0, 4.0, 0.5, 0.01),
            (1e-7, 0.02, 0.15, 0.001),
        ):
            with self.subTest(inertia=inertia, damping=damping):
                model, a, b, u, solver = oscillator(
                    inertia=inertia,
                    stiffness=stiffness,
                    damping=damping,
                    angle=0.2,
                    speed=0.3,
                )
                u.joint_f.assign(np.array([0.1], np.float32))
                q, v = 0.2, 0.3
                for _ in range(80):
                    v = (inertia * v + dt * (0.1 - stiffness * q)) / (
                        inertia + dt * damping + dt * dt * stiffness
                    )
                    q += dt * v
                    a.clear_forces()
                    solver.step(a, b, u, None, dt)
                    a, b = b, a
                    np.testing.assert_allclose(a.joint_q.numpy(), [q], atol=2e-6)
                    np.testing.assert_allclose(a.joint_qd.numpy(), [v], atol=2e-6)
                np.testing.assert_array_equal(model.joint_armature.numpy(), [0.0])
                np.testing.assert_array_equal(
                    u.joint_f.numpy(), np.array([0.1], np.float32)
                )

    def test_continuous_solution_converges_at_first_order(self):
        for damping in (0.0, 0.5):
            beta = damping / 2
            omega = np.sqrt(4 - beta**2)
            exact = 0.25 * (
                1 - np.exp(-beta) * (np.cos(omega) + beta / omega * np.sin(omega))
            )
            errors = []
            for dt in (0.02, 0.01, 0.005):
                _, a, b, u, solver = oscillator(damping=damping)
                u.joint_f.assign(np.ones(1, np.float32))
                for _ in range(round(1 / dt)):
                    a.clear_forces()
                    solver.step(a, b, u, None, dt)
                    a, b = b, a
                errors.append(abs(float(a.joint_q.numpy()[0]) - exact))
            self.assertLess(errors[-1], 0.0011)
            self.assertTrue(all(1.8 < x / y < 2.2 for x, y in zip(errors, errors[1:])))

    def test_passive_energy_does_not_grow_with_zero_or_positive_damping(self):
        for damping in (0.0, 0.5):
            _, a, b, u, solver = oscillator(damping=damping, angle=0.2, speed=0.3)
            energies = []
            for _ in range(201):
                q, v = float(a.joint_q.numpy()[0]), float(a.joint_qd.numpy()[0])
                energies.append(0.5 * v**2 + 2 * q**2)
                a.clear_forces()
                solver.step(a, b, u, None, 0.01)
                a, b = b, a
            self.assertLessEqual(max(np.diff(energies)), 1e-7)
            self.assertLess(energies[-1], energies[0])

    def test_limit_switch_uses_implicit_limit_coefficients(self):
        model, a, b, u, solver = oscillator(angle=0.6, speed=0.3)
        model.joint_limit_lower.assign(np.array([-0.1], np.float32))
        model.joint_limit_upper.assign(np.array([0.1], np.float32))
        model.joint_limit_ke.assign(np.array([40.0], np.float32))
        model.joint_limit_kd.assign(np.array([0.7], np.float32))
        dt = 0.01
        expected_speed = (0.3 + dt * 40 * (0.1 - 0.6)) / (1 + dt * 0.7 + dt**2 * 40)
        a.clear_forces()
        solver.step(a, b, u, None, dt)
        np.testing.assert_allclose(b.joint_qd.numpy(), [expected_speed], atol=1e-6)
        np.testing.assert_allclose(
            b.joint_q.numpy(), [0.6 + dt * expected_speed], atol=1e-6
        )

    def test_nonplanar_d6_coordinates_and_velocities_remain_consistent(self):
        from solvers.newton import SpiRob

        robot = SpiRob(stiffness=1e6, integration="implicit", substeps=32)
        robot.applied_tensions = np.array([0.3, 1.0, 2.0, 0, 0, 0])
        for _ in range(5):
            robot.advance_frame()
        newton.eval_ik(robot.model, robot.state_0, robot.plot_q, robot.plot_qd)
        np.testing.assert_allclose(
            robot.plot_q.numpy(), robot.state_0.joint_q.numpy(), atol=2e-6
        )
        np.testing.assert_allclose(
            robot.plot_qd.numpy(), robot.state_0.joint_qd.numpy(), atol=2e-6
        )

    def test_pose_comparison_normalizes_and_handles_antipodal_quaternions(self):
        from experiments.newton_convergence import pose_difference

        a = dict(
            time=np.arange(2),
            position=np.zeros((2, 3)),
            quaternion=np.array([[0, 0, 0, 2], [0, 0, 0, -2]], np.float32),
        )
        b = dict(a, quaternion=np.array([[0, 0, 0, -1], [0, 0, 0, 1]], np.float32))
        self.assertEqual(pose_difference(a, b)["orientation_rms_deg"], 0.0)

    def test_reset_reproduces_corrected_chain_and_preserves_connectivity(self):
        from solvers.newton import SpiRob

        robot = SpiRob(stiffness=1e6, integration="implicit", substeps=16)

        def advance():
            for _ in range(3):
                robot.applied_tensions = np.array([3.0, 0, 0, 0, 0, 0])
                robot.advance_frame()
            return robot.state_0.body_q.numpy().copy()

        first = advance()
        robot.reset()
        np.testing.assert_array_equal(first, advance())
        p, q = first[:, :3], first[:, 3:]
        from rotations import rotate

        offset = np.tile([0.0, 0.0, robot.segment_length / 2], (robot.n, 1))
        top = p + rotate(q, offset)
        bottom = p - rotate(q, offset)
        np.testing.assert_allclose(top[0], 0, atol=1e-7)
        np.testing.assert_allclose(top[1:], bottom[:-1], atol=1e-7)

    def test_old_configs_remain_legacy_and_new_defaults_select_implicit(self):
        cfg = load_config(ROOT / "configs/default.json")
        self.assertEqual(cfg["solver"]["integration"], "implicit")
        cfg["solver"].pop("integration")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.json"
            path.write_text(json.dumps(cfg))
            self.assertEqual(load_config(path)["solver"]["integration"], "xpbd_legacy")
            path.write_text(
                json.dumps(
                    {"constitutive": "linear", "model_parameters": {"stiffness": 1e6}}
                )
            )
            self.assertEqual(load_config(path)["solver"]["integration"], "xpbd_legacy")
            path.write_text(
                json.dumps(
                    {
                        "constitutive": "linear",
                        "model_parameters": {
                            "stiffness": 1e6,
                            "integration": "implicit",
                        },
                    }
                )
            )
            loaded = load_config(path)
            self.assertEqual(loaded["solver"]["integration"], "implicit")
            self.assertNotIn("integration", loaded["robot"])
        cfg["solver"]["integration"] = "typo"
        with self.assertRaises(ValueError):
            validate_runtime(cfg)

    def test_fit_cli_forwards_explicit_integrator(self):
        from fit import main

        with patch("solvers.fit_newton.main") as fit:
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(ROOT / "configs/maxwell.json"),
                    "--integration",
                    "xpbd_legacy",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(
                fit.call_args.kwargs["robot_options"]["integration"], "xpbd_legacy"
            )


if __name__ == "__main__":
    unittest.main()
