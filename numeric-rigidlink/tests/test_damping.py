import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from click.testing import CliRunner
from spirob.config import load_config, overdamped_parameters, validate_runtime
from spirob.paths import ROOT
from spirob.materials.joint import JointMaterial


class DampingTests(unittest.TestCase):
    def test_defaults_and_legacy_settings_preserved(self):
        cfg = load_config(ROOT / "configs/default.json")
        self.assertEqual(cfg["solver"]["velocity_annealing_rate_s_inv"], 10.0)
        self.assertEqual(cfg["solver"]["joint_damping"], 0.15)
        cfg = load_config(ROOT / "configs/overdamped.json")
        self.assertEqual(overdamped_parameters(cfg)["damping_time_s"], 0.08)
        cfg["solver"].pop("damping_time_s")
        cfg["plasticity"]["damping_time_s"] = 0.0
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "config.json"
            p.write_text(json.dumps(cfg))
            new = load_config(p)
        self.assertEqual(new["solver"]["damping_time_s"], 0.0)
        self.assertNotIn("damping_time_s", new["plasticity"])

    def test_zero_dashpot_has_finite_elastic_limit(self):
        args = dict(
            branch_ratio=0.0,
            relaxation_time_s=1.0,
            yield_angle_deg=(5, 5, 5),
            plastic_rate_s_inv=0.0,
        )
        zero = JointMaterial(np.ones((1, 3)), 0.01, damping_time_s=0.0, **args)
        damped = JointMaterial(np.ones((1, 3)), 0.01, damping_time_s=0.08, **args)
        load = np.array([[0.04, 0.0, 0.0]])
        from rotations import rotation_log

        q = zero.advance(zero.reference.copy(), load)
        np.testing.assert_allclose(rotation_log(q), load, atol=1e-12)
        qd = damped.advance(damped.reference.copy(), load)
        np.testing.assert_allclose(rotation_log(qd), load / 9, atol=1e-12)

    def test_invalid_damping_rejected(self):
        for file, key in (
            ("default.json", "joint_damping"),
            ("default.json", "velocity_annealing_rate_s_inv"),
            ("overdamped.json", "damping_time_s"),
        ):
            for value in (-1.0, float("inf"), float("nan"), True, "zero"):
                with self.subTest(key=key, value=value):
                    cfg = load_config(ROOT / "configs" / file)
                    cfg["solver"][key] = value
                    with self.assertRaises(ValueError):
                        validate_runtime(cfg)

    def test_zero_values_reach_both_fitters(self):
        from fit import main

        with patch("solvers.fit_newton.main") as fit:
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(ROOT / "configs/maxwell.json"),
                    "--annealing-rate",
                    "0",
                    "--joint-damping",
                    "0",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(
                fit.call_args.kwargs["robot_options"]["velocity_annealing_rate_s_inv"],
                0.0,
            )
            self.assertEqual(
                fit.call_args.kwargs["robot_options"]["joint_damping"], 0.0
            )
        with patch("solvers.fit_rotational.main") as fit:
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(ROOT / "configs/overdamped.json"),
                    "--input",
                    str(ROOT),
                    "--damping-time-s",
                    "0",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(
                fit.call_args.kwargs["base_parameters"]["damping_time_s"], 0.0
            )

    def test_joint_warm_start_does_not_restore_old_damping(self):
        from solvers import fit_rotational as case12
        from spirob.data import Cycle
        from simulation import default_parameters

        t = np.array([0.0, 0.1, 0.2])
        loads = np.zeros((3, 6))
        pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.001]])
        q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
        cycles = [Cycle(1, t, loads, pos, q), Cycle(2, t + 0.2, loads, pos, q)]
        parameters = default_parameters()
        parameters["damping_time_s"] = 0.0
        warm = (
            ROOT
            / "output/hysteresis/spirob12-tendon-gains50-20261204T032138Z/sliding/fit.json"
        )
        captured = {}

        def stop(*training):
            captured.update(training[4])
            raise RuntimeError("stop-before-search")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(case12, "replay_input", return_value=("test", 1, cycles)),
            patch.object(case12, "initialize", side_effect=stop),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop-before-search"):
                case12.main(
                    [
                        directory,
                        "--output",
                        str(Path(directory) / "fit"),
                        "--warm-start",
                        str(warm),
                        "--variant",
                        "joint-bending",
                    ],
                    base_parameters=parameters,
                )
        self.assertEqual(captured["damping_time_s"], 0.0)

    def test_saved_zero_damping_roundtrip(self):
        from run import main

        for file, flags, prefix, keys in (
            (
                "default.json",
                ["--annealing-rate", "0", "--joint-damping", "0"],
                "linear",
                ("velocity_annealing_rate_s_inv", "joint_damping"),
            ),
            (
                "overdamped.json",
                ["--damping-time-s", "0"],
                "overdamped",
                ("damping_time_s",),
            ),
        ):
            with tempfile.TemporaryDirectory() as directory:
                result = CliRunner().invoke(
                    main,
                    [
                        "--config",
                        str(ROOT / "configs" / file),
                        *flags,
                        "--duration",
                        ".02",
                        "--output",
                        directory,
                        "--no-states",
                    ],
                )
                self.assertEqual(result.exit_code, 0, result.output)
                cfg = load_config(Path(directory) / f"{prefix}.json")
                for key in keys:
                    self.assertEqual(cfg["solver"][key], 0.0)
                effective = load_config(Path(directory) / f"{prefix}_config.json")
                for key in keys:
                    self.assertEqual(effective["solver"][key], 0.0)


if __name__ == "__main__":
    unittest.main()
