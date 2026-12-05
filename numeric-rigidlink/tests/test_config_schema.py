import csv
import json
from pathlib import Path
import tempfile
import unittest
from click.testing import CliRunner
import numpy as np
from run import main
from spirob.config import load_config, overdamped_parameters
from spirob.data import (
    ExperimentRow,
    EXPERIMENT_SCHEMA,
    read_experiment_rows,
    write_experiment_rows,
    JOINT_STATE_SCHEMA,
    simulation_schema,
)
from spirob.materials.plastic import AngularPlasticity
from spirob.paths import ROOT


class ConfigSchemaTests(unittest.TestCase):
    def test_default_directory_and_cli_overrides(self):
        cfg = load_config(ROOT / "configs")
        self.assertEqual(cfg["solver"]["name"], "newton")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cfg = load_config(ROOT / "configs/overdamped.json")
            cfg["run"] = {"duration": 0.02}
            cfg["plasticity"] = {"model": "none"}
            (directory / "default.json").write_text(json.dumps(cfg))
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(directory),
                    "--duration",
                    ".05",
                    "--output",
                    str(directory / "result"),
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            saved = json.loads(
                (directory / "result/overdamped_config.json").read_text()
            )
            self.assertEqual(saved["run"]["duration"], 0.05)
            self.assertEqual(saved["solver"]["name"], "overdamped")
            rows = list(
                JOINT_STATE_SCHEMA.read(
                    directory / "result/overdamped_joint_states.csv"
                )
            )
            self.assertEqual(len(rows), 4 * 19)

    def test_raw_experiment_row_roundtrip_and_exact_column_contract(self):
        row = ExperimentRow(
            "run",
            "complete",
            1,
            0.1,
            0.1,
            1795316682637327021,
            "world",
            "arm_tip",
            0.1,
            0.2,
            -0.3,
            0.0,
            0.0,
            0.0,
            1.0,
            "tendon_1",
            0.1,
            1.0,
            "kgf",
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            write_experiment_rows(path, [row])
            self.assertEqual(list(read_experiment_rows(path)), [row])
            with path.open() as stream:
                self.assertEqual(
                    tuple(next(csv.reader(stream))), EXPERIMENT_SCHEMA.columns
                )
            self.assertEqual(
                list(read_experiment_rows(path))[0].ros_stamp_ns, 1795316682637327021
            )
            path.write_text(
                path.read_text().replace("run_id,run_status", "run_status,run_id")
            )
            with self.assertRaises(ValueError):
                list(read_experiment_rows(path))
        schema = simulation_schema(6, 20)
        self.assertEqual(len(schema.columns), 156)

    def test_legacy_advanced_fit_loading_and_typo_rejection(self):
        path = (
            ROOT
            / "output/hysteresis/spirob12-tendon-gains50-20261204T032138Z/sliding/fit.json"
        )
        if not path.exists():
            self.skipTest("Historical fit output is not installed")
        cfg = load_config(path)
        raw = json.loads(path.read_text())["material_and_robot"]
        params = overdamped_parameters(cfg)
        for key, value in raw.items():
            if key == "geometry_file" and not Path(value).is_file():
                self.assertEqual(Path(params[key]), ROOT / "assets" / Path(value).name)
                self.assertTrue(Path(params[key]).is_file())
            else:
                self.assertEqual(params[key], value, key)
        cfg["mechanics"]["typo_parameter"] = 1
        with self.assertRaisesRegex(ValueError, "typo_parameter"):
            overdamped_parameters(cfg)

    def test_legacy_newton_metadata_uses_actual_torsion_and_plasticity(self):
        from spirob.config import from_legacy_newton

        raw = {
            "constitutive": "linear",
            "model_parameters": {"stiffness": 1e6, "twist_stiffness": 1e6},
            "elasticity": {"joint_twist_stiffness_nm_rad": [0.01] * 19},
            "plasticity": {"model": "angular", "yield_angle_deg": [2.0, 2.0, 8.0]},
        }
        cfg = from_legacy_newton(raw)
        self.assertEqual(cfg["mechanics"]["twist_stiffness"], [0.01] * 19)
        self.assertEqual(cfg["plasticity"], raw["plasticity"])

    def test_fit_config_selects_initial_parameters_and_rejects_extra_branches(self):
        from fit import main as fit_cli
        from unittest.mock import patch

        cfg = load_config(ROOT / "configs/maxwell.json")
        cfg["elasticity"]["youngs_modulus_pa"] = 2e6
        cfg["viscoelasticity"].update(branch_stiffness=[3e5], relaxation_time=[2.0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(cfg))
            with patch("solvers.fit_newton.main") as fit:
                result = CliRunner().invoke(fit_cli, ["--config", str(path)])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(
                    fit.call_args.kwargs["fit_options"]["initial"], [2e6, 3e5, 2.0]
                )
            cfg["viscoelasticity"]["branch_stiffness"] = [1e5, 2e5]
            path.write_text(json.dumps(cfg))
            result = CliRunner().invoke(fit_cli, ["--config", str(path)])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("one Maxwell branch", result.output)

    def test_legacy_cycle_report_exports_and_units(self):
        from visualization.plots import STAT_HEADER, cycle_stats, Cycle

        cycle = Cycle(
            1,
            np.array([0.0, 1.0, 2.0]),
            np.column_stack(([0.0, 1.0, 0.0], np.zeros((3, 5)))),
            np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.001, 0.0, 0.0]]),
            np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)),
        )
        stats = cycle_stats(cycle, cycle, 1)
        self.assertEqual(len(stats), len(STAT_HEADER))
        self.assertEqual(stats[3], 1.0)
        self.assertEqual(stats[6], 1.0)
        self.assertEqual(stats[9], 0.5)

    def test_angular_plasticity_optional_and_signed(self):
        material = AngularPlasticity(
            (3, 3), 0.01, yield_angle_deg=(5, 5, 5), plastic_rate_s_inv=2.0
        )
        angles = np.array([[0.02, 0, 0], [0.2, 0, 0], [-0.2, 0, 0]])
        for _ in range(100):
            material.update(angles)
        self.assertEqual(material.reference[0, 0], 0.0)
        self.assertGreater(material.reference[1, 0], 0.0)
        self.assertLess(material.reference[2, 0], 0.0)
        material.reset()
        np.testing.assert_array_equal(material.reference, 0.0)

    def test_unknown_config_sections_and_unsupported_laws_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"schema_version":1,"typo":{}}')
            with self.assertRaisesRegex(ValueError, "typo"):
                load_config(path)
        result = CliRunner().invoke(
            main,
            [
                "--config",
                str(ROOT / "configs/maxwell.json"),
                "--plasticity",
                "rotational",
                "--output",
                "/tmp/spirob-invalid-law",
            ],
        )
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("historical rotational fits require", result.output)


if __name__ == "__main__":
    unittest.main()
