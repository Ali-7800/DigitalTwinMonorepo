import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from spirob.paths import ROOT
from spirob.data import Cycle
from simulation import default_parameters
from experiments import damping_sensitivity as study


class SensitivityStudyTests(unittest.TestCase):
    def setUp(self):
        self.previous = study._CONTEXT
        protocol = json.loads(
            (ROOT / "experiments/damping_sensitivity_plan.json").read_text()
        )
        t = np.array([0.0, 0.05, 0.1])
        loads = np.zeros((3, 6))
        loads[1, 0] = 1.0
        cycles = [Cycle(1, t, loads, None, None), Cycle(2, t + 0.1, loads, None, None)]
        time = np.r_[t, t + 0.1]
        study._CONTEXT = dict(
            protocol=protocol,
            baseline_parameters=default_parameters(),
            cycles=cycles,
            tendon=1,
            registered=dict(
                time=time,
                cycle=np.array([1, 1, 1, 2, 2, 2]),
                position_mm=np.zeros((6, 3)),
                orientation=np.tile(np.eye(3), (6, 1, 1)),
            ),
        )

    def tearDown(self):
        study._CONTEXT = self.previous

    def test_short_zero_damping_evaluation_and_metrics(self):
        job = dict(
            backend="overdamped",
            law="rotational",
            damping_time_s=0.0,
            substeps=4,
            mode="frozen",
        )
        result = study.evaluate(job)
        self.assertTrue(result["finite"], result)
        self.assertTrue(np.isfinite(result["score"]))
        self.assertTrue(np.isfinite(result["validation_score"]))
        self.assertIn("area_cycle_2_N_mm", result)
        self.assertLess(result["quaternion_norm_error"], 1e-12)
        self.assertEqual(result["trace"]["clipped_load_values"], 0)

    def test_newton_target_reproduces_its_training_loss(self):
        job = dict(
            backend="newton",
            law="maxwell",
            annealing=10.0,
            joint_damping=0.15,
            substeps=64,
            parameters=[1e6, 1e5, 0.1],
            duration=0.05,
            mode="score",
        )
        target = study.newton_simulation(job)
        study._CONTEXT["newton_target"] = target
        result = study.evaluate(job)
        self.assertTrue(result["finite"], result)
        self.assertEqual(result["score"], 0.0)

    def test_selected_fit_exports_preserve_their_damping_condition(self):
        from experiments.analyze_damping_sensitivity import export_replay_configs
        from spirob.config import load_config, overdamped_parameters

        raw = {
            "material_and_robot": default_parameters(),
            "source": "/tmp/recorded-input",
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "fits").mkdir()
            (output / "protocol.json").write_text(
                json.dumps(study._CONTEXT["protocol"])
            )
            (output / "fits/od_seed42.json").write_text(
                json.dumps(
                    dict(
                        backend="overdamped",
                        parameters=[1.1e6, 0.4, 2.0, 4.0, 0.5],
                        damping_time_s=0.0,
                    )
                )
            )
            (output / "fits/newton_seed42.json").write_text(
                json.dumps(
                    dict(
                        backend="newton",
                        parameters=[1.1e6, 2e5, 0.2],
                        annealing=0.0,
                        joint_damping=0.0,
                    )
                )
            )
            self.assertEqual(export_replay_configs(output, raw), 2)
            cfg = load_config(output / "replay_configs/od_seed42.json")
            params = overdamped_parameters(cfg)
            self.assertEqual(params["damping_time_s"], 0.0)
            self.assertEqual(params["stiffness"], 1.1e6)
            cfg = load_config(output / "replay_configs/newton_seed42.json")
            self.assertEqual(cfg["solver"]["integration"], "xpbd_legacy")
            self.assertEqual(cfg["solver"]["velocity_annealing_rate_s_inv"], 0.0)
            self.assertEqual(cfg["solver"]["joint_damping"], 0.0)
            self.assertEqual(cfg["viscoelasticity"]["relaxation_time"], [0.2])
            self.assertTrue(Path(cfg["run"]["input"]).exists())
            fit_path = output / "fits/newton_seed42.json"
            corrected = json.loads(fit_path.read_text())
            corrected["integration"] = "implicit"
            fit_path.write_text(json.dumps(corrected))
            export_replay_configs(output, raw)
            cfg = load_config(output / "replay_configs/newton_seed42.json")
            self.assertEqual(cfg["solver"]["integration"], "implicit")
        self.assertEqual(raw["material_and_robot"]["damping_time_s"], 0.08)

    def test_baseline_manifest_detects_overwrite(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "output") as directory:
            root = Path(directory)
            p = root / "fit.json"
            p.write_text('{"value":1}')
            manifest = study.file_manifest(root, root / "new-study")
            study.verify_manifest(manifest)
            p.write_text('{"value":2}')
            with self.assertRaises(RuntimeError):
                study.verify_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
