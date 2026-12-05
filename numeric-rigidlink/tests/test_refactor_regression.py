"""Numerical references were captured before any source edits on 2026-12-04."""

import hashlib
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/refactor"


class RefactorRegressionTests(unittest.TestCase):
    def test_all_completed_fits_preserve_pose_and_internal_states(self):
        from solvers.overdamped import OverdampedSpiRob
        from spirob.config import load_config, from_legacy_fit, overdamped_parameters

        meta = json.loads((FIXTURE / "cases.json").read_text())
        with np.load(FIXTURE / "overdamped.npz") as gold:
            for case in meta["fits"]:
                with self.subTest(fit=case["path"]):
                    path = ROOT / case["path"]
                    raw = {
                        "material_and_robot": case["parameters"],
                        "replay_substeps": case["substeps"],
                        "active_tendon": case["active_tendon"],
                    }
                    cfg = load_config(path) if path.exists() else from_legacy_fit(raw)
                    cfg["robot"]["geometry_file"] = str(
                        ROOT / "assets/taper_arm_geometry_joint.csv"
                    )
                    robot = OverdampedSpiRob(
                        **overdamped_parameters(cfg), substeps=cfg["solver"]["substeps"]
                    )
                    frames = []
                    for frame in range(25):
                        forces = np.zeros(6)
                        forces[raw.get("active_tendon", 5) - 1] = (
                            max(0, 1 - abs(frame - 8) / 8) * 18
                        )
                        robot.advance_frame(
                            np.tile(forces, (cfg["solver"]["substeps"], 1))
                        )
                        frames.append(
                            np.r_[
                                robot.ends.ravel(),
                                robot.orientation.ravel(),
                                robot.material.reference.ravel(),
                                robot.material.strain.ravel(),
                                robot.material.z.ravel(),
                            ]
                        )
                    np.testing.assert_array_equal(frames, gold[case["key"]])

    def test_cpu_newton_trajectories_unchanged_with_recording(self):
        import warp as wp
        from spirob.materials import Linear, GeneralizedMaxwell, FractionalKelvinVoigt
        from solvers.newton import SpiRob, ViscoelasticSpiRob
        from spirob.recording import StateRecorder

        wp.set_device("cpu")
        with np.load(FIXTURE / "newton.npz") as gold:
            for law in ("linear", "maxwell", "fractional"):
                with self.subTest(law=law):
                    geometry = SpiRob(stiffness=1e6)
                    if law == "linear":
                        factory = Linear
                    elif law == "maxwell":
                        factory = lambda shape, dt: GeneralizedMaxwell(
                            shape,
                            dt,
                            2
                            * np.array([1e5, 2e5])[:, None]
                            / geometry.bending_compliance,
                            [0.1, 1.0],
                        )
                    else:
                        factory = lambda shape, dt: FractionalKelvinVoigt(
                            shape, dt, 2e4 / geometry.bending_compliance, 0.4, 2.0
                        )
                    robot = ViscoelasticSpiRob(stiffness=1e6, material_factory=factory)
                    poses = []
                    recorder = StateRecorder()
                    for frame in range(19):
                        if frame:
                            robot.applied_tensions = (
                                np.array(
                                    [max(0, 1 - abs(frame - 8) / 8), 0, 0, 0, 0, 0.0]
                                )
                                * 3
                            )
                            robot.advance_frame()
                        recorder(robot.sim_time, robot, robot.applied_tensions)
                        poses.append(
                            robot.state_0.body_q.numpy()[robot.body_indices].copy()
                        )
                    np.testing.assert_array_equal(poses, gold[law])
                    self.assertTrue(
                        np.isfinite(recorder.arrays()["surface_strain"]).all()
                    )

    def test_consolidated_fitter_replay_preserves_both_legacy_laws(self):
        import warp as wp
        from solvers.fit_newton import simulate_viscoelastic

        wp.set_device("cpu")
        command = np.array(
            [[0.0, 0, 0, 0, 0, 0, 0], [0.05, 2, 0, 0, 0, 0, 0], [0.1, 0, 0, 0, 0, 0, 0]]
        )
        with np.load(FIXTURE / "fitting.npz") as gold:
            for law, parameters in (
                ("maxwell", [1e6, 1e5, 1.0]),
                ("fractional", [1e6, 1e5, 0.3]),
            ):
                time, tip = simulate_viscoelastic(
                    np.array(parameters), command, 0.1, 64, law=law
                )
                np.testing.assert_array_equal(time, gold[law + "_time"])
                np.testing.assert_array_equal(tip, gold[law + "_tip"])

    def test_real_replay_and_diagnostics_do_not_change_behavior(self):
        from spirob.config import load_config, overdamped_parameters
        from simulation import replay_input, simulate
        from spirob.recording import StateRecorder

        meta = json.loads((FIXTURE / "cases.json").read_text())
        path = ROOT / meta["real_fit"]
        if not path.exists():
            self.skipTest("Historical output is not installed")
        raw = json.loads(path.read_text())
        if not Path(raw["source"]).exists():
            self.skipTest("External experimental source is not installed")
        cfg = load_config(path)
        _, _, cycles = replay_input(Path(cfg["run"]["input"]))
        frames = []
        recorder = StateRecorder()
        result, change, clipped = simulate(
            cycles,
            overdamped_parameters(cfg),
            cfg["solver"]["substeps"],
            record_frame=lambda t, e, q: frames.append(np.r_[t, e.ravel(), q]),
            record_state=recorder,
        )
        with np.load(FIXTURE / "overdamped.npz") as gold:
            np.testing.assert_array_equal(frames, gold["real_frames"])
            np.testing.assert_array_equal(change, gold["real_change"])
            np.testing.assert_array_equal(
                np.concatenate(
                    [
                        np.column_stack((c.time, c.tensions, c.position, c.quaternion))
                        for c in result
                    ]
                ),
                gold["real_pose"],
            )
        self.assertEqual(clipped, meta["clipped"])
        self.assertEqual(len(recorder.frames), 9541)

    def test_existing_fitted_results_are_preserved(self):
        if not (ROOT / "output/hysteresis").exists():
            self.skipTest("Historical output is not installed")
        manifest = json.loads((FIXTURE / "original_outputs.json").read_text())
        for name, stats in manifest.items():
            path = ROOT / name
            self.assertTrue(path.exists(), name)
            self.assertEqual(path.stat().st_size, stats["size"], name)
            self.assertEqual(path.stat().st_mtime_ns, stats["mtime_ns"], name)
            if "sha256" in stats:
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(), stats["sha256"], name
                )


if __name__ == "__main__":
    unittest.main()
