import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class RunTests(unittest.TestCase):
    def test_generated_force_profile_uses_newtons(self):
        from spirob.data import read_command_csv

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "force.csv"
            subprocess.run([sys.executable, "-m", "actuation.make_actuation",
                            "0", "0", "1", "0", "0", "--out", str(path)],
                           check=True, stdout=subprocess.DEVNULL)
            commands = read_command_csv(path.read_bytes(), 6, {})
            self.assertEqual(commands[:, 1].max(), 1.0)
            self.assertFalse(commands[:, 2:].any())

    def test_command_csv_pull_units(self):
        from spirob.data import read_command_csv

        content = b"time_s,tendon_1\n0,0\n1,1\n"
        actuator = {"mode": "routed", "max_pull": 0.06}
        self.assertEqual(read_command_csv(content, 1, actuator)[-1, 1], 1)
        actuator.update(input_units="legacy_normalized", legacy_command_scale=2)
        self.assertEqual(read_command_csv(content, 1, actuator)[-1, 1], 30)

    def test_routed_fit_rejected(self):
        from click.testing import CliRunner
        from fit import main

        result = CliRunner().invoke(main, ["--config", "configs/routed.json",
                                           "--constitutive", "maxwell"])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("requires force commands", result.output)

    def test_constitutive_selection_and_saved_configuration(self):
        with tempfile.TemporaryDirectory() as output:
            for law, flags in (("linear", ["--fixture", "post"]), ("maxwell", ["-C", "maxwell", "--branch-stiffness", "0.3"]),
                               ("fractional", ["--constitutive", "fractional", "--alpha", "0.4", "--tip-shape", "flat"])):
                if law == "maxwell":
                    flags += ["--relaxation-time", "2", "--tip-shape", "round"]
                # The linear fixture run must survive the full 0.5 s ramp and a hold.
                duration = "1.0" if law == "linear" else "0.01"
                subprocess.run([sys.executable, "run.py", "--config", "configs/routed.json", *flags, "--duration", duration, "--output", output],
                               check=True, stdout=subprocess.DEVNULL)
                config = json.loads((Path(output) / f"{law}.json").read_text())
                self.assertEqual(config["constitutive"], law)
                self.assertEqual(config["routed_actuation"]["fixture"], "post" if law == "linear" else "none")
                self.assertEqual(config["routed_actuation"]["tip_shape"], {"linear": "procedural", "maxwell": "round", "fractional": "flat"}[law])
                self.assertEqual(config["model_parameters"]["links"], 20)
                self.assertEqual(config["model_parameters"]["poisson_ratio"], 0.5)
                self.assertEqual(config["actuation"]["units"], "mm")
                self.assertTrue((Path(output) / f"{law}.csv").exists())
                if law == "linear":
                    with (Path(output) / "linear.csv").open() as stream:
                        rows = list(csv.DictReader(stream))
                    from spirob.geometry import read_link_geometry
                    lengths, _, _ = read_link_geometry()
                    proximal = 0.0
                    for i, length in enumerate(lengths):
                        self.assertAlmostEqual(float(rows[0][f"link_{i:02d}_z_m"]),
                                               proximal - length / 2, places=6)
                        proximal -= length
                    self.assertAlmostEqual(float(rows[0]["tip_z_m"]), -sum(lengths), places=6)
                    self.assertAlmostEqual(float(rows[-1]["time_s"]), 1.0)
                    self.assertTrue(all(math.isfinite(float(value)) for row in rows for value in row.values()))
                    self.assertGreater(max(float(row["tension_1_N"]) for row in rows), 0)
                    self.assertGreater(max(abs(float(row["tip_x_m"])) for row in rows), 0.001)
                if law == "maxwell":
                    self.assertEqual(config["material_parameters"]["branch_stiffness"], [0.3])
                if law == "fractional":
                    self.assertEqual(config["material_parameters"]["alpha"], 0.4)


if __name__ == "__main__":
    unittest.main()
