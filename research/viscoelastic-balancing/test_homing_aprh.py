"""Exercise APRH with the real Rig loop and synthetic load and pose feedback."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import click
import numpy as np
from scipy.spatial.transform import Rotation

from homing import BASE, Rig


APRH = runpy.run_path(Path(__file__).with_name("homing-APRH.py"))
SETTINGS = dict(max_seconds=30, max_pulses=4, pulse_hold=0.35, dwell=0.6,
                pos_tol=5, tilt_tol=8, drift_mm=1, drift_deg=1)


def feedback_rig(*, stalled_peak=False, starting_mm=12):
    clock = [0.0]
    force = BASE.copy()
    position = [starting_mm]
    peak = BASE.copy()
    records, commands = [], []
    flipped = Rotation.from_euler("x", 180, degrees=True).as_quat()

    def command(target, *_):
        commands.append(target)
        before = force.copy()
        force[:] = target
        if stalled_peak:
            force[:] = np.minimum(force, 0.20)
        np.maximum(peak, force, out=peak)
        if np.any(before > BASE) and np.allclose(force, BASE, atol=1e-10, rtol=0):
            position[0] -= 25 * (peak[0] - BASE[0])
            peak[:] = BASE

    def spin(dt):
        clock[0] += dt
        rig.stamp = clock[0]
        # Alternate the reported normal sign like a planar mocap marker.
        axis = flipped if len(commands) % 2 else [0, 0, 0, 1]
        rig.pose = np.r_[[position[0], 0, -200], axis]

    controller = SimpleNamespace(ready=lambda: True, command=command,
                                 pid_status=lambda: [(value,) for value in force])
    rig = Rig(controller, spin, records.append, 0.80, report=lambda *_args, **_kwargs: None)
    return rig, clock, records, commands


class APRHTest(unittest.TestCase):
    def test_learns_and_updates_only_after_return(self):
        rig, clock, records, commands = feedback_rig()
        library = APRH["make_library"]([(0, 0.30, 0.50)], 3)
        with patch("homing.time.monotonic", side_effect=lambda: clock[0]):
            APRH["home"](rig, library=library, **SETTINGS)
        responses = [row for row in records if row["kind"] == "aprh_response"]
        self.assertGreaterEqual(len(responses), 2)
        self.assertTrue(all(row["motor"] == 0 for row in responses))
        self.assertGreater(responses[0]["before_score"], responses[-1]["after_score"])
        self.assertEqual(records[-1]["kind"], "result")
        self.assertLessEqual(records[-1]["position_mm"], 5)
        self.assertLessEqual(records[-1]["tilt_deg"], 8)
        np.testing.assert_allclose(commands[-1], BASE)
        self.assertTrue(all(np.count_nonzero(np.abs(np.asarray(cmd) - BASE) > 1e-9) <= 1
                            for cmd in commands))

    def test_incomplete_pulse_is_released_without_training(self):
        rig, clock, records, commands = feedback_rig(stalled_peak=True)
        with patch("homing.time.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(RuntimeError, "budget reached at baseline"):
                APRH["home"](rig, library=APRH["make_library"]([], 3),
                             **dict(SETTINGS, max_pulses=1))
        self.assertIn("aprh_incomplete_pulse", [row["kind"] for row in records])
        self.assertNotIn("aprh_response", [row["kind"] for row in records])
        np.testing.assert_allclose(commands[-1], BASE)

    def test_already_home_and_rejects_bad_bounds(self):
        rig, clock, records, commands = feedback_rig(starting_mm=2)
        with patch("homing.time.monotonic", side_effect=lambda: clock[0]):
            APRH["home"](rig, library=APRH["make_library"]([], 3), **SETTINGS)
        self.assertEqual(records[-1]["pulses"], 0)
        np.testing.assert_allclose(commands, np.tile(BASE, (len(commands), 1)))
        with self.assertRaises(click.UsageError):
            APRH["make_library"]([(0, 0.30, 0.80)], 3)


if __name__ == "__main__":
    unittest.main()
