"""Exercise APRH with the real Rig loop and synthetic load and pose feedback."""

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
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
    def test_unbounded_homing_publishes_baseline_and_stops_at_home(self):
        rig, clock, records, commands = feedback_rig()
        samples = []
        with patch("homing.time.monotonic", side_effect=lambda: clock[0]):
            APRH["home"](rig, library=[(0, 0.30)], publish=samples.append,
                         **dict(SETTINGS, max_pulses=None, max_seconds=None))
        self.assertEqual([sample["cycle"] for sample in samples], [0, 1, 2])
        self.assertEqual(records[-1]["kind"], "result")
        self.assertIsNone(records[0]["max_pulses"])
        self.assertIsNone(records[0]["max_seconds"])
        np.testing.assert_allclose(commands[-1], BASE)

    def test_interrupt_during_unbounded_homing_restores_baseline(self):
        rig, clock, _, commands = feedback_rig()
        hold = rig.hold

        def interrupt_after_loading(target, phase, **kwargs):
            result = hold(target, phase, **kwargs)
            if phase == "pulse":
                raise KeyboardInterrupt
            return result

        rig.hold = interrupt_after_loading
        with patch("homing.time.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(RuntimeError, "Interrupted by operator"):
                APRH["home"](rig, library=[(0, 0.30)],
                             **dict(SETTINGS, max_pulses=None, max_seconds=None))
        np.testing.assert_allclose(commands[-1], BASE)

    def test_training_samples_all_peaks_and_warm_start_uses_saved_prediction(self):
        library = [(0, 0.30), (1, 0.30)]
        policy = APRH["PulsePolicy"](library)
        rig, clock, records, commands = feedback_rig(starting_mm=2)
        with patch("homing.time.monotonic", side_effect=lambda: clock[0]):
            APRH["home"](rig, library=library, policy=policy, train=True, **SETTINGS)
        self.assertEqual(records[-1]["samples"], [2, 2])
        np.testing.assert_allclose(commands[-1], BASE)

        with TemporaryDirectory() as directory:
            model = Path(directory) / "aprh_model.npz"
            protocol = [0.35, 0.6, 5, 8, 1, 1]
            policy.save(model, protocol)
            warmed = APRH["PulsePolicy"](library)
            warmed.load(model, protocol)
            with self.assertRaisesRegex(ValueError, "different"):
                warmed.load(model, [0.35, 0.6, 10, 8, 1, 1])

        index, _, predicted = warmed.choose(np.array([2.4, 0, 0, 0]), np.ones(2, dtype=bool))
        self.assertEqual(index, 0)
        self.assertLess(predicted[0], 0)

    def test_higher_peak_requires_two_completed_responses_at_lower_peak(self):
        policy = APRH["PulsePolicy"]([(0, 0.30), (0, 0.45), (0, 0.60)])
        before = np.array([3.0, 0, 0, 0])
        after = np.array([2.5, 0, 0, 0])
        high_only = np.array([False, True, True])
        for _ in range(2):
            self.assertIsNone(policy.choose(before, high_only))
            index, features, _ = policy.choose(before, np.ones(3, dtype=bool))
            self.assertEqual(index, 0)
            policy.update(index, features, before, after)
        self.assertEqual(policy.choose(before, high_only)[0], 1)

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
