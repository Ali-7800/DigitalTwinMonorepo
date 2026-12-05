import unittest
from unittest.mock import Mock

import numpy as np

from simulation import TENDON_ORDER
from spirob.data import NEWTONS_PER_KGF
from visualization.debug_panel import TwinPanel


class TwinPanelTests(unittest.TestCase):
    def test_motor_input_and_feedback_follow_ring_order(self):
        view = Mock(model_viewer=None, sliders=[Mock(max=50)] * 6)
        view.actuation.data = None
        view.robot.applied_tensions = np.arange(6) * NEWTONS_PER_KGF
        panel = TwinPanel(view)
        state = panel.handle("start", {"tool": "continuous"})
        self.assertTrue(view.actuation.upload.disabled)
        motor = TENDON_ORDER[2]
        self.assertEqual(state["telemetry"]["loads"][motor], 2)
        levels = ["-1"] * 6
        levels[motor] = "1"
        panel.handle("control", dict(session=state["session"], maximum="1.5",
                                     decay=".1", levels=",".join(levels)))
        targets = panel.process()
        self.assertEqual(np.flatnonzero(targets).tolist(), [2])
        self.assertAlmostEqual(targets[2], 1.5 * NEWTONS_PER_KGF, places=2)
        panel.handle("stop", {})
        self.assertFalse(view.actuation.upload.disabled)
        self.assertIsNone(panel.process())
        with self.assertRaises(RuntimeError):
            panel.handle("control", {"session": state["session"]})
        view.actuation.data = np.zeros((1, 7))
        with self.assertRaises(RuntimeError):
            panel.handle("start", {"tool": "continuous"})
