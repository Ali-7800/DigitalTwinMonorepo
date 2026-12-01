import unittest
from unittest.mock import patch

from posture import Posture


class PostureTest(unittest.TestCase):
    def test_only_fresh_arm_poses_are_listed(self):
        posture = Posture()
        pose = (1, 2, 3, 0, 0, 0, 1)
        posture.receive(9, 0, "", "arm_tip", pose)
        posture.receive(9, 0, "", "table", pose)
        posture.receive(7, 0, "", "arm_stale", pose)
        with patch("posture.time.monotonic", return_value=10):
            self.assertEqual(posture.snapshot()["poses"], {"arm_tip": pose})
