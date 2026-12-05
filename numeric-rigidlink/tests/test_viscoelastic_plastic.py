import unittest

import numpy as np

from spirob.materials.joint import RotationalVEP
from rotations import rotation_log


class JointMaterialTests(unittest.TestCase):
    def test_subyield_recovery_and_signed_permanent_set(self):
        material = RotationalVEP(
            np.ones((3, 3)), 0.01, branch_ratio=0.8, relaxation_time_s=0.3,
            yield_angle_deg=(5, 5, 5), plastic_rate_s_inv=1.5, damping_time_s=0.05,
        )
        rotation = material.reference.copy()
        moments = np.zeros((3, 3))
        moments[:, 0] = [0.04, 0.2, -0.2]
        for _ in range(300):
            rotation = material.advance(rotation, moments)
        np.testing.assert_allclose(material.reference[0], [0, 0, 0, 1], atol=1e-12)
        self.assertGreater(rotation_log(material.reference)[1, 0], 0.1)
        self.assertLess(rotation_log(material.reference)[2, 0], -0.1)

        moments.fill(0.0)
        for _ in range(750):
            rotation = material.advance(rotation, moments)
        np.testing.assert_allclose(material.z, 0, atol=1e-5)
        np.testing.assert_allclose(rotation, material.reference, atol=1e-5)

