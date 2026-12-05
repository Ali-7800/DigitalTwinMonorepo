import unittest

import numpy as np

from solvers.fit_newton import displacement
from fitting.observations import read_tip
from solvers.newton import SpiRob


class FitTests(unittest.TestCase):
    def test_tip_displacement_and_density(self):
        content = (b"body,cycle_elapsed_s,x_m,y_m,z_m\n"
                   b"arm_tip,0,1,2,3\narm_base,0,0,0,0\narm_tip,1,1,5,7\n")
        times, tip = read_tip(content)
        np.testing.assert_array_equal(times, [0, 1])
        np.testing.assert_allclose(displacement(tip), [0, 5])
        robot = SpiRob()
        expected = 172.5 * np.pi * (robot.radii**2 - robot.inner_radii**2) * robot.segment_lengths
        np.testing.assert_allclose(robot.model.body_mass.numpy()[robot.body_indices], expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
