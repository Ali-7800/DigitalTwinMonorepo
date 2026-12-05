"""Joint stops stay referenced to physical bend, independently of plastic set."""

import numpy as np


def soft_targets(angles, joint_limit):
    start = 0.65 * joint_limit
    progress = np.clip((np.abs(angles) - start) / (joint_limit - start), 0.0, 1.0)
    smooth = progress * progress * (3.0 - 2.0 * progress)
    return -np.sign(angles) * (0.2 * joint_limit) * smooth
