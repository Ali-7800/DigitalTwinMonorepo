"""Ideal force-controlled tendon moments in the legacy coordinate convention."""

import numpy as np


def ideal_tendon_efforts(tensions, tendon_angles, radii, dof_indices, dof_count):
    tx = np.dot(tensions, np.cos(tendon_angles))
    ty = np.dot(tensions, np.sin(tendon_angles))
    forces = np.zeros(dof_count, dtype=np.float32)
    for joint in range(1, len(radii)):
        radius = 0.5 * (radii[joint - 1] + radii[joint]) * 0.8
        forces[dof_indices[2 * (joint - 1)]] = radius * ty
        forces[dof_indices[2 * (joint - 1) + 1]] = -radius * tx
    return forces
