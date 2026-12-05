"""Run-relative pose and cycle statistics."""

import numpy as np
from spirob.geometry import MAX_TENDON_FORCE_N


def cycle_coordinates(cycle, reference, tendon):
    position = np.linalg.norm(cycle.position - reference.position[0], axis=1) * 1000
    # Absolute quaternion dot product removes quaternion sign flips.
    q = cycle.quaternion
    q0 = reference.quaternion[0]
    cos_half = np.abs(q @ q0) / (np.linalg.norm(q, axis=1) * np.linalg.norm(q0))
    rotation = np.degrees(2 * np.arccos(np.clip(cos_half, 0, 1)))
    return cycle.tensions[:, tendon - 1], position, rotation


def cycle_stats(cycle, reference, tendon):
    force, position, rotation = cycle_coordinates(cycle, reference, tendon)
    # Close the curve to define a signed integral even if the endpoints differ.
    # Tip displacement is not conjugate to tendon force, so this is not energy.
    dx = np.diff(position, append=position[0])
    mean_force = (force + np.roll(force, -1)) / 2
    return (
        len(force),
        cycle.time[-1] - cycle.time[0],
        np.min(force),
        np.max(force),
        position[0],
        position[-1],
        np.max(position),
        rotation[-1],
        np.max(rotation),
        abs(np.dot(dx, mean_force)),
        np.count_nonzero((force < 0) | (force > MAX_TENDON_FORCE_N)),
    )


STAT_HEADER = (
    "samples",
    "duration_s",
    "min_force_N",
    "peak_force_N",
    "start_displacement_mm",
    "end_displacement_mm",
    "peak_displacement_mm",
    "end_rotation_deg",
    "peak_rotation_deg",
    "closed_loop_area_N_mm",
    "active_samples_outside_0_50_N",
)
