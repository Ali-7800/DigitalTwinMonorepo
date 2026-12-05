"""Discrete SE(3) integration for physics-consistent strain reconstruction."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def integrate_strain_se3(
    kappa: np.ndarray,
    sigma: np.ndarray,
    station_s: np.ndarray,
    *,
    base_position_m: np.ndarray | None = None,
    base_orientation_quat_xyzw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate time-first Cosserat strain samples along arclength.

    ``kappa`` and ``sigma`` have shape ``(T, K, 3)``. Strains at station ``i``
    are used over interval ``[i, i+1]`` with a midpoint rotation update.
    """

    kappa = np.asarray(kappa, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    station_s = np.asarray(station_s, dtype=float)
    if kappa.shape != sigma.shape or kappa.ndim != 3 or kappa.shape[-1] != 3:
        raise ValueError("kappa and sigma must have matching shape (T, K, 3)")
    if kappa.shape[1] != len(station_s) or not np.all(np.diff(station_s) > 0):
        raise ValueError("station_s must match K and be strictly increasing")
    T, K, _ = kappa.shape
    base_position = (
        np.zeros((T, 3))
        if base_position_m is None
        else np.broadcast_to(base_position_m, (T, 3)).copy()
    )
    base_quaternion = (
        np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))
        if base_orientation_quat_xyzw is None
        else np.broadcast_to(base_orientation_quat_xyzw, (T, 4)).copy()
    )
    position = np.empty((T, K, 3), dtype=float)
    quaternion = np.empty((T, K, 4), dtype=float)
    position[:, 0] = base_position
    quaternion[:, 0] = base_quaternion
    for frame in range(T):
        rotation = Rotation.from_quat(base_quaternion[frame])
        for index, ds in enumerate(np.diff(station_s)):
            delta = Rotation.from_rotvec(kappa[frame, index] * ds)
            midpoint = rotation * Rotation.from_rotvec(kappa[frame, index] * ds * 0.5)
            position[frame, index + 1] = (
                position[frame, index] + midpoint.apply(sigma[frame, index]) * ds
            )
            rotation = rotation * delta
            quaternion[frame, index + 1] = rotation.as_quat()
    return position, quaternion
