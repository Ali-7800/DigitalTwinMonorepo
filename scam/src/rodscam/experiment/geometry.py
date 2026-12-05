"""Auditable geometric contact labels for calibrated fixed fixtures."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def _sphere_signed_distance(points: np.ndarray, fixture: dict[str, Any]) -> np.ndarray:
    center = np.asarray(fixture["center_world_m"], dtype=float)
    radius = float(fixture["radius_m"])
    return np.linalg.norm(points - center, axis=-1) - radius


def _cylinder_signed_distance(
    points: np.ndarray, fixture: dict[str, Any]
) -> np.ndarray:
    center = np.asarray(fixture["center_world_m"], dtype=float)
    quat = np.asarray(fixture["orientation_world_quat_xyzw"], dtype=float)
    local = Rotation.from_quat(quat).inv().apply((points - center).reshape(-1, 3))
    local = local.reshape(points.shape)
    radial = np.linalg.norm(local[..., :2], axis=-1) - float(fixture["radius_m"])
    axial = np.abs(local[..., 2]) - 0.5 * float(fixture["length_m"])
    outside = np.linalg.norm(
        np.stack([np.maximum(radial, 0), np.maximum(axial, 0)], axis=-1), axis=-1
    )
    inside = np.minimum(np.maximum(radial, axial), 0)
    return outside + inside


def _count_regions(mask: np.ndarray) -> np.ndarray:
    starts = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    return np.sum(starts, axis=1)


def derive_contact_labels(
    position_world_m: np.ndarray,
    station_s: np.ndarray,
    fixture: dict[str, Any] | None,
    *,
    arm_radius_m: float,
    tolerance_m: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive station contact from vision and sphere/cylinder geometry.

    Returns ``contact_mask``, ``contact_present``, ``primary_contact_s``, and
    ``multiple_contact``. No tendon signal participates in labeling.
    """

    positions = np.asarray(position_world_m, dtype=float)
    s = np.asarray(station_s, dtype=float)
    if fixture is None or fixture.get("type") in {None, "none", "free_space"}:
        mask = np.zeros(positions.shape[:2], dtype=bool)
        return (
            mask,
            np.zeros(len(positions), dtype=bool),
            np.full(len(positions), np.nan),
            np.zeros(len(positions), dtype=bool),
        )
    fixture_type = fixture.get("type")
    if fixture_type == "sphere":
        distance = _sphere_signed_distance(positions, fixture)
    elif fixture_type == "cylinder":
        distance = _cylinder_signed_distance(positions, fixture)
    else:
        raise ValueError(f"unsupported fixture type: {fixture_type!r}")
    clearance = distance - float(arm_radius_m)
    mask = clearance <= float(tolerance_m)
    present = np.any(mask, axis=1)
    primary = np.full(len(positions), np.nan)
    if np.any(present):
        closest = np.argmin(clearance[present], axis=1)
        primary[present] = s[closest]
    multiple = _count_regions(mask) > 1
    return mask, present, primary, multiple
