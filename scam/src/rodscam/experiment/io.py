"""Import synchronized hardware exports into the canonical episode schema."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .geometry import derive_contact_labels
from .schema import EpisodeData, validate_episode


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "time_s" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a time_s column")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError(f"{path} must contain at least two samples")
    result: dict[str, np.ndarray] = {}
    for name in reader.fieldnames:
        try:
            result[name] = np.asarray([float(row[name]) for row in rows], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"column {name!r} in {path} must be numeric") from exc
    if not np.all(np.diff(result["time_s"]) > 0):
        raise ValueError(f"timestamps in {path} must be strictly increasing")
    return result


def _numbered_matrix(
    columns: dict[str, np.ndarray], expression: str, label: str
) -> np.ndarray:
    pattern = re.compile(expression)
    matched: list[tuple[int, str]] = []
    for name in columns:
        found = pattern.fullmatch(name)
        if found:
            matched.append((int(found.group(1)), name))
    matched.sort()
    if not matched or [index for index, _ in matched] != list(range(len(matched))):
        raise ValueError(f"missing or non-contiguous {label} columns")
    return np.stack([columns[name] for _, name in matched], axis=1)


def _vision_arrays(columns: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    position_components = []
    quaternion_components = []
    station = 0
    while f"p{station}_x_m" in columns:
        p_names = [f"p{station}_{axis}_m" for axis in "xyz"]
        q_names = [f"q{station}_{axis}" for axis in "xyzw"]
        if not all(name in columns for name in p_names + q_names):
            raise ValueError(f"vision station {station} is incomplete")
        position_components.append(
            np.stack([columns[name] for name in p_names], axis=1)
        )
        quaternion_components.append(
            np.stack([columns[name] for name in q_names], axis=1)
        )
        station += 1
    if station < 2:
        raise ValueError("vision.csv must contain at least stations p0/q0 and p1/q1")
    return np.stack(position_components, axis=1), np.stack(
        quaternion_components, axis=1
    )


def _interpolate(t: np.ndarray, values: np.ndarray, target: np.ndarray) -> np.ndarray:
    flattened = values.reshape(len(t), -1)
    result = np.stack(
        [np.interp(target, t, flattened[:, i]) for i in range(flattened.shape[1])],
        axis=1,
    )
    return result.reshape((len(target),) + values.shape[1:])


def _interpolate_quaternion(
    t: np.ndarray, values: np.ndarray, target: np.ndarray
) -> np.ndarray:
    result = np.empty((len(target), values.shape[1], 4), dtype=float)
    for station in range(values.shape[1]):
        quaternions = values[:, station]
        quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
        result[:, station] = Slerp(t, Rotation.from_quat(quaternions))(target).as_quat()
    return result


def import_hardware_episode(
    export_dir: str | Path, *, sample_rate_hz: float = 50.0
) -> EpisodeData:
    """Import ``metadata.json``, ``tendon.csv``, and ``vision.csv``.

    Tendon columns are ``load_<i>_n``, ``displacement_<i>_m``, and
    ``command_<i>``. Vision columns are ``p<i>_[xyz]_m`` and
    ``q<i>_[xyzw]``. Every stream carries its own ``time_s`` column.
    """

    root = Path(export_dir)
    metadata_path = root / "metadata.json"
    tendon_path = root / "tendon.csv"
    vision_path = root / "vision.csv"
    metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
    tendon = _read_csv(tendon_path)
    vision = _read_csv(vision_path)
    loads = _numbered_matrix(tendon, r"load_(\d+)_n", "tendon load")
    displacement = _numbered_matrix(
        tendon, r"displacement_(\d+)_m", "tendon displacement"
    )
    command = _numbered_matrix(tendon, r"command_(\d+)", "tendon command")
    if loads.shape[1] != displacement.shape[1] or loads.shape[1] != command.shape[1]:
        raise ValueError("load, displacement, and command tendon counts must match")
    position, quaternion = _vision_arrays(vision)
    station_s = np.asarray(metadata["station_s"], dtype=float)
    if len(station_s) != position.shape[1]:
        raise ValueError("metadata station_s count does not match vision stations")

    start = max(tendon["time_s"][0], vision["time_s"][0])
    stop = min(tendon["time_s"][-1], vision["time_s"][-1])
    if stop <= start:
        raise ValueError("tendon and vision streams do not overlap")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    count = int(np.floor((stop - start) * sample_rate_hz)) + 1
    if count < 2:
        raise ValueError(
            "overlapping stream interval is shorter than one output sample"
        )
    target = start + np.arange(count) / sample_rate_hz
    target = target[target <= stop + 1e-12]
    position_out = _interpolate(vision["time_s"], position, target)
    quaternion_out = _interpolate_quaternion(vision["time_s"], quaternion, target)
    mask, present, primary, multiple = derive_contact_labels(
        position_out,
        station_s,
        metadata.get("fixture"),
        arm_radius_m=float(metadata["arm_radius_m"]),
        tolerance_m=float(metadata.get("contact_tolerance_m", 0.001)),
    )
    episode = EpisodeData(
        time_s=target,
        tendon_load_n=_interpolate(tendon["time_s"], loads, target),
        tendon_displacement_m=_interpolate(tendon["time_s"], displacement, target),
        tendon_command=_interpolate(tendon["time_s"], command, target),
        position_world_m=position_out,
        orientation_world_quat_xyzw=quaternion_out,
        station_s=station_s,
        contact_mask=mask,
        contact_present=present,
        primary_contact_s=primary,
        multiple_contact=multiple,
        metadata=metadata,
    )
    validate_episode(episode)
    return episode
