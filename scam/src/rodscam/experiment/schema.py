"""Canonical time-first data structures used by hardware and simulation runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass
class EpisodeData:
    """One coherent trajectory with synchronized sensors and ground truth.

    Required arrays use a time-first convention. Optional simulation-only fields
    let the same pipeline express the full sensing ladder without changing the
    physical-data contract.
    """

    time_s: FloatArray
    tendon_load_n: FloatArray
    tendon_displacement_m: FloatArray
    tendon_command: FloatArray
    position_world_m: FloatArray
    orientation_world_quat_xyzw: FloatArray
    station_s: FloatArray
    contact_mask: BoolArray
    contact_present: BoolArray
    primary_contact_s: FloatArray
    multiple_contact: BoolArray
    metadata: dict[str, Any] = field(default_factory=dict)
    kappa: FloatArray | None = None
    sigma: FloatArray | None = None
    rest_kappa: FloatArray | None = None
    rest_sigma: FloatArray | None = None

    @property
    def n_frames(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def n_stations(self) -> int:
        return int(self.station_s.shape[0])

    @property
    def n_tendons(self) -> int:
        return int(self.tendon_load_n.shape[1])

    @property
    def episode_id(self) -> str:
        return str(self.metadata.get("episode_id", "unknown"))


@dataclass
class JointPrediction:
    """Joint reconstruction output aligned with an :class:`EpisodeData`."""

    position_world_m: FloatArray
    orientation_world_quat_xyzw: FloatArray
    contact_probability: FloatArray
    primary_contact_s: FloatArray


def validate_episode(episode: EpisodeData) -> list[str]:
    """Validate an episode and return non-fatal warnings.

    Structural or calibration errors raise ``ValueError``. A warning is used for
    scientifically relevant but permitted conditions such as multiple contacts.
    """

    t = np.asarray(episode.time_s, dtype=float)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("time_s must have shape (T,) with at least two frames")
    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        raise ValueError("time_s must be finite and strictly increasing")

    T = len(t)
    K = len(np.asarray(episode.station_s))
    M = np.asarray(episode.tendon_load_n).shape[1]
    expected = {
        "tendon_load_n": (T, M),
        "tendon_displacement_m": (T, M),
        "tendon_command": (T, M),
        "position_world_m": (T, K, 3),
        "orientation_world_quat_xyzw": (T, K, 4),
        "contact_mask": (T, K),
        "contact_present": (T,),
        "primary_contact_s": (T,),
        "multiple_contact": (T,),
    }
    for name, shape in expected.items():
        value = np.asarray(getattr(episode, name))
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
        if name != "primary_contact_s" and not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values")

    station_s = np.asarray(episode.station_s, dtype=float)
    if station_s.ndim != 1 or K < 2 or not np.all(np.diff(station_s) > 0):
        raise ValueError("station_s must be a strictly increasing vector")
    if not np.all(np.isfinite(station_s)):
        raise ValueError("station_s contains non-finite values")

    q = np.asarray(episode.orientation_world_quat_xyzw, dtype=float)
    norms = np.linalg.norm(q, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("orientation quaternions must be normalized")
    if not np.array_equal(
        np.any(episode.contact_mask, axis=1), episode.contact_present
    ):
        raise ValueError("contact_present must equal any(contact_mask, axis=1)")
    if np.any(np.isfinite(episode.primary_contact_s[~episode.contact_present])):
        raise ValueError("primary_contact_s must be NaN on non-contact frames")
    if np.any(~np.isfinite(episode.primary_contact_s[episode.contact_present])):
        raise ValueError("primary_contact_s must be finite on contact frames")

    required_metadata = (
        "episode_id",
        "recording_day",
        "trajectory_id",
        "arm_assembly_id",
        "calibration_id",
        "data_status",
    )
    missing = [name for name in required_metadata if not episode.metadata.get(name)]
    if missing:
        raise ValueError(f"missing required metadata: {', '.join(missing)}")

    warnings: list[str] = []
    if np.any(episode.multiple_contact):
        warnings.append(
            "multiple-contact frames are excluded from primary location metrics"
        )
    return warnings


def save_episode(episode: EpisodeData, path: str | Path) -> tuple[Path, Path]:
    """Save an episode as ``<stem>.npz`` plus ``<stem>.json`` metadata."""

    validate_episode(episode)
    base = Path(path)
    if base.suffix in {".npz", ".json"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for item in fields(episode):
        if item.name == "metadata":
            continue
        value = getattr(episode, item.name)
        if value is not None:
            arrays[item.name] = np.asarray(value)
    np.savez_compressed(base.with_suffix(".npz"), **arrays)
    payload = dict(episode.metadata)
    payload["schema_version"] = 1
    payload["array_fields"] = sorted(arrays)
    base.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return base.with_suffix(".npz"), base.with_suffix(".json")


def load_episode(path: str | Path, *, validate: bool = True) -> EpisodeData:
    """Load an episode written by :func:`save_episode`."""

    base = Path(path)
    if base.suffix in {".npz", ".json"}:
        base = base.with_suffix("")
    metadata = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.pop("schema_version", None) != 1:
        raise ValueError("unsupported or missing episode schema_version")
    metadata.pop("array_fields", None)
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as raw:
        values = {name: raw[name] for name in raw.files}
    values["metadata"] = metadata
    episode = EpisodeData(**values)
    if validate:
        validate_episode(episode)
    return episode
