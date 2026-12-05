"""Deterministic coherent synthetic episodes for pipeline tests and dry runs."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import derive_contact_labels
from .schema import EpisodeData


def generate_synthetic_episode(
    episode_id: str,
    *,
    seed: int = 0,
    n_frames: int = 120,
    n_stations: int = 12,
    n_tendons: int = 3,
    sample_rate_hz: float = 50.0,
    recording_day: str = "sim-day-0",
    fixture_type: str = "sphere",
) -> EpisodeData:
    """Generate a smooth 3-D rod trajectory with correlated tendon signals.

    This is a schema/pipeline simulator, not yet a validated SpiRob mechanics
    model. Its ``data_status`` prevents accidental use as measured evidence.
    """

    rng = np.random.default_rng(seed)
    time = np.arange(n_frames) / sample_rate_hz
    station_s = np.linspace(0.0, 0.3, n_stations)
    command = np.stack(
        [
            0.5 + 0.35 * np.sin(2 * np.pi * (0.13 + 0.03 * i) * time + i)
            for i in range(n_tendons)
        ],
        axis=1,
    )
    displacement = 0.012 * command + rng.normal(0, 2e-5, command.shape)
    loads = (
        4.0 * command
        + 0.6 * np.gradient(command, axis=0)
        + rng.normal(0, 0.02, command.shape)
    )
    bend_x = 2.5 * (command[:, 0] - command[:, 1])
    bend_y = 2.0 * (command[:, 1] - command[:, 2])
    twist = 0.8 * (command[:, 0] - 0.5)
    s = station_s[None, :]
    position = np.empty((n_frames, n_stations, 3))
    position[..., 0] = s
    position[..., 1] = bend_x[:, None] * s**2 / 2
    position[..., 2] = bend_y[:, None] * s**2 / 2
    rotvec = np.stack(
        [twist[:, None] * s, -bend_y[:, None] * s, bend_x[:, None] * s], axis=-1
    )
    quaternion = (
        Rotation.from_rotvec(rotvec.reshape(-1, 3))
        .as_quat()
        .reshape(n_frames, n_stations, 4)
    )
    kappa = np.stack(
        [
            np.broadcast_to(twist[:, None], (n_frames, n_stations)),
            np.broadcast_to(-bend_y[:, None], (n_frames, n_stations)),
            np.broadcast_to(bend_x[:, None], (n_frames, n_stations)),
        ],
        axis=-1,
    )
    sigma = np.zeros_like(kappa)
    sigma[..., 0] = 1.0
    if fixture_type == "sphere":
        fixture = {
            "type": "sphere",
            "center_world_m": [0.24, -0.01, 0.01],
            "radius_m": 0.003,
        }
    elif fixture_type == "cylinder":
        fixture = {
            "type": "cylinder",
            "center_world_m": [0.24, 0.0, 0.0],
            "orientation_world_quat_xyzw": [0, 0, 0, 1],
            "radius_m": 0.003,
            "length_m": 0.2,
        }
    else:
        fixture = None
    mask, present, primary, multiple = derive_contact_labels(
        position, station_s, fixture, arm_radius_m=0.008, tolerance_m=0.001
    )
    metadata = {
        "episode_id": episode_id,
        "recording_day": recording_day,
        "trajectory_id": f"trajectory-{seed % 3}",
        "arm_assembly_id": "synthetic-arm",
        "calibration_id": "synthetic-calibration",
        "fixture_id": f"synthetic-{fixture_type}",
        "fixture": fixture,
        "arm_radius_m": 0.008,
        "data_status": "synthetic",
        "generator": "kinematic_schema_fixture_v1",
    }
    return EpisodeData(
        time,
        loads,
        displacement,
        command,
        position,
        quaternion,
        station_s,
        mask,
        present,
        primary,
        multiple,
        metadata,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=np.zeros_like(kappa),
        rest_sigma=np.zeros_like(sigma),
    )
