import csv
import json

import numpy as np

from rodscam.experiment import import_hardware_episode


def test_hardware_csv_import_and_resampling(tmp_path):
    metadata = {
        "episode_id": "hardware-1",
        "recording_day": "2026-08-19",
        "trajectory_id": "sweep-1",
        "arm_assembly_id": "arm-a",
        "calibration_id": "cal-a",
        "data_status": "measured",
        "station_s": [0.0, 0.1],
        "arm_radius_m": 0.01,
        "fixture": {"type": "none"},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with (tmp_path / "tendon.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["time_s", "load_0_n", "displacement_0_m", "command_0"]
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "time_s": t,
                    "load_0_n": 2 * t,
                    "displacement_0_m": 0.01 * t,
                    "command_0": t,
                }
                for t in [0.0, 0.1, 0.2]
            ]
        )
    with (tmp_path / "vision.csv").open("w", newline="") as stream:
        fields = (
            ["time_s"]
            + [f"p{i}_{axis}_m" for i in range(2) for axis in "xyz"]
            + [f"q{i}_{axis}" for i in range(2) for axis in "xyzw"]
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for t in [0.0, 0.1, 0.2]:
            row = {name: 0.0 for name in fields}
            row["time_s"] = t
            row["p1_x_m"] = 0.1
            row["q0_w"] = row["q1_w"] = 1.0
            writer.writerow(row)
    episode = import_hardware_episode(tmp_path, sample_rate_hz=10)
    assert episode.n_frames == 3
    assert episode.n_tendons == 1
    np.testing.assert_allclose(episode.tendon_load_n[:, 0], [0.0, 0.2, 0.4])
    assert not np.any(episode.contact_present)
