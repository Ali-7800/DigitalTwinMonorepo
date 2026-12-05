import numpy as np


def prepare_trial(segments):
    commands, times, tips = [], [], []
    duration = 0.0
    for _, actuation, measured_time, measured_tip, length, tendon in segments:
        part = np.zeros_like(actuation)
        part[:, 0] = actuation[:, 0] + duration
        part[:, tendon + 1] = actuation[:, tendon + 1]
        commands.append(part)
        times.append(measured_time + duration)
        tips.append(measured_tip)
        duration += length + 1 / 60
    return np.vstack(commands), np.concatenate(times), np.vstack(tips), duration


def read_tip(content: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Return times (N,) and base-relative tip positions (N, 3), in seconds and meters."""
    import csv
    import io

    rows = []
    for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig"))):
        if row["body"] == "arm_tip":
            rows.append(
                [
                    float(row[field])
                    for field in ("cycle_elapsed_s", "x_m", "y_m", "z_m")
                ]
            )
    values = np.asarray(rows)
    if (
        len(rows) < 2
        or not np.isfinite(values).all()
        or values[0, 0] < 0
        or np.any(np.diff(values[:, 0]) <= 0)
    ):
        raise ValueError(
            "Tip positions need finite, strictly increasing nonnegative cycle times"
        )
    return values[:, 0], values[:, 1:]
