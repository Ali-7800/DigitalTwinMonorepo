"""Compare a fresh Case 12 run against the archived fitted trajectory."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def compare(reference, replay):
    ref_rows, new_rows = [
        np.genfromtxt(path / "overdamped.csv", delimiter=",", names=True)
        for path in (reference, replay)
    ]
    for name in ("cycle", "time_s", *(f"tendon_{i}_N" for i in range(1, 7))):
        np.testing.assert_array_equal(ref_rows[name], new_rows[name])

    delta = {}
    with np.load(reference / "overdamped_states.npz") as old, np.load(replay / "overdamped_states.npz") as new:
        if set(old.files) != set(new.files):
            raise ValueError("Recorded state fields differ")
        for field in old.files:
            a, b = old[field], new[field]
            if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"Invalid or inconsistent arrays for {field}")
            delta[field] = float(np.max(np.abs(a - b), initial=0))
        frame_count = len(old["time"])

    poses = [np.stack([rows[f"tip_{c}_m"] for c in "xyz"], axis=-1) for rows in (ref_rows, new_rows)]
    error = np.linalg.norm(poses[0] - poses[1], axis=1) * 1000
    by_cycle = {int(c): float(error[new_rows["cycle"] == c].max()) for c in np.unique(new_rows["cycle"])}
    report = dict(frames=frame_count, max_tip_error_mm_by_cycle=by_cycle, max_abs_state_differences=delta)
    (replay / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, (ax, residual) = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
    for pos, style, label in zip(poses, ("-", "--"), ("Archived", "Migrated")):
        ax.plot(new_rows["time_s"], 1000 * np.linalg.norm(pos - pos[0], axis=1), style, label=label)
    ax.set(title="Case 12 · six continuous cycles", ylabel="Tip displacement (mm)")
    ax.legend()
    residual.plot(new_rows["time_s"], error, color="#337477")
    residual.set(xlabel="Time (s)", ylabel="3D tip difference (mm)")
    for c in by_cycle:
        start = new_rows["time_s"][new_rows["cycle"] == c][0]
        ax.axvline(start, color="0.8", lw=0.7)
        ax.text(start + 1, 0.96, f"C{c}", transform=ax.get_xaxis_transform(), va="top")
    fig.savefig(replay / "comparison.png", dpi=140)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.replay)
