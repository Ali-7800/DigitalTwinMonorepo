"""Compare two recorded states with a measured tip, registered once to the baseline."""

from pathlib import Path

import click
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

from spirob.data import read_cycle
from visualization.animate import measured_traces


@click.command()
@click.argument("before", type=click.Path(exists=True, path_type=Path))
@click.argument("after", type=click.Path(exists=True, path_type=Path))
@click.argument("measurement", type=click.Path(exists=True, path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
def main(before, after, measurement, output):
    cycle, tendon, _ = read_cycle(measurement)
    with np.load(before) as baseline, np.load(after) as migrated:
        time = baseline["time"]
        np.testing.assert_array_equal(time, migrated["time"])
        target, _ = measured_traces([cycle], baseline)
        poses = [baseline["ends"] * 1000, migrated["ends"] * 1000]
    target *= 1000
    displacement = [np.linalg.norm(p[:, -1] - p[0, -1], axis=1) for p in poses]
    measured = np.linalg.norm(target - target[0], axis=1)
    # Look along the dominant horizontal direction of the simulated motion.
    _, _, basis = np.linalg.svd(
        poses[0][:, -1, :2] - poses[0][0, -1, :2], full_matrices=False
    )
    direction = basis[0]
    if (poses[0][:, -1, :2] @ direction).mean() < 0:
        direction = -direction
    fig, panels = plt.subplots(
        1,
        3,
        figsize=(12, 4.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1.5]},
    )
    colors = ["#176788", "#95542a"]
    lines, dots = [], []
    tip_track = target[:, :2] @ direction
    extent = np.concatenate(
        [a[:, :, :2] @ direction for a in poses] + [tip_track[:, None]], axis=1
    )
    for ax, p, color, title in zip(
        panels[:2], poses, colors, ["Before migration", "After migration"]
    ):
        ax.set(
            title=title,
            xlabel="Horizontal projection (mm)",
            ylabel="Height (mm)",
            xlim=(extent.min() - 10, extent.max() + 10),
            ylim=(min(target[:, 2].min(), p[:, :, 2].min()) - 10, 10),
            aspect="equal",
        )
        ax.plot(tip_track, target[:, 2], color="0.8", lw=1)
        lines.append(ax.plot([], [], color=color, lw=2.5)[0])
        dots.append(ax.plot([], [], "o", color="black", ms=4, label="Measured tip")[0])
        ax.legend(loc="upper right", fontsize=8)
    ax = panels[2]
    ax.plot(time, measured, color="black", label="Measured")
    ax.plot(time, displacement[0], color=colors[0], lw=3.5, label="Before")
    ax.plot(time, displacement[1], color=colors[1], ls="--", label="After")
    ax.set(
        xlabel="Recording time (s)",
        ylabel="Tip displacement (mm)",
        title="Motion from initial pose",
    )
    ax.legend()
    cursor = ax.axvline(0, color="0.5", lw=1)
    title = fig.suptitle("")
    indices = np.unique(
        np.r_[
            np.searchsorted(time, np.arange(time[0], time[-1], 2 / 15)), len(time) - 1
        ]
    )
    try:
        with FFMpegWriter(
            fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
        ).saving(fig, output, 110) as writer:
            for i in indices:
                title.set_text(
                    f"Tendon {tendon} · Cycle {cycle.number}     {time[i]:.1f} s"
                )
                for line, dot, p in zip(lines, dots, poses):
                    line.set_data(
                        np.r_[0, p[i, :, :2] @ direction], np.r_[0, p[i, :, 2]]
                    )
                    dot.set_data([tip_track[i]], [target[i, 2]])
                cursor.set_xdata([time[i], time[i]])
                writer.grab_frame()
    finally:
        plt.close(fig)
    click.echo(
        f"Measured-tip displacement RMSE (mm): {np.sqrt(np.mean((displacement[1] - measured) ** 2)):.4f}"
    )


if __name__ == "__main__":
    main()
