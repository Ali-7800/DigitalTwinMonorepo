"""Plot measured or simulated tendon hysteresis on the same axes."""

from __future__ import annotations

from spirob import cli_support as argparse
import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spirob.geometry import MAX_TENDON_FORCE_N
from spirob.data import Cycle, read_cycle
from spirob.metrics import cycle_coordinates, cycle_stats, STAT_HEADER
from spirob.paths import EXPERIMENT_ROOT, OUTPUT as OUTPUT_ROOT


OUTPUT = OUTPUT_ROOT / "hysteresis"
NEWTONS_PER_KGF = 9.80665
# Use one reference for the whole run so residual displacement remains visible.
POSE_LABELS = (
    "Tip displacement from run start (mm)",
    "Tip rotation from run start (°)",
)


def plot_case(cycles, tendon, title, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    colors = plt.colormaps["viridis"](np.linspace(0.1, 0.88, len(cycles)))
    t0 = cycles[0].time[0]
    for cycle, color in zip(cycles, colors):
        force, position, rotation = cycle_coordinates(cycle, cycles[0], tendon)
        label = f"Cycle {cycle.number}"
        axes[0, 0].plot(position, force, color=color, label=label, lw=1.15)
        axes[0, 1].plot(rotation, force, color=color, lw=1.15)
        axes[1, 0].plot(cycle.time - t0, force, color=color, lw=1)
        axes[1, 1].plot(cycle.time - t0, position, color=color, lw=1)
    for axis, label in zip(axes[0], POSE_LABELS):
        axis.set(xlabel=label, ylabel=f"Tendon {tendon} tension (N)")
    axes[1, 0].set(
        xlabel="Time since run start (s)", ylabel=f"Tendon {tendon} tension (N)"
    )
    axes[1, 1].set(xlabel="Time since run start (s)", ylabel=POSE_LABELS[0])
    axes[0, 0].legend(fontsize=8, ncols=2, frameon=False)
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_final(cases, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    colors = plt.colormaps["tab20"].colors
    for i, (label, cycles, tendon, status) in enumerate(cases):
        force, position, rotation = cycle_coordinates(cycles[-1], cycles[0], tendon)
        linestyle = "--" if status == "failed" else "-"
        for axis, values in zip(axes, (position, rotation)):
            axis.plot(
                values,
                force,
                color=colors[i % len(colors)],
                ls=linestyle,
                lw=1.2,
                label=label,
            )
    for axis, label in zip(axes, POSE_LABELS):
        axis.set(xlabel=label, ylabel="Active tendon tension (N)")
        axis.grid(alpha=0.25)
    axes[1].legend(
        fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False
    )
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def read_experiments(root):
    paths = sorted(root.rglob("cycle_*.csv"))
    if not paths:
        raise ValueError(f"No cycle CSVs found under {root}")
    groups = defaultdict(list)
    for path in paths:
        groups[path.parent].append(path)
    for i, (directory, files) in enumerate(sorted(groups.items()), 1):
        records = [read_cycle(path) for path in files]
        cycles = sorted(
            (record[0] for record in records), key=lambda cycle: cycle.number
        )
        _, tendon, status = records[0]
        if any(record[1:] != (tendon, status) for record in records):
            raise ValueError(f"Inconsistent active tendon or run status in {directory}")
        trial = directory.parent.name
        match = re.fullmatch(
            r"exp1(?:_single_mode)?_\d{8}_\d{6}_\d{6}(?:_(.*))?", trial
        )
        protocol = (
            (
                match.group(1)
                or ("single mode" if "single_mode" in trial else "unnamed protocol")
            )
            if match
            else trial
        )
        protocol = protocol.replace("_", " ")
        label = f"{i:02d}  T{tendon} {protocol}"
        yield label, cycles, tendon, status, directory


def plot_experiments(root, output):
    output.mkdir(parents=True, exist_ok=True)
    cases, stats, index = [], [], []
    for i, (label, cycles, tendon, status, directory) in enumerate(
        read_experiments(root), 1
    ):
        name = f"{i:02d}_{directory.parent.name}.png"
        plot_case(cycles, tendon, f"{label}  |  {status}", output / name)
        cases.append((label, cycles, tendon, status))
        index.append(
            (
                i,
                tendon,
                status,
                len(cycles),
                cycles[-1].number,
                str(directory.relative_to(root)),
                name,
            )
        )
        for cycle in cycles:
            stats.append((i, cycle.number, *cycle_stats(cycle, cycles[0], tendon)))

    plot_final(
        cases,
        output / "final_cycles.png",
        "Experiment · final recorded cycle per run · dashed = failed run",
    )
    missing = []
    if (root / "manifest.csv").exists():
        with (root / "manifest.csv").open(newline="") as stream:
            missing = [
                row["csv"]
                for row in csv.DictReader(stream)
                if not (root / row["csv"]).is_file()
            ]
    for filename, header, rows in (
        (
            "cases.csv",
            ("case", "tendon", "status", "cycles", "final_cycle", "run", "plot"),
            index,
        ),
        ("cycles.csv", ("case", "cycle", *STAT_HEADER), stats),
        ("missing_cycles.csv", ("manifest_path",), [(path,) for path in missing]),
    ):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    print(
        f"Plotted {len(stats)} cycles across {len(cases)} runs. "
        f"Missing manifest files: {len(missing)}. Saved to {output}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "experiment")
    args = parser.parse_args()
    plot_experiments(args.input, args.output)
