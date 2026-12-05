"""Figures and descriptive reporting for the prospective damping study."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#2166ac", "#67a9cf", "#ef8a62", "#b2182b", "#762a83", "#1b7837"]


def read_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def number(row, key, default=float("nan")):
    try:
        return float(row.get(key, default))
    except (ValueError, TypeError):
        return default


def area(trace, cycle):
    mask = trace["cycle"] == cycle
    x = np.linalg.norm(trace["position"][mask] - trace["position"][0], axis=1) * 1000
    f = trace["force"][mask]
    return float(abs(np.dot(np.diff(x, append=x[0]), (f + np.roll(f, -1)) / 2)))


def generate_report(output):
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    frozen = read_rows(output / "frozen_metrics.csv")
    fits = read_rows(output / "refit_results.csv")
    steps = read_rows(output / "timestep_comparison.csv")
    od_names = [f"od_{i}" for i in range(4)]
    od_labels = [f"{1000 * x:g} ms" for x in protocol["overdamped"]["damping_time_s"]]
    newton_names = ["newton_" + x for x in protocol["newton"]["condition_names"]]

    def trace(name):
        path = output / "traces" / (name + ".npz")
        return np.load(path) if path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for i, name in enumerate(od_names):
        values = trace(name + "_rotational_steps4")
        if values is None:
            continue
        d = np.linalg.norm(values["position"] - values["position"][0], axis=1) * 1000
        axes[0, 0].plot(values["time"], d, color=COLORS[i], label=od_labels[i], lw=1)
        for ax, cycle in ((axes[0, 1], 1), (axes[1, 0], 6)):
            mask = values["cycle"] == cycle
            ax.plot(
                d[mask],
                values["force"][mask],
                color=COLORS[i],
                label=od_labels[i],
                lw=1,
            )
        cycles = sorted(set(values["cycle"]))
        axes[1, 1].plot(
            cycles,
            [area(values, c) for c in cycles],
            "-o",
            color=COLORS[i],
            label=od_labels[i],
            ms=3,
        )
    observed = trace("observed")
    if observed is not None:
        d = (
            np.linalg.norm(observed["position"] - observed["position"][0], axis=1)
            * 1000
        )
        axes[0, 0].plot(
            observed["time"], d, "k--", alpha=0.55, label="Measured", lw=0.8
        )
        for ax, cycle in ((axes[0, 1], 1), (axes[1, 0], 6)):
            m = observed["cycle"] == cycle
            ax.plot(d[m], observed["force"][m], "k--", alpha=0.55, lw=0.8)
    axes[0, 0].set(
        title="Frozen fitted parameters: displacement",
        xlabel="Time (s)",
        ylabel="Tip displacement (mm)",
    )
    axes[0, 1].set(
        title="Cycle 1 hysteresis",
        xlabel="Tip displacement (mm)",
        ylabel="Active tendon force (N)",
    )
    axes[1, 0].set(
        title="Cycle 6 hysteresis",
        xlabel="Tip displacement (mm)",
        ylabel="Active tendon force (N)",
    )
    axes[1, 1].set(
        title="Closed force–tip loop area (not work)",
        xlabel="Cycle",
        ylabel="Loop area (N mm)",
    )
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "figures/overdamped-hysteresis.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for i, name in enumerate(newton_names):
        for law, style in (("linear", "--"), ("maxwell", "-")):
            values = trace(f"{name}_{law}_steps64")
            if values is None:
                continue
            d = (
                np.linalg.norm(values["position"] - values["position"][0], axis=1)
                * 1000
            )
            axes[0, 0].plot(
                values["time"],
                d,
                style,
                color=COLORS[i],
                label=name.removeprefix("newton_") + " / " + law,
                lw=1,
            )
            mask = values["cycle"] == 1
            if law == "maxwell":
                axes[0, 1].plot(
                    d[mask],
                    values["force"][mask],
                    color=COLORS[i],
                    label=name.removeprefix("newton_"),
                )
    x = np.arange(len(newton_names))
    for offset, law in ((-0.15, "linear"), (0.15, "maxwell")):
        values = [
            next(
                (
                    r
                    for r in frozen
                    if r["scenario"] == name
                    and r["law"] == law
                    and r["substeps"] == "64"
                ),
                {},
            )
            for name in newton_names
        ]
        axes[1, 0].bar(
            x + offset,
            [number(r, "peak_tip_speed_m_s") for r in values],
            width=0.3,
            label=law,
        )
        axes[1, 1].bar(
            x + offset,
            [number(r, "recovery_oscillation_mm") for r in values],
            width=0.3,
            label=law,
        )
    axes[0, 0].set(
        title="Newton: solid Maxwell, dashed elastic control",
        xlabel="Time (s)",
        ylabel="Tip displacement (mm)",
    )
    axes[0, 1].set(
        title="Newton Maxwell: first-cycle hysteresis",
        xlabel="Tip displacement (mm)",
        ylabel="Tendon force (N)",
    )
    for ax, title, y in (
        (axes[1, 0], "Peak tip speed", "Speed (m/s)"),
        (axes[1, 1], "Unloaded recovery variation", "RMS position variation (mm)"),
    ):
        ax.set(
            title=title,
            ylabel=y,
            xticks=x,
            xticklabels=[
                n.removeprefix("newton_").replace("_", "\n") for n in newton_names
            ],
        )
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.savefig(output / "figures/newton-stability.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for row, (backend, names, labels) in enumerate(
        (
            ("overdamped", od_names, od_labels),
            (
                "newton",
                newton_names,
                [n.removeprefix("newton_").replace("_", "\n") for n in newton_names],
            ),
        )
    ):
        for i, name in enumerate(names):
            selected = [r for r in fits if r["scenario"] == name]
            axes[row, 0].scatter(
                np.full(len(selected), i),
                [number(r, "training_score") for r in selected],
                color=COLORS[0],
                label="Training" if i == 0 else None,
            )
            axes[row, 0].scatter(
                np.full(len(selected), i) + 0.12,
                [number(r, "validation_score") for r in selected],
                color=COLORS[3],
                marker="x",
                label="Validation" if i == 0 else None,
            )
            for record in selected:
                axes[row, 1].plot(
                    [i - 0.08, i + 0.08],
                    [
                        number(record, "validation_score"),
                        number(record, "fine_validation_score"),
                    ],
                    "-o",
                    color=COLORS[i],
                    ms=3,
                )
        axes[row, 0].set(
            title=f"{backend}: equal-budget refits",
            ylabel="Normalized pose error",
            xticks=range(len(names)),
            xticklabels=labels,
        )
        axes[row, 1].set(
            title=f"{backend}: selected fit, original → finer timestep",
            ylabel="Validation error",
            xticks=range(len(names)),
            xticklabels=labels,
        )
        axes[row, 0].legend()
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.savefig(output / "figures/refit-errors.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    base = json.loads((output / "baseline_fit.json").read_text())["material_and_robot"]
    for ax, backend, names, labels, columns, baseline in (
        (
            axes[0],
            "overdamped",
            od_names,
            od_labels,
            [
                "youngs_modulus_pa",
                "branch_ratio",
                "relaxation_time_s",
                "yield_angle_deg",
                "plastic_rate_s_inv",
            ],
            [
                base["stiffness"],
                base["branch_ratio"],
                base["relaxation_time_s"],
                base["yield_angle_deg"][0],
                base["plastic_rate_s_inv"],
            ],
        ),
        (
            axes[1],
            "newton",
            newton_names,
            [n.removeprefix("newton_").replace("_", "\n") for n in newton_names],
            ["youngs_modulus_pa", "branch_modulus_pa", "relaxation_time_s"],
            protocol["newton"]["target_parameters"],
        ),
    ):
        for j, (column, reference) in enumerate(zip(columns, baseline, strict=True)):
            for i, name in enumerate(names):
                values = [
                    number(r, column) / reference for r in fits if r["scenario"] == name
                ]
                ax.scatter(
                    np.full(len(values), i) + (j - len(columns) / 2) * 0.09,
                    values,
                    color=COLORS[j],
                    label=column if i == 0 else None,
                    s=28,
                )
        ax.axhline(1, color="k", ls="--", alpha=0.4)
        ax.set(
            yscale="log",
            ylabel="Parameter / original baseline",
            title=backend
            + " parameter compensation (two seeds; not confidence intervals)",
            xticks=range(len(names)),
            xticklabels=labels,
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=3)
    fig.savefig(output / "figures/parameter-shifts.png", dpi=160)
    plt.close(fig)

    od_table = []
    for i, name in enumerate(od_names):
        row = next(
            (r for r in frozen if r["scenario"] == name and r["substeps"] == "4"), {}
        )
        step = next((r for r in steps if r["trace"] == name + "_rotational_steps4"), {})
        best = [r for r in fits if r["scenario"] == name]
        od_table.append(
            f"| {od_labels[i]} | {row.get('finite', 'False')} | {number(row, 'score'):.4g} | {number(row, 'area_cycle_1_N_mm'):.4g} | {number(row, 'area_cycle_6_N_mm'):.4g} | {number(step, 'tip_rmse_mm'):.4g} | {np.median([number(r, 'validation_score') for r in best]):.4g} |"
        )
    nw_table = []
    for name in newton_names:
        row = next(
            (
                r
                for r in frozen
                if r["scenario"] == name
                and r["law"] == "maxwell"
                and r["substeps"] == "64"
            ),
            {},
        )
        step = next((r for r in steps if r["trace"] == name + "_maxwell_steps64"), {})
        best = [r for r in fits if r["scenario"] == name]
        nw_table.append(
            f"| {name.removeprefix('newton_')} | {row.get('finite', 'False')} | {number(row, 'peak_tip_speed_m_s'):.4g} | {number(row, 'area_cycle_1_N_mm'):.4g} | {number(step, 'tip_rmse_mm'):.4g} | {np.median([number(r, 'validation_score') for r in best]):.4g} |"
        )
    text = (
        """# Damping sensitivity study

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-12-04
- Verification Status: ANALYZED
- Version Label: damping_sensitivity_v1

## Scope and controls

Existing fitted results are the immutable baseline. The prospective protocol is
in `protocol.json`; original-file checks and source hashes are in
`baseline_manifest.json` and `source_manifest.json`. Damping is changed first
with material parameters frozen, then with matched-budget local refits.

The overdamped arm uses the complete recorded six-cycle source of the newest
saved fit. Registration is computed once from that baseline and is fixed for
all damping conditions and all candidates. Refits use cycle 1 only; cycles 2–6
are validation, replayed with uninterrupted history. The sensitivity objective
uses position and orientation scales of 20 mm and 40 degrees; it differs from
the historical fit's cycles-1-and-6 composite objective. Its scores must not be
compared directly with the historical stored `training_score`.

Newton is a separate synthetic experiment with a known Maxwell target,
two force cycles, and unloaded recovery. The first cycle trains the refit;
the second cycle and recovery validate it. It does not claim a new experimental
Newton calibration. The elastic control tests whether damping dependence also
occurs without Maxwell memory.

Each condition uses two optimizer seeds, eight generations and population six,
plus its unchanged initial parameters. The best candidate is selected on
training error only and is re-evaluated at the finer timestep. All other
material, geometry, tendon, contact, stop and force-cleaning settings stay fixed.

## Frozen parameters and refitting

### Overdamped

| Damping time | Finite | Frozen training error | Cycle-1 area (N mm) | Cycle-6 area (N mm) | 4→8 substeps tip RMSE (mm) | Median refit validation error |
|---|---|---|---|---|---|---|
"""
        + "\n".join(od_table)
        + """

### Newton / Maxwell

| Damping condition | Finite | Peak tip speed (m/s) | Cycle-1 area (N mm) | 64→128 substeps tip RMSE (mm) | Median refit validation error |
|---|---|---|---|---|---|
"""
        + "\n".join(nw_table)
        + f"""

## Execution and preservation

- Frozen runs: {summary["frozen_cases"]}; nonfinite/failed: {summary["failed_frozen"]}.
- Refits: {summary["refits"]}; finite validation replays: {summary["finite_refits"]}.
- Logged candidate evaluations: {summary["evaluations"]}.
- Original output files preserved with unchanged size/mtime and JSON hashes: {summary["preserved_original_files"]}.
- Runtime after reference preparation: {summary["elapsed_s"] / 60:.2f} minutes.

## Figures

![Overdamped hysteresis](figures/overdamped-hysteresis.png)

![Newton response and stability diagnostics](figures/newton-stability.png)

![Training and validation](figures/refit-errors.png)

![Parameter shifts](figures/parameter-shifts.png)

## Interpretation limits

A finite trajectory is not proof of numerical stability: inspect timestep
sensitivity, frame-scale oscillations and recovery behavior as well. Force–tip
loop area describes hysteresis geometry; it is not dissipated work because
measured tendon travel is unavailable. Two seeds and a short, equal fitting
budget do not establish convergence, confidence intervals or uniqueness.
Parameter shifts can reflect compensation between damping and material terms,
as well as limited identifiability or optimizer variability.

Zero extra damping retains Maxwell/plastic/frictional dissipation and solver
numerical effects. Zero overdamped damping does not restore inertia. Lower
validation error alone does not establish that a damping setting is physical.
All candidate failures remain in `evaluations.csv`; no failed case is silently
rerun at a more favorable timestep.
"""
    )
    (output / "report.md").write_text(text)
