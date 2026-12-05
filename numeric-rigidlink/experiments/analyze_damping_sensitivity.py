"""Physical error decomposition and baseline-adjusted parameter comparisons."""

import csv
import json
from pathlib import Path
import click
import numpy as np
from experiments.damping_sensitivity import csv_write
from spirob.paths import ROOT
from spirob.data import Cycle
from simulation import replay_input
from fitting.objective import RegisteredFitness, matrices, orientation_error_deg


def read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def prediction(trace, time):
    pos = np.column_stack(
        [np.interp(time, trace["time"], column) for column in trace["position"].T]
    )
    q = trace["quaternion"].copy()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
    q = np.column_stack([np.interp(time, trace["time"], column) for column in q.T])
    return pos, matrices(q)


def export_replay_configs(output, raw):
    """Export complete simulation configs, not only optimizer coordinate lists."""
    from copy import deepcopy
    from spirob.config import from_legacy_fit, load_config, save_config
    from spirob.data import CsvSchema

    destination = output / "replay_configs"
    destination.mkdir(exist_ok=True)
    protocol = json.loads((output / "protocol.json").read_text())
    knots = np.array(protocol["newton"]["force_knots_s_N"])
    CsvSchema(("time_s", *(f"tendon_{i}" for i in range(1, 7)))).write(
        output / "synthetic_actuation.csv",
        ((t, f, 0.0, 0.0, 0.0, 0.0, 0.0) for t, f in knots),
    )
    count = 0
    for path in sorted((output / "fits").glob("*.json")):
        fit = json.loads(path.read_text())
        values = fit["parameters"]
        if fit["backend"] == "overdamped":
            material = deepcopy(raw["material_and_robot"])
            material.update(
                stiffness=values[0],
                branch_ratio=values[1],
                relaxation_time_s=values[2],
                yield_angle_deg=[values[3], values[3], material["yield_angle_deg"][2]],
                plastic_rate_s_inv=values[4],
                damping_time_s=fit["damping_time_s"],
            )
            cfg = from_legacy_fit(
                dict(
                    material_and_robot=material, source=raw["source"], replay_substeps=4
                )
            )
        else:
            cfg = load_config(ROOT / "configs/maxwell.json")
            cfg["solver"].update(
                integration=fit.get("integration", "xpbd_legacy"),
                substeps=64,
                velocity_annealing_rate_s_inv=fit["annealing"],
                joint_damping=fit["joint_damping"],
            )
            cfg["elasticity"]["youngs_modulus_pa"] = values[0]
            cfg["viscoelasticity"].update(
                branch_stiffness=[values[1]], relaxation_time=[values[2]]
            )
            cfg["run"] = {"input": "../synthetic_actuation.csv", "duration": 1.0}
        save_config(destination / path.name, cfg)
        count += 1
    return count


def analyze(output):
    output = Path(output)
    status = json.loads((output / "summary.json").read_text())
    if status["status"] != "complete":
        raise ValueError("The prospective study must finish before analysis")
    raw = json.loads((output / "baseline_fit.json").read_text())
    _, tendon, cycles = replay_input(Path(raw["source"]))
    baseline = np.load(output / "traces/od_0_rotational_steps4.npz")
    model = []
    for number in sorted(set(baseline["cycle"])):
        sel = baseline["cycle"] == number
        loads = np.zeros((sel.sum(), 6))
        loads[:, tendon - 1] = baseline["force"][sel]
        model.append(
            Cycle(
                int(number),
                baseline["time"][sel],
                loads,
                baseline["position"][sel],
                baseline["quaternion"][sel],
            )
        )
    registration = RegisteredFitness(cycles, model, tendon)
    target = np.load(output / "traces/newton_target.npz")
    configs = export_replay_configs(output, raw)
    errors = []
    for path in sorted((output / "traces").glob("*.npz")):
        if path.stem in ("newton_target", "observed"):
            continue
        trace = np.load(path)
        backend = "overdamped" if path.stem.startswith("od_") else "newton"
        if backend == "overdamped":
            p, r = prediction(trace, registration.time)
            p = (p - p[0]) * 1000
            squared = np.sum((p - registration.pos) ** 2, axis=1)
            angles = orientation_error_deg(registration.orientation, r)
            train = registration.ids == 1
        else:
            p, r = prediction(trace, target["time"])
            squared = 1e6 * np.sum((p - target["position"]) ** 2, axis=1)
            angles = orientation_error_deg(matrices(target["quaternion"]), r)
            train = target["time"] <= 0.3 + 1e-10
        row = dict(trace=path.stem, backend=backend)
        phases = [("train", train), ("validation", ~train)]
        if backend == "overdamped":
            phases.append(("cycles_2_to_5", np.isin(registration.ids, [2, 3, 4, 5])))
        for phase, mask in phases:
            row[phase + "_position_rmse_mm"] = float(np.sqrt(np.mean(squared[mask])))
            row[phase + "_orientation_rmse_deg"] = float(
                np.sqrt(np.mean(angles[mask] ** 2))
            )
        errors.append(row)
    csv_write(output / "physical_pose_errors.csv", errors)
    fits = read(output / "refit_results.csv")
    parameters = []
    for backend, baseline_name, columns in (
        (
            "overdamped",
            "od_0",
            [
                "youngs_modulus_pa",
                "branch_ratio",
                "relaxation_time_s",
                "yield_angle_deg",
                "plastic_rate_s_inv",
            ],
        ),
        (
            "newton",
            "newton_baseline",
            ["youngs_modulus_pa", "branch_modulus_pa", "relaxation_time_s"],
        ),
    ):
        valid = [r for r in fits if r["backend"] == backend and r["finite"] == "True"]
        nominal = [r for r in valid if r["scenario"] == baseline_name]
        for condition in dict.fromkeys(
            r["scenario"] for r in fits if r["backend"] == backend
        ):
            selected = [r for r in valid if r["scenario"] == condition]
            if not selected or not nominal:
                continue
            for column in columns:
                values = np.array([float(r[column]) for r in selected])
                base = float(np.median([float(r[column]) for r in nominal]))
                parameters.append(
                    dict(
                        backend=backend,
                        scenario=condition,
                        parameter=column,
                        successful_seeds=len(values),
                        median=float(np.median(values)),
                        minimum=float(values.min()),
                        maximum=float(values.max()),
                        nominal_refit_median=base,
                        change_from_nominal_refit_percent=float(
                            100 * (np.median(values) / base - 1)
                        ),
                    )
                )
    csv_write(output / "parameter_comparison.csv", parameters)
    contacts = []
    protocol = json.loads((output / "protocol.json").read_text())
    for record in fits:
        columns = (
            [
                "youngs_modulus_pa",
                "branch_ratio",
                "relaxation_time_s",
                "yield_angle_deg",
                "plastic_rate_s_inv",
            ]
            if record["backend"] == "overdamped"
            else ["youngs_modulus_pa", "branch_modulus_pa", "relaxation_time_s"]
        )
        for column, bounds in zip(
            columns, protocol[record["backend"]]["bounds"], strict=True
        ):
            fraction = float(
                np.log(float(record[column]) / bounds[0])
                / np.log(bounds[1] / bounds[0])
            )
            contacts.append(
                dict(
                    scenario=record["scenario"],
                    seed=record["seed"],
                    parameter=column,
                    log_bound_fraction=fraction,
                    near_lower_bound=fraction < 0.01,
                    near_upper_bound=fraction > 0.99,
                )
            )
    csv_write(output / "parameter_bound_contacts.csv", contacts)
    steps = read(output / "timestep_comparison.csv")
    lines = [
        "\n## Physical errors and damping-specific parameter shifts\n",
        f"All {configs} selected fits have complete replayable configurations in `replay_configs/`. For example: `python run.py --config replay_configs/od_3_seed42.json --output replay-zero` (resolve the config path from the study directory).\n",
        "Cycles 2–6 are excluded from the new refit objective, but cycle 6 was used by the historical baseline calibration. They are internal validation, not an independent external test. `physical_pose_errors.csv` separately reports cycles 2–5, which the baseline metadata labels held out.\n",
        "These are descriptive decompositions of the same recorded objectives, not additional hypothesis tests. Parameter shifts below compare matched refits against the matched nominal-damping refit, rather than attributing differences from the historical objective to damping. Seed ranges are optimizer variability, not confidence intervals.\n",
        "| Overdamped damping | Frozen validation position RMSE (mm) | Frozen validation orientation RMSE (°) | Median refit validation position RMSE (mm) | Median refit validation orientation RMSE (°) |",
        "|---|---|---|---|---|",
    ]
    protocol = json.loads((output / "protocol.json").read_text())
    for i, damping in enumerate(protocol["overdamped"]["damping_time_s"]):
        name = f"od_{i}"
        fixed = next(r for r in errors if r["trace"] == name + "_rotational_steps4")
        fitted = [
            r
            for r in errors
            if r["trace"].startswith(name + "_seed")
            and not r["trace"].endswith("_fine")
        ]
        median = lambda key: (
            float(np.median([r[key] for r in fitted])) if fitted else float("nan")
        )
        lines.append(
            f"| {1000 * damping:g} ms | {fixed['validation_position_rmse_mm']:.3f} | {fixed['validation_orientation_rmse_deg']:.3f} | {median('validation_position_rmse_mm'):.3f} | {median('validation_orientation_rmse_deg'):.3f} |"
        )
    lines.extend(
        [
            "\n### Parameter changes after matching the nominal refit\n",
            "| Backend | Condition | Parameter | Median | Seed range | Change from nominal refit |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in parameters:
        lines.append(
            f"| {row['backend']} | {row['scenario']} | {row['parameter']} | {row['median']:.5g} | {row['minimum']:.5g}–{row['maximum']:.5g} | {row['change_from_nominal_refit_percent']:+.2f}% |"
        )
    lines.extend(
        [
            "\n### Numerical agreement\n",
            "| Frozen trace | Tip RMSE against finer timestep (mm) | Orientation RMSE (°) |",
            "|---|---|---|",
        ]
    )
    for row in steps:
        if "_steps" in row["trace"]:
            lines.append(
                f"| {row['trace']} | {float(row['tip_rmse_mm']):.5g} | {float(row['orientation_rmse_deg']):.5g} |"
            )
    bound_count = sum(
        row["near_lower_bound"] or row["near_upper_bound"] for row in contacts
    )
    late = 0
    for path in (output / "fits").glob("*.json"):
        record = json.loads(path.read_text())
        late += record["best_generation"] >= 0.75 * record["budget_generations"]
    lines.append(
        f"\n### Optimization limits\n\n{bound_count} selected parameter coordinates lie within 1% of a log-space search bound; see `parameter_bound_contacts.csv`. {late}/{len(fits)} searches first reached their selected best in the last quarter of the fixed budget. These are bounded sensitivity refits, not convergence-certified material estimates.\n"
    )
    lines.append(
        "\nRead these timestep discrepancies together with the motion diagnostics and the held-out errors. The study does not establish that all remaining damping is unnecessary, or that a lower pose error identifies a physical material law.\n"
    )
    report = output / "report.md"
    text = report.read_text().split(
        "\n## Physical errors and damping-specific parameter shifts"
    )[0]
    report.write_text(text + "\n".join(lines))
    return dict(
        physical_error_rows=len(errors), parameter_comparison_rows=len(parameters)
    )


@click.command()
@click.argument("output", type=click.Path(exists=True, path_type=Path))
def main(output):
    """Analyze a completed study without rerunning or modifying any baseline fit."""
    print(json.dumps(analyze(output), indent=2))


if __name__ == "__main__":
    main()
