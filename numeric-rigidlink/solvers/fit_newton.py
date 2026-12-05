"""Fit a one-branch Maxwell model across postprocessed experimental cycles."""

from __future__ import annotations

from time import monotonic
from spirob import cli_support as argparse
import csv
from datetime import datetime
import json
import inspect
import os
from fitting.parallel import candidate_evaluator
from fitting.observations import prepare_trial, read_tip
from fitting.run import optimize
from fitting.parameters import ParameterSpace
from fitting.objective import trajectory_score
from pathlib import Path

import cma
import numpy as np
import warp as wp

from spirob.data import parse_experiment
from solvers.newton import SpiRob
from spirob.paths import ROOT, EXPERIMENT_ROOT
from functools import partial


def simulate_viscoelastic(
    parameters: np.ndarray,
    actuation: np.ndarray,
    duration: float,
    substeps: int,
    progress_label: str = "",
    *,
    law="maxwell",
    robot_options=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a Maxwell model; return times (N,) and tip positions (N, 3)."""
    equilibrium, branch, relaxation = parameters
    from types import SimpleNamespace
    from simulation import build_newton_robot

    options = dict(robot_options or {}, substeps=substeps)
    args = SimpleNamespace(
        constitutive=law,
        device=wp.get_device(),
        robot_options=options,
        num_tendon=6,
        ramp_time=0.5,
        twist_stiffness=None,
        equilibrium_stiffness=equilibrium,
        branch_stiffness=[branch],
        relaxation_time=[relaxation],
        fractional_coefficient=branch,
        alpha=relaxation,
        history_seconds=2.0,
    )
    robot, _, _ = build_newton_robot(args)
    times, positions = [], []
    total_frames = int(np.floor(duration / robot.frame_dt))
    next_report = monotonic() + 60
    for frame in range(total_frames + 1):
        if frame:
            robot.applied_tensions = np.array(
                [
                    np.interp(
                        frame * robot.frame_dt, actuation[:, 0], actuation[:, index]
                    )
                    for index in range(1, 7)
                ]
            )
            robot.advance_frame()
            if progress_label and monotonic() >= next_report:
                print(
                    f"{progress_label} | frame {frame}/{total_frames} ({frame / total_frames:.1%})",
                    flush=True,
                )
                next_report = monotonic() + 60
        pose = robot.state_0.body_q.numpy()[robot.body_indices[-1]]
        vector, scalar = pose[3:6], pose[6]
        offset = np.array([0.0, 0.0, -robot.segment_length / 2])
        tip = (
            pose[:3]
            + offset
            + 2 * np.cross(vector, np.cross(vector, offset) + scalar * offset)
        )
        times.append(robot.sim_time)
        positions.append(tip)
    return np.asarray(times), np.asarray(positions)


def displacement(positions: np.ndarray) -> np.ndarray:
    """Return displacement magnitudes (N,) relative to the first position (N, 3)."""
    return np.linalg.norm(positions - positions[0], axis=1)


def main(law="maxwell", argv=None, *, robot_options=None, fit_options=None) -> None:
    """Read one cycle, optimize positive Maxwell parameters, and save the fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=EXPERIMENT_ROOT,
        help="cycle CSV or directory of postprocessed cycles",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "fits")
    parser.add_argument("--duration", type=float, help="fit only the first N seconds")
    parser.add_argument(
        "--device",
        "--devices",
        nargs="+",
        default=["cuda:0", "cuda:1"],
        metavar="DEVICE",
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2)
    )
    parser.add_argument("--substeps", type=int, default=64)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    simulate = partial(simulate_viscoelastic, law=law, robot_options=robot_options)
    fit_options = fit_options or {}
    if (
        args.generations < 1
        or args.population < 4
        or args.seed < 1
        or args.substeps < 1
    ):
        parser.error(
            "generations, substeps and seed must be positive; population must be at least 4"
        )
    try:
        files = (
            [args.input]
            if args.input.is_file()
            else sorted(args.input.rglob("cycle_*.csv"))
        )
        trials = {}
        for path in files:
            content = path.read_bytes()
            actuation = parse_experiment(content, 6, maximum=None)
            actuation[:, 1:] = np.clip(actuation[:, 1:], 0.0, 50.0)
            measured_time, measured_tip = read_tip(content)
            duration = min(actuation[-1, 0], measured_time[-1])
            if args.duration is not None:
                duration = min(duration, args.duration)
            if duration < 1 / 60:
                continue
            with path.open(newline="") as stream:
                active_names = {row["active_tendon"] for row in csv.DictReader(stream)}
            if len(active_names) != 1:
                raise ValueError(f"Expected one recorded active_tendon label: {path}")
            active_tendon = int(next(iter(active_names)).split("_")[-1]) - 1
            trial = path.parents[1]
            trials.setdefault(trial, []).append(
                (path, actuation, measured_time, measured_tip, duration, active_tendon)
            )
        for trial, segments in trials.items():
            segments.sort(key=lambda segment: segment[0].name)
        if not trials:
            raise ValueError(f"No usable experimental cycles found under {args.input}")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.duration is not None and (
        not np.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("duration must be finite and positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    workers = min(args.workers, args.population)
    for device in args.device:
        wp.get_device(device)
    wp.set_device(args.device[0])
    prepared = {trial: prepare_trial(segments) for trial, segments in trials.items()}
    # Optimize in log space so all physical constants remain positive.
    if law == "maxwell":
        initial_values = fit_options.get("initial", [1e6, 1e5, 1.0])
        physical_bounds = fit_options.get(
            "bounds", [[1e4, 1e3, 0.01], [1e8, 1e8, 100.0]]
        )
        logarithmic = [True, True, True]
    else:
        initial_values = fit_options.get("initial", [1e6, 1e5, 0.3])
        physical_bounds = fit_options.get(
            "bounds", [[1e4, 1e2, 0.01], [1e8, 1e8, 0.99]]
        )
        logarithmic = [True, True, False]
    space = ParameterSpace(logarithmic)
    initial = space.encode(initial_values)
    bounds = [space.encode(row).tolist() for row in physical_bounds]
    decode = space.decode
    strategy = cma.CMAEvolutionStrategy(
        initial,
        0.5,
        {
            "bounds": bounds,
            "popsize": args.population,
            "seed": args.seed,
            "maxiter": args.generations,
            "verbose": -9,
        },
    )
    output = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    history = []
    print(
        f"Evaluating up to {workers} candidates concurrently on {args.device}",
        flush=True,
    )
    with candidate_evaluator(
        args.device,
        workers,
        partial(
            trajectory_score,
            predict=simulate,
            trials=list(prepared.values()),
            substeps=args.substeps,
        ),
        wp.set_device,
    ) as evaluate:
        history = optimize(strategy, evaluate, decode, args.generations)
    optimum = strategy.result.xbest
    best_parameters = decode(optimum)
    comparison_rows = []
    trial_errors = []
    for trial, (command, observed_time, observed_tip, offset) in prepared.items():
        sim_time, sim_tip = simulate(
            best_parameters,
            command,
            offset,
            args.substeps,
            f"best-fit replay {trial.name}",
        )
        valid = (sim_time >= observed_time[0]) & (sim_time <= observed_time[-1])
        measured = np.column_stack(
            [
                np.interp(sim_time[valid], observed_time, observed_tip[:, axis])
                for axis in range(3)
            ]
        )
        measured_magnitude, simulated_magnitude = (
            displacement(measured),
            displacement(sim_tip[valid]),
        )
        error = float(np.sqrt(np.mean((measured_magnitude - simulated_magnitude) ** 2)))
        trial_errors.append(error)
        comparison_rows.extend(
            (str(trial), t, m, model)
            for t, m, model in zip(
                sim_time[valid], measured_magnitude, simulated_magnitude
            )
        )
    with (output / "all_data_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["trial", "time_s", "measured_displacement_m", "simulated_displacement_m"]
        )
        writer.writerows(comparison_rows)
    with (output / "trial_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", "rmse_m"])
        writer.writerows(
            (trial, error) for (trial, _), error in zip(trials.items(), trial_errors)
        )
    if not np.isfinite(best_parameters).all():
        raise RuntimeError("CMA did not return finite parameters")
    with (output / "evaluations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "generation",
                "equilibrium_stiffness",
                *(
                    ("branch_stiffness", "relaxation_time_s")
                    if law == "maxwell"
                    else ("fractional_coefficient", "alpha")
                ),
                "rmse_m",
            ]
        )
        writer.writerows(history)
    model_parameters = inspect.signature(SpiRob).bind(**(robot_options or {}))
    model_parameters.apply_defaults()
    effective_model = dict(model_parameters.arguments)
    for dependency in ("scene_objects", "joint_loads", "apply_body_loads"):
        effective_model.pop(dependency, None)
    effective_model["substeps"] = args.substeps
    effective_model["stiffness"] = float(best_parameters[0])
    result = {
        "input": str(args.input.resolve()),
        "trials": {
            str(trial): [str(segment[0].resolve()) for segment in segments]
            for trial, segments in trials.items()
        },
        "device": args.device[0],
        "devices": args.device,
        "workers": workers,
        "seed": args.seed,
        "population": args.population,
        "generations_requested": args.generations,
        "sigma_log": 0.5,
        "parameter_bounds": physical_bounds,
        "model_parameters": effective_model,
        "solver": {
            "integration": effective_model["integration"],
            "method": (
                "implicit-featherstone"
                if effective_model["integration"] == "implicit"
                else "XPBD"
            ),
            **(
                {"iterations": 24}
                if effective_model["integration"] == "xpbd_legacy"
                else {}
            ),
            "fps": 60,
            "substeps": effective_model["substeps"],
            "gravity_m_s2": [0, 0, -9.81],
            "velocity_annealing_rate_s_inv": effective_model[
                "velocity_annealing_rate_s_inv"
            ],
            "joint_damping": effective_model["joint_damping"],
            "hard_joint_limit_multiplier": 2,
            "soft_limit_start_fraction": 0.65,
            "soft_limit_target_fraction": 0.2,
            "tendon_moment_arm_radius_fraction": 0.8,
        },
        "actuation_assumption": "each recorded active tendon acts in its corresponding simulated plane",
        "force_cleaning": "measured loads clipped to simulator range [0, 50] N",
        "equilibrium_youngs_modulus_pa": best_parameters[0],
        "branch_youngs_modulus_pa": best_parameters[1],
        "equilibrium_joint_stiffness_nm_rad": (
            2
            * best_parameters[0]
            / SpiRob(
                **dict(robot_options or {}, stiffness=best_parameters[0])
            ).bending_compliance
        ).tolist(),
        "branch_joint_stiffness_nm_rad": (
            2
            * best_parameters[1]
            / SpiRob(
                **dict(robot_options or {}, stiffness=best_parameters[0])
            ).bending_compliance
        ).tolist(),
        "relaxation_time_s": best_parameters[2],
        "objective": "pooled RMSE over continuous trial trajectories, relative to first observation",
    }
    if law == "fractional":
        result.pop("branch_youngs_modulus_pa")
        branch_joint = result.pop("branch_joint_stiffness_nm_rad")
        result.pop("relaxation_time_s")
        result.update(
            fractional_modulus_pa_s_alpha=float(best_parameters[1]),
            fractional_joint_coefficient=branch_joint,
            alpha=float(best_parameters[2]),
            history_seconds=2.0,
        )
    result["constitutive"] = law
    (output / "configuration.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(f"Saved fit to {output}")
