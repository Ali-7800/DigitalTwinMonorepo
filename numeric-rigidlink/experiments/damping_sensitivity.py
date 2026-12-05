"""Reproducible extra-damping sensitivity study; original output is read-only."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

import click
import numpy as np

from spirob.paths import ROOT

_CONTEXT = {}


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, allow_nan=False, default=str) + "\n"
    )


def file_manifest(root, exclude):
    manifest = {}
    for path in root.rglob("*"):
        if not path.is_file() or exclude in path.parents:
            continue
        stat = path.stat()
        row = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if path.suffix == ".json":
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[str(path.relative_to(ROOT))] = row
    return manifest


def verify_manifest(manifest):
    for name, row in manifest.items():
        p = ROOT / name
        if (
            not p.exists()
            or p.stat().st_size != row["size"]
            or p.stat().st_mtime_ns != row["mtime_ns"]
        ):
            raise RuntimeError(f"Original output was changed: {name}")
        if (
            "sha256" in row
            and hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise RuntimeError(f"Original JSON was changed: {name}")


def initialize(context):
    global _CONTEXT
    _CONTEXT = context
    from simulation import replay_input

    _, _, _CONTEXT["cycles"] = replay_input(Path(context["source"]))


def newton_simulation(job):
    from spirob.geometry import DEFAULT_GEOMETRY, read_link_geometry
    from spirob.materials.elastic import Linear, section_properties
    from spirob.materials.maxwell import GeneralizedMaxwell
    from solvers.newton import ViscoelasticSpiRob
    from rotations import rotation_log, inverse, product
    import warp as wp

    wp.set_device("cpu")
    equilibrium, branch, relaxation = job["parameters"]
    geometry = read_link_geometry(DEFAULT_GEOMETRY)
    _, compliance = section_properties(*geometry)
    factory = (
        Linear
        if job["law"] == "linear"
        else lambda shape, dt: GeneralizedMaxwell(
            shape, dt, (2 * branch / compliance)[None, :], [relaxation]
        )
    )
    robot = ViscoelasticSpiRob(
        stiffness=equilibrium,
        substeps=job["substeps"],
        material_factory=factory,
        velocity_annealing_rate_s_inv=job["annealing"],
        joint_damping=job["joint_damping"],
        integration=job.get("integration", "xpbd_legacy"),
    )
    if job.get("record_states"):
        from spirob.recording import StateRecorder

        recorder = StateRecorder()
    else:
        recorder = None
    knots = np.asarray(_CONTEXT["protocol"]["newton"]["force_knots_s_N"])
    frames = int(round(job["duration"] * 60))
    times, tips, quaternions, peak_joint = [], [], [], []
    for frame in range(frames + 1):
        if frame:
            robot.applied_tensions = np.array(
                [
                    np.interp(frame / 60, knots[:, 0], knots[:, 1]),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )
            robot.advance_frame()
        poses = robot.state_0.body_q.numpy()[robot.body_indices]
        if not np.isfinite(poses).all():
            raise FloatingPointError(f"nonfinite Newton poses at frame {frame}")
        offset = np.array([0.0, 0.0, -robot.segment_length / 2])
        vector, scalar = poses[-1, 3:6], poses[-1, 6]
        tip = (
            poses[-1, :3]
            + offset
            + 2 * np.cross(vector, np.cross(vector, offset) + scalar * offset)
        )
        if np.linalg.norm(tip) > 10 * robot.length:
            raise FloatingPointError(f"catastrophic Newton position at frame {frame}")
        times.append(frame / 60)
        tips.append(tip)
        quaternions.append(poses[-1, 3:])
        if recorder is not None:
            recorder(frame / 60, robot, robot.applied_tensions)
        if job["mode"] != "score":
            relative = product(inverse(poses[:-1, 3:]), poses[1:, 3:])
            peak_joint.append(
                float(np.max(np.linalg.norm(rotation_log(relative), axis=1)))
            )
    t = np.asarray(times)
    result = dict(
        time=t,
        position=np.asarray(tips),
        quaternion=np.asarray(quaternions),
        force=np.interp(t, knots[:, 0], knots[:, 1]),
        peak_joint_rotation_rad=np.asarray(peak_joint),
        cycle=np.where(t <= 0.3 + 1e-10, 1, np.where(t <= 0.6 + 1e-10, 2, 3)),
    )
    if recorder is not None:
        result.update({"state__" + key: value for key, value in recorder.arrays().items()})
    return result


def overdamped_simulation(job):
    from simulation import simulate
    from rotations import rotation_log

    params = deepcopy(_CONTEXT["baseline_parameters"])
    params["damping_time_s"] = job["damping_time_s"]
    if "parameters" in job:
        modulus, ratio, relaxation, angle, rate = job["parameters"]
        params.update(
            stiffness=modulus,
            branch_ratio=ratio,
            relaxation_time_s=relaxation,
            yield_angle_deg=[angle, angle, params["yield_angle_deg"][2]],
            plastic_rate_s_inv=rate,
        )
    peaks = []

    def record_state(t, robot, tensions):
        if (
            not np.isfinite(robot.rotation).all()
            or not np.isfinite(robot.material.strain).all()
            or not np.isfinite(robot.material.z).all()
        ):
            raise FloatingPointError(f"nonfinite material state at t={t}")
        if job["mode"] != "score":
            peaks.append(
                float(np.max(np.linalg.norm(rotation_log(robot.rotation), axis=1)))
            )

    cycles = _CONTEXT["cycles"][:1] if job["mode"] == "score" else _CONTEXT["cycles"]
    result, change, clipped = simulate(
        cycles, params, job["substeps"], record_state=record_state
    )
    rows = np.concatenate(
        [
            np.column_stack(
                (
                    c.time,
                    c.position,
                    c.quaternion,
                    c.tensions[:, _CONTEXT["tendon"] - 1],
                    np.full(len(c.time), c.number),
                )
            )
            for c in result
        ]
    )
    return dict(
        time=rows[:, 0],
        position=rows[:, 1:4],
        quaternion=rows[:, 4:8],
        force=rows[:, 8],
        cycle=rows[:, 9].astype(int),
        peak_joint_rotation_rad=np.asarray(peaks),
        plastic_change_deg=change,
        clipped_load_values=np.asarray(clipped),
    )


def aligned_prediction(trace):
    reference = _CONTEXT["registered"]
    t = reference["time"]
    position = np.column_stack(
        [np.interp(t, trace["time"], col) for col in trace["position"].T]
    )
    q = trace["quaternion"].copy()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
    q = np.column_stack([np.interp(t, trace["time"], col) for col in q.T])
    from fitting.objective import matrices

    rotation = matrices(q)
    return (position - position[0]) * 1000, rotation


def loss(trace, backend, train=True):
    if backend == "newton":
        target = _CONTEXT["newton_target"]
        mask = target["time"] <= 0.3 + 1e-10 if train else target["time"] > 0.3 + 1e-10
        prediction = np.column_stack(
            [
                np.interp(target["time"], trace["time"], col)
                for col in trace["position"].T
            ]
        )
        return float(
            np.sqrt(
                np.mean(
                    np.sum((prediction[mask] - target["position"][mask]) ** 2, axis=1)
                )
            )
            / 0.02
        )
    from fitting.objective import orientation_error_deg

    prediction, orientation = aligned_prediction(trace)
    reference = _CONTEXT["registered"]
    mask = reference["cycle"] == 1 if train else reference["cycle"] != 1
    position_sq = np.sum((prediction - reference["position_mm"]) ** 2, axis=1) / 20**2
    orientation_sq = (
        orientation_error_deg(reference["orientation"], orientation) ** 2 / 40**2
    )
    return float(np.sqrt(0.5 * np.mean(position_sq[mask] + orientation_sq[mask])))


def metrics(trace, backend):
    t, p, q = trace["time"], trace["position"], trace["quaternion"]
    if not all(np.isfinite(x).all() for x in (t, p, q)):
        raise FloatingPointError("nonfinite output trace")
    unique = np.r_[True, np.diff(t) > 1e-10]
    tu, pu = t[unique], p[unique]
    speed = np.linalg.norm(np.diff(pu, axis=0), axis=1) / np.diff(tu)
    hf = pu[1:-1] - (pu[:-2] + pu[2:]) / 2
    displacement = np.linalg.norm(p - p[0], axis=1) * 1000
    areas = {}
    for cycle in sorted(set(trace["cycle"])):
        sel = trace["cycle"] == cycle
        if backend == "newton" and cycle == 3:
            continue
        x = displacement[sel]
        f = trace["force"][sel]
        areas[f"area_cycle_{cycle}_N_mm"] = float(
            abs(np.dot(np.diff(x, append=x[0]), (f + np.roll(f, -1)) / 2))
        )
    hold = pu[tu >= 0.6] if backend == "newton" else pu[tu >= tu[-1] - 0.5]
    peaks = trace.get("peak_joint_rotation_rad", np.array([]))
    return dict(
        finite=True,
        frames=len(tu),
        peak_tip_speed_m_s=float(speed.max(initial=0)),
        peak_joint_rotation_deg=float(np.degrees(peaks.max(initial=0))),
        quaternion_norm_error=float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1))),
        high_frequency_tip_residual_mm=float(
            1000 * np.sqrt(np.mean(np.sum(hf**2, axis=1)))
        ),
        recovery_oscillation_mm=float(
            1000 * np.sqrt(np.mean(np.sum((hold - hold.mean(0)) ** 2, axis=1)))
        ),
        peak_displacement_mm=float(displacement.max()),
        **areas,
    )


def evaluate(job):
    start = time.monotonic()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            trace = (
                newton_simulation(job)
                if job["backend"] == "newton"
                else overdamped_simulation(job)
            )
            value = loss(trace, job["backend"], True)
            if not math.isfinite(value):
                raise FloatingPointError("nonfinite objective")
            result = dict(score=value, finite=True, elapsed_s=time.monotonic() - start)
            if job["mode"] != "score":
                result.update(metrics(trace, job["backend"]))
                result["validation_score"] = loss(trace, job["backend"], False)
                result["trace"] = trace
            return result
    except (FloatingPointError, OverflowError, ValueError, RuntimeError) as exc:
        return dict(
            score=1e6,
            finite=False,
            error=f"{type(exc).__name__}: {exc}",
            elapsed_s=time.monotonic() - start,
        )


def csv_write(path, rows):
    import csv

    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_trace(output, key, result):
    trace = result.pop("trace", None)
    if trace is not None:
        np.savez_compressed(output / "traces" / (key + ".npz"), **trace)
    return result


def scenarios(protocol):
    out = []
    for index, damping in enumerate(protocol["overdamped"]["damping_time_s"]):
        out.append(
            dict(
                id=f"od_{index}",
                backend="overdamped",
                damping_time_s=damping,
                law="rotational",
            )
        )
    for name, (annealing, joint) in zip(
        protocol["newton"]["condition_names"],
        protocol["newton"]["conditions"],
        strict=True,
    ):
        out.append(
            dict(
                id=f"newton_{name}",
                backend="newton",
                annealing=annealing,
                joint_damping=joint,
                law="maxwell",
            )
        )
    return out


def make_job(scenario, protocol, mode, substeps=None, parameters=None, law=None):
    job = dict(scenario, mode=mode)
    if scenario["backend"] == "newton":
        job.update(
            duration=0.3 if mode == "score" else 1.0,
            substeps=substeps or protocol["newton"]["fit_substeps"],
            parameters=parameters or protocol["newton"]["target_parameters"],
            law=law or scenario["law"],
        )
    else:
        job["substeps"] = substeps or protocol["overdamped"]["fit_substeps"]
        if parameters is not None:
            job["parameters"] = parameters
    return job


def fitting(output, pool, scenario, protocol, seed, progress, evaluations):
    import cma

    backend = scenario["backend"]
    bounds = np.asarray(protocol[backend]["bounds"], float)
    if backend == "newton":
        initial = np.array(protocol[backend]["target_parameters"])
    else:
        m = _CONTEXT["baseline_parameters"]
        initial = np.array(
            [
                m["stiffness"],
                m["branch_ratio"],
                m["relaxation_time_s"],
                m["yield_angle_deg"][0],
                m["plastic_rate_s_inv"],
            ]
        )
    low, span = np.log(bounds[:, 0]), np.log(bounds[:, 1] / bounds[:, 0])
    decode = lambda x: np.exp(low + np.asarray(x) * span).tolist()
    start = np.clip((np.log(initial) - low) / span, 1e-10, 1 - 1e-10)
    basejob = make_job(scenario, protocol, "score", parameters=initial.tolist())
    initial_result = pool.submit(evaluate, basejob).result()
    evaluations.append(
        dict(
            scenario=scenario["id"],
            backend=backend,
            seed=seed,
            generation=0,
            candidate=0,
            parameters=json.dumps(initial.tolist()),
            **initial_result,
        )
    )
    best = (initial_result["score"], initial.tolist(), 0)
    key = f"{scenario['id']}_seed{seed}"
    settings = protocol["optimizer"]
    strategy = cma.CMAEvolutionStrategy(
        start,
        settings["sigma_in_normalized_log_space"],
        dict(
            bounds=[np.zeros(len(start)), np.ones(len(start))],
            popsize=settings["population"],
            seed=seed,
            verbose=-9,
        ),
    )
    history = []
    for generation in range(1, settings["generations"] + 1):
        solutions = strategy.ask()
        physical = [decode(x) for x in solutions]
        jobs = [make_job(scenario, protocol, "score", parameters=p) for p in physical]
        results = list(pool.map(evaluate, jobs))
        scores = [row["score"] for row in results]
        strategy.tell(solutions, scores)
        for candidate, (values, row) in enumerate(zip(physical, results, strict=True)):
            evaluations.append(
                dict(
                    scenario=scenario["id"],
                    backend=backend,
                    seed=seed,
                    generation=generation,
                    candidate=candidate,
                    parameters=json.dumps(values),
                    **row,
                )
            )
            if row["score"] < best[0]:
                best = (row["score"], values, generation)
        history.append(
            dict(
                generation=generation,
                best_training_score=best[0],
                generation_best=min(scores),
            )
        )
        csv_write(output / "evaluations.csv", evaluations)
        progress.update(
            phase="refit",
            scenario=scenario["id"],
            seed=seed,
            generation=generation,
            best_training_score=best[0],
            last_update=time.time(),
        )
        write_json(output / "progress.json", progress)
        print(
            f"{key} generation {generation}/{settings['generations']} best={best[0]:.6g}",
            flush=True,
        )
    values = best[1]
    fit = dict(
        scenario,
        seed=seed,
        parameters=values,
        training_score=best[0],
        best_generation=best[2],
        initial_training_score=initial_result["score"],
        budget_generations=settings["generations"],
        population=settings["population"],
        search_history=history,
        validation=None,
        fine_validation=None,
        failed_evaluations=sum(
            not r["finite"]
            for r in evaluations
            if r["scenario"] == scenario["id"] and r["seed"] == seed
        ),
    )
    write_json(output / "fits" / (key + ".json"), fit)
    row = dict(
        scenario=scenario["id"],
        backend=backend,
        seed=seed,
        training_score=best[0],
        initial_training_score=initial_result["score"],
        validation_score=None,
        fine_validation_score=None,
        finite=None,
        failed_evaluations=fit["failed_evaluations"],
    )
    names = (
        ["youngs_modulus_pa", "branch_modulus_pa", "relaxation_time_s"]
        if backend == "newton"
        else [
            "youngs_modulus_pa",
            "branch_ratio",
            "relaxation_time_s",
            "yield_angle_deg",
            "plastic_rate_s_inv",
        ]
    )
    row.update(zip(names, values))
    return row


def validate_selected_fits(output, pool, refits, all_scenarios, protocol, progress):
    """Validation is a separate phase; it cannot influence candidate selection."""
    scenarios_by_name = {row["id"]: row for row in all_scenarios}
    futures = {}
    for index, row in enumerate(refits):
        key = f"{row['scenario']}_seed{row['seed']}"
        fit = json.loads((output / "fits" / (key + ".json")).read_text())
        scenario = scenarios_by_name[row["scenario"]]
        for fine in (False, True):
            steps = (
                protocol[row["backend"]]["frozen_substeps"][-1]
                if fine
                else protocol[row["backend"]]["fit_substeps"]
            )
            job = make_job(
                scenario,
                protocol,
                "validation",
                substeps=steps,
                parameters=fit["parameters"],
            )
            futures[pool.submit(evaluate, job)] = (index, key, fine)
    for count, future in enumerate(as_completed(futures), 1):
        index, key, fine = futures[future]
        result = future.result()
        save_trace(output, key + ("_fine" if fine else ""), result)
        path = output / "fits" / (key + ".json")
        fit = json.loads(path.read_text())
        fit["fine_validation" if fine else "validation"] = result
        write_json(path, fit)
        row = refits[index]
        row["fine_validation_score" if fine else "validation_score"] = result.get(
            "validation_score"
        )
        row["fine_finite" if fine else "finite"] = result["finite"]
        csv_write(output / "refit_results.csv", refits)
        progress.update(
            phase="validation",
            completed=count,
            total=len(futures),
            last_update=time.time(),
        )
        write_json(output / "progress.json", progress)
        print(
            f"Validation {count}/{len(futures)} {key} fine={fine} finite={result['finite']}",
            flush=True,
        )


def timestep_comparison(output):
    rows = []
    for p in (output / "traces").glob("*.npz"):
        name = p.stem
        if name.endswith("_fine"):
            continue
        if "_steps" in name:
            prefix, step = name.rsplit("_steps", 1)
            choices = sorted(
                (output / "traces").glob(prefix + "_steps*.npz"),
                key=lambda f: int(f.stem.rsplit("_steps", 1)[1]),
            )
            if len(choices) < 2 or p != choices[0]:
                continue
            high = choices[-1]
        elif "_seed" in name:
            high = p.with_name(name + "_fine.npz")
            if not high.exists():
                continue
        else:
            continue
        a = np.load(p)
        b = np.load(high)
        pred = np.column_stack(
            [np.interp(a["time"], b["time"], col) for col in b["position"].T]
        )
        qa = a["quaternion"].copy()
        qb = np.column_stack(
            [np.interp(a["time"], b["time"], col) for col in b["quaternion"].T]
        )
        qa /= np.linalg.norm(qa, axis=1, keepdims=True)
        qb /= np.linalg.norm(qb, axis=1, keepdims=True)
        angle = np.degrees(2 * np.arccos(np.clip(np.abs((qa * qb).sum(1)), 0, 1)))
        rows.append(
            dict(
                orientation_rmse_deg=float(np.sqrt(np.mean(angle**2))),
                trace=name,
                reference=high.stem,
                tip_rmse_mm=float(
                    1000 * np.sqrt(np.mean(np.sum((a["position"] - pred) ** 2, axis=1)))
                ),
                max_tip_difference_mm=float(
                    1000 * np.max(np.linalg.norm(a["position"] - pred, axis=1))
                ),
            )
        )
    csv_write(output / "timestep_comparison.csv", rows)
    return rows


@click.command()
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option(
    "--plan",
    type=click.Path(exists=True, path_type=Path),
    default=ROOT / "experiments/damping_sensitivity_plan.json",
)
@click.option("--workers", type=click.IntRange(min=1), default=6)
def main(output, plan, workers):
    """Execute the prospective matrix and equal-budget refits in a new directory."""
    plan = plan.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for subdir in ("traces", "fits", "figures"):
        (output / subdir).mkdir()
    protocol = json.loads(plan.read_text())
    protocol["workers"] = workers
    write_json(output / "protocol.json", protocol)
    protected = file_manifest(ROOT / "output", output)
    write_json(output / "baseline_manifest.json", protected)
    sources = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*ROOT.joinpath("spirob").rglob("*.py"), Path(__file__), plan]
    }
    write_json(
        output / "source_manifest.json",
        dict(
            sources=sources,
            versions={
                name: importlib.metadata.version(name)
                for name in ("numpy", "cma", "click", "warp-lang", "newton")
            },
        ),
    )
    write_json(
        output / "progress.json",
        dict(phase="reference_preparation", last_update=time.time()),
    )
    raw = json.loads((ROOT / protocol["baseline_fit"]).read_text())
    write_json(output / "baseline_fit.json", raw)
    from simulation import replay_input, simulate
    from fitting.objective import RegisteredFitness

    _, tendon, cycles = replay_input(Path(raw["source"]))
    baseline, _, _ = simulate(
        cycles, raw["material_and_robot"], raw.get("replay_substeps", 4)
    )
    registration = RegisteredFitness(cycles, baseline, tendon)
    observed = np.concatenate(
        [
            np.column_stack(
                (
                    c.time - cycles[0].time[0],
                    c.position,
                    c.quaternion,
                    np.clip(c.tensions[:, tendon - 1], 0, 50),
                    np.full(len(c.time), c.number),
                )
            )
            for c in cycles
        ]
    )
    np.savez_compressed(
        output / "traces/observed.npz",
        time=observed[:, 0],
        position=observed[:, 1:4],
        quaternion=observed[:, 4:8],
        force=observed[:, 8],
        cycle=observed[:, 9].astype(int),
    )
    context = dict(
        protocol=protocol,
        baseline_parameters=raw["material_and_robot"],
        source=raw["source"],
        tendon=tendon,
        registered=dict(
            time=registration.time,
            cycle=registration.ids,
            position_mm=registration.pos,
            orientation=registration.orientation,
        ),
    )
    initialize(context)
    target_job = make_job(scenarios(protocol)[4], protocol, "validation")
    target = newton_simulation(target_job)
    context["newton_target"] = target
    _CONTEXT["newton_target"] = target
    np.savez_compressed(output / "traces/newton_target.npz", **target)
    progress = dict(phase="frozen", start_time=time.time(), last_update=time.time())
    write_json(output / "progress.json", progress)
    all_scenarios = scenarios(protocol)
    frozen = []
    evaluations = []
    refits = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(context,),
    ) as pool:
        jobs = []
        for scenario in all_scenarios:
            laws = (
                protocol["newton"]["frozen_laws"]
                if scenario["backend"] == "newton"
                else [scenario["law"]]
            )
            for law in laws:
                for steps in protocol[scenario["backend"]]["frozen_substeps"]:
                    jobs.append(
                        make_job(scenario, protocol, "frozen", substeps=steps, law=law)
                    )
        futures = {pool.submit(evaluate, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            result = future.result()
            key = f"{job['id']}_{job['law']}_steps{job['substeps']}"
            save_trace(output, key, result)
            frozen.append(
                dict(
                    scenario=job["id"],
                    backend=job["backend"],
                    law=job["law"],
                    substeps=job["substeps"],
                    **result,
                )
            )
            csv_write(output / "frozen_metrics.csv", frozen)
            progress.update(
                phase="frozen",
                completed=len(frozen),
                total=len(jobs),
                last_update=time.time(),
            )
            write_json(output / "progress.json", progress)
            print(
                f"Frozen {len(frozen)}/{len(jobs)} {key} finite={result['finite']}",
                flush=True,
            )
        for scenario in all_scenarios:
            for seed in protocol["optimizer"]["seeds"]:
                refits.append(
                    fitting(
                        output, pool, scenario, protocol, seed, progress, evaluations
                    )
                )
                csv_write(output / "refit_results.csv", refits)
        validate_selected_fits(output, pool, refits, all_scenarios, protocol, progress)
    timestep_comparison(output)
    verify_manifest(protected)
    progress.update(
        phase="complete",
        last_update=time.time(),
        elapsed_s=time.time() - progress["start_time"],
    )
    write_json(output / "progress.json", progress)
    write_json(
        output / "summary.json",
        dict(
            status="complete",
            frozen_cases=len(frozen),
            refits=len(refits),
            evaluations=len(evaluations),
            failed_frozen=sum(not row["finite"] for row in frozen),
            preserved_original_files=len(protected),
            finite_refits=sum(row["finite"] for row in refits),
            elapsed_s=progress["elapsed_s"],
        ),
    )
    from experiments.damping_sensitivity_report import generate_report

    generate_report(output)
    print("Study complete:", output, flush=True)


if __name__ == "__main__":
    main()
