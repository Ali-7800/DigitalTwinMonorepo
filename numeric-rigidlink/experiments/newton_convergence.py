"""Compare corrected Newton dynamics with immutable pre-fix damping results.

Run with ``python -m experiments.newton_convergence --output output/<new-dir>``.
The protocol, progress, raw traces, and numerical acceptance checks are saved.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from multiprocessing import get_context
from pathlib import Path
import time
import click
import numpy as np
from experiments import damping_sensitivity as study
from spirob.paths import ROOT


def pose_difference(a, b):
    """RMS position and quaternion geodesic errors at common recorded times."""
    if not np.array_equal(a["time"], b["time"]):
        raise ValueError("Comparison requires identical sample times")
    position = np.linalg.norm(a["position"] - b["position"], axis=1) * 1000
    qa, qb = a["quaternion"], b["quaternion"]
    qa = qa / np.linalg.norm(qa, axis=1, keepdims=True)
    qb = qb / np.linalg.norm(qb, axis=1, keepdims=True)
    angles = np.degrees(2 * np.arccos(np.clip(abs((qa * qb).sum(1)), 0, 1)))
    return dict(
        tip_rms_mm=float(np.sqrt(np.mean(position**2))),
        tip_max_mm=float(position.max()),
        orientation_rms_deg=float(np.sqrt(np.mean(angles**2))),
        orientation_max_deg=float(angles.max()),
    )


def run_case(job):
    start = time.monotonic()
    trace = (
        study.newton_simulation(job)
        if job["backend"] == "newton" else study.overdamped_simulation(job)
    )
    if not all(np.isfinite(x).all() for x in trace.values()):
        raise FloatingPointError(f"Nonfinite state: {job['key']}")
    return trace, dict(
        key=job["key"], backend=job["backend"],
        integration=job.get("integration", "overdamped"),
        condition=job["condition"], law=job["law"], substeps=job["substeps"],
        annealing=job.get("annealing"), joint_damping=job.get("joint_damping"),
        damping_time_s=job.get("damping_time_s"),
        elapsed_s=time.monotonic() - start,
        **study.metrics(trace, job["backend"]),
    )


def load_trace(output, key):
    with np.load(output / "traces" / (key + ".npz")) as data:
        return dict(data)


def comparisons(output, baseline, protocol):
    convergence, changes, repeats = [], [], []
    for law in ("linear", "maxwell"):
        for name in protocol["newton"]["condition_names"]:
            rows = []
            for coarse, fine in ((32, 64), (64, 128), (128, 256)):
                a = load_trace(output, f"implicit_{name}_{law}_steps{coarse}")
                b = load_trace(output, f"implicit_{name}_{law}_steps{fine}")
                row = dict(condition=name, law=law, coarse_substeps=coarse,
                           fine_substeps=fine, **pose_difference(a, b))
                rows.append(row)
                convergence.append(row)
            rows[-1]["passes_pose_tolerance"] = (
                rows[-1]["tip_rms_mm"] < 0.5
                and rows[-1]["orientation_rms_deg"] < 0.5
            )
            rows[-1]["decreases_with_refinement"] = (
                rows[-1]["tip_rms_mm"] < rows[-2]["tip_rms_mm"]
            )
            a = load_trace(baseline, f"newton_{name}_{law}_steps128")
            b = load_trace(output, f"implicit_{name}_{law}_steps128")
            changes.append(dict(condition=name, law=law, **pose_difference(a, b)))
    for key in (
        [f"newton_baseline_{law}_steps{n}" for law in ("linear", "maxwell") for n in (64, 128)]
        + [f"od_{i}_rotational_steps{n}" for i in range(4) for n in (4, 8)]
    ):
        a, b = load_trace(baseline, key), load_trace(output, key)
        exact = a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
        repeats.append(dict(key=key, bitwise_equal=exact, **pose_difference(a, b)))
    study.csv_write(output / "convergence.csv", convergence)
    study.csv_write(output / "solver_changes.csv", changes)
    study.csv_write(output / "baseline_replays.csv", repeats)
    accepted = all(
        r["passes_pose_tolerance"] and r["decreases_with_refinement"]
        for r in convergence if r["fine_substeps"] == 256
    ) and all(r["bitwise_equal"] for r in repeats)
    return accepted, convergence, repeats


@click.command()
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--baseline", type=click.Path(exists=True, path_type=Path),
              default=ROOT / "output/damping-sensitivity-20261204", show_default=True)
@click.option("--workers", type=click.IntRange(min=1), default=6, show_default=True)
@click.option("--refit/--no-refit", default=True, show_default=True)
def main(output, baseline, workers, refit):
    start = time.time()
    output, baseline = output.resolve(), baseline.resolve()
    if output == baseline or baseline in output.parents:
        raise click.ClickException("Choose an output outside the baseline folder")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists():
        raise click.ClickException("Study output already exists; choose a new folder")
    manifest_path = output / "baseline_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        study.verify_manifest(manifest)
    else:
        manifest = study.file_manifest(ROOT / "output", output)
        study.write_json(manifest_path, manifest)
    protocol = deepcopy(json.loads((baseline / "protocol.json").read_text()))
    protocol.update(
        question="Does implicit articulated integration remove XPBD timestep dependence without retuning material parameters?",
        baseline=str(baseline), integration="implicit", workers=workers,
        acceptance={
            "fine_pair_substeps": [128, 256], "tip_rms_mm_below": 0.5,
            "orientation_rms_deg_below": 0.5, "require_decreasing_tip_error": True,
            "require_legacy_and_overdamped_bitwise_replays": True,
            "scope": "Two 3 N synthetic cycles plus recovery; not a guarantee for arbitrary contact or loading",
        },
        refit=refit,
        refit_target="Corrected Maxwell baseline at 256 substeps; independent of the invalid XPBD synthetic target",
        refit_scope="Same 2 seeds / 8 generations / 6 population; cycle 1 train, cycle 2 and recovery validate. Original production fits are never overwritten.",
    )
    protocol["newton"].update(frozen_substeps=[64, 256])
    study.write_json(output / "protocol.json", protocol)
    raw = json.loads((baseline / "baseline_fit.json").read_text())
    context = dict(protocol=protocol, baseline_parameters=raw["material_and_robot"],
                   source=raw["source"], tendon=raw["active_tendon"])
    versions = {p: importlib.metadata.version(p) for p in ("newton", "warp-lang", "numpy", "cma")}
    sources = [*ROOT.glob("spirob/**/*.py"), *ROOT.glob("experiments/*.py"), *ROOT.glob("configs/*.json")]
    study.write_json(output / "source_manifest.json", dict(
        versions=versions,
        files={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    ))
    jobs = []
    scenarios = []
    for name, (annealing, damping) in zip(
        protocol["newton"]["condition_names"], protocol["newton"]["conditions"], strict=True
    ):
        scenario = dict(id=f"newton_{name}", backend="newton", condition=name,
                        integration="implicit", annealing=annealing,
                        joint_damping=damping, law="maxwell")
        scenarios.append(scenario)
        for law in ("linear", "maxwell"):
            for n in (32, 64, 128, 256):
                job = study.make_job(scenario, protocol, "frozen", substeps=n, law=law)
                job.update(key=f"implicit_{name}_{law}_steps{n}", record_states=True)
                jobs.append(job)
    for law in ("linear", "maxwell"):
        for n in (64, 128):
            jobs.append(dict(
                key=f"newton_baseline_{law}_steps{n}", backend="newton",
                condition="baseline", integration="xpbd_legacy", annealing=10.,
                joint_damping=0.15, law=law, substeps=n, duration=1., mode="frozen",
                parameters=protocol["newton"]["target_parameters"],
            ))
    for i, damping in enumerate(protocol["overdamped"]["damping_time_s"]):
        for n in (4, 8):
            jobs.append(dict(
                key=f"od_{i}_rotational_steps{n}", backend="overdamped",
                condition=str(damping), law="rotational", substeps=n,
                damping_time_s=damping, mode="frozen",
            ))
    # Longer zero-extra-damping recovery probes expose delayed energy growth.
    for law in ("linear", "maxwell"):
        for n in (128, 256):
            jobs.append(dict(
                key=f"implicit_zero_{law}_long_steps{n}", backend="newton",
                condition="zero_long", integration="implicit", annealing=0.,
                joint_damping=0., law=law, substeps=n, duration=3., mode="frozen",
                parameters=protocol["newton"]["target_parameters"], record_states=True,
            ))
    (output / "traces").mkdir()
    rows, failures = [], []
    progress = dict(phase="frozen", total=len(jobs), complete=0, started=start)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=study.initialize, initargs=(context,)) as pool:
        futures = {pool.submit(run_case, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                trace, row = future.result()
                np.savez_compressed(output / "traces" / (job["key"] + ".npz"), **trace)
                rows.append(row)
                print(f"{job['key']}: peak {row['peak_displacement_mm']:.4f} mm", flush=True)
            except Exception as exc:
                failures.append(dict(key=job["key"], error=f"{type(exc).__name__}: {exc}"))
                print(f"FAILED {job['key']}: {exc}", flush=True)
            progress.update(complete=len(rows) + len(failures), last_update=time.time())
            study.write_json(output / "progress.json", progress)
            study.csv_write(output / "frozen_metrics.csv", rows)
            study.write_json(output / "failures.json", failures)
    study.verify_manifest(manifest)
    if failures:
        raise click.ClickException(f"{len(failures)} cases failed; see failures.json")
    accepted, convergence, repeats = comparisons(output, baseline, protocol)
    study.write_json(output / "acceptance.json", dict(accepted=accepted))
    if not accepted:
        raise click.ClickException("Convergence/replay checks failed; refits were not started")
    refits, evaluations = [], []
    if refit:
        context["newton_target"] = load_trace(output, "implicit_baseline_maxwell_steps256")
        study._CONTEXT = context
        (output / "fits").mkdir()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=study.initialize, initargs=(context,)) as pool:
            for scenario in scenarios:
                for seed in protocol["optimizer"]["seeds"]:
                    row = study.fitting(output, pool, scenario, protocol, seed, progress, evaluations)
                    refits.append(row)
                    study.csv_write(output / "refit_results.csv", refits)
            study.validate_selected_fits(output, pool, refits, scenarios, protocol, progress)
    study.verify_manifest(manifest)
    study.write_json(output / "summary.json", dict(
        status="complete", accepted=accepted, frozen_cases=len(rows),
        failed_frozen=len(failures), refits=len(refits), evaluations=len(evaluations),
        preserved_original_files=len(manifest), elapsed_s=time.time() - start,
        exact_baseline_replays=sum(r["bitwise_equal"] for r in repeats),
        fine_tip_rms_max_mm=max(r["tip_rms_mm"] for r in convergence if r["fine_substeps"] == 256),
        fine_orientation_rms_max_deg=max(r["orientation_rms_deg"] for r in convergence if r["fine_substeps"] == 256),
    ))
    progress.update(phase="complete", finished=time.time())
    study.write_json(output / "progress.json", progress)
    print("Completed convergence, damping, and baseline preservation checks.", flush=True)


if __name__ == "__main__":
    main()
