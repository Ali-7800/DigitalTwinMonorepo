"""Composable stages behind the numbered paper scripts."""

from __future__ import annotations

import csv
import json
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .io import import_hardware_episode
from .metrics import EvaluationRecord, cluster_bootstrap, evaluate_prediction
from .models import JointBaseline
from .provenance import create_run_directory, file_hash, write_provenance
from .schema import (
    EpisodeData,
    JointPrediction,
    load_episode,
    save_episode,
    validate_episode,
)
from .sensors import SensorView
from .simulation import generate_synthetic_episode
from .splits import SplitManifest
from .statistics import paired_sensor_comparisons


METRICS = (
    "position_rmse_mm",
    "position_mae_mm",
    "tip_error_mm",
    "orientation_error_deg",
    "contact_auroc",
    "contact_auprc",
    "contact_f1",
    "contact_precision",
    "contact_recall",
    "contact_brier",
    "contact_ece",
    "contact_mask_f1",
    "contact_mask_iou",
    "contact_location_mae_mm",
    "contact_location_mae_normalized",
)


def _json_ready(value: Any) -> Any:
    """Convert NumPy values and non-finite floats to strict JSON values."""

    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def episode_paths(root: str | Path) -> list[Path]:
    return sorted(
        path.with_suffix("")
        for path in Path(root).glob("*.npz")
        if path.with_suffix(".json").exists()
    )


def load_episodes(root: str | Path) -> list[EpisodeData]:
    paths = episode_paths(root)
    if not paths:
        raise FileNotFoundError(f"no canonical episodes found in {root}")
    return [load_episode(path) for path in paths]


def write_dataset_manifest(
    episodes: Iterable[EpisodeData], root: str | Path, target: str | Path
) -> Path:
    root_path = Path(root)
    rows = []
    for episode in episodes:
        stem = root_path / episode.episode_id
        rows.append(
            {
                "episode_id": episode.episode_id,
                "recording_day": episode.metadata["recording_day"],
                "trajectory_id": episode.metadata["trajectory_id"],
                "fixture_id": episode.metadata.get("fixture_id"),
                "data_status": episode.metadata["data_status"],
                "n_frames": episode.n_frames,
                "n_stations": episode.n_stations,
                "n_tendons": episode.n_tendons,
                "npz_sha256": file_hash(stem.with_suffix(".npz")),
                "metadata_sha256": file_hash(stem.with_suffix(".json")),
            }
        )
    destination = Path(target)
    destination.write_text(
        json.dumps({"schema_version": 1, "episodes": rows}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return destination


def import_hardware_dataset(
    export_root: str | Path, canonical_root: str | Path, sample_rate_hz: float
) -> list[EpisodeData]:
    destination = Path(canonical_root)
    destination.mkdir(parents=True, exist_ok=True)
    episodes = []
    for metadata_path in sorted(Path(export_root).glob("*/metadata.json")):
        episode = import_hardware_episode(
            metadata_path.parent, sample_rate_hz=sample_rate_hz
        )
        save_episode(episode, destination / episode.episode_id)
        episodes.append(episode)
    if not episodes:
        raise FileNotFoundError(f"no episode export directories found in {export_root}")
    return episodes


def generate_simulation_dataset(
    config: dict[str, Any], canonical_root: str | Path, seed: int
) -> list[EpisodeData]:
    simulation = config.get("simulation", {})
    n_episodes = int(simulation.get("n_episodes", 12))
    days = int(simulation.get("recording_days", 3))
    destination = Path(canonical_root)
    destination.mkdir(parents=True, exist_ok=True)
    episodes = []
    fixtures = simulation.get("fixtures", ["sphere", "cylinder", "none"])
    for index in range(n_episodes):
        episode = generate_synthetic_episode(
            f"sim-{index:04d}",
            seed=seed + index,
            n_frames=int(simulation.get("n_frames", 120)),
            n_stations=int(simulation.get("n_stations", 12)),
            n_tendons=int(simulation.get("n_tendons", 3)),
            sample_rate_hz=float(config.get("sample_rate_hz", 50.0)),
            recording_day=f"sim-day-{index % days}",
            # Cross fixture type with recording day instead of confounding them.
            fixture_type=fixtures[(index // days) % len(fixtures)],
        )
        save_episode(episode, destination / episode.episode_id)
        episodes.append(episode)
    return episodes


def validate_dataset(episodes: Iterable[EpisodeData]) -> dict[str, Any]:
    report = {"episodes": [], "valid": True}
    for episode in episodes:
        warnings = validate_episode(episode)
        report["episodes"].append(
            {"episode_id": episode.episode_id, "warnings": warnings}
        )
    return report


def concatenate_features(
    episodes: list[EpisodeData], view: SensorView, seed: int
) -> np.ndarray:
    return np.concatenate(
        [view.transform(episode, seed=seed) for episode in episodes], axis=0
    )


def _save_prediction(path: Path, prediction: JointPrediction) -> None:
    np.savez_compressed(
        path,
        position_world_m=prediction.position_world_m,
        orientation_world_quat_xyzw=prediction.orientation_world_quat_xyzw,
        contact_probability=prediction.contact_probability,
        primary_contact_s=prediction.primary_contact_s,
    )


def load_prediction(path: str | Path) -> JointPrediction:
    with np.load(path, allow_pickle=False) as raw:
        return JointPrediction(**{name: raw[name] for name in raw.files})


def run_baselines(
    episodes: list[EpisodeData],
    split: SplitManifest,
    run_dir: str | Path,
    config: dict[str, Any],
    *,
    seed_override: int | None = None,
) -> list[EvaluationRecord]:
    for name in ("metrics", "predictions", "checkpoints", "figures", "tables", "logs"):
        (Path(run_dir) / name).mkdir(parents=True, exist_ok=True)
    lookup = {episode.episode_id: episode for episode in episodes}
    train = [lookup[name] for name in split.train]
    test = [lookup[name] for name in split.test]
    tiers = config.get("sensor_tiers", ["S4", "S5"])
    models = config.get("models", ["mean", "ridge"])
    seeds = [seed_override] if seed_override is not None else config.get("seeds", [0])
    records: list[EvaluationRecord] = []
    prediction_manifest = []
    for tier in tiers:
        window_s = float(config.get("window_s", 0.5 if tier in {"S4", "S5"} else 0.0))
        view = SensorView(tier=tier, window_s=window_s)
        for seed in seeds:
            X_train = concatenate_features(train, view, int(seed))
            for model_name in models:
                model = JointBaseline(
                    kind=model_name,
                    seed=int(seed),
                    alpha=float(config.get("ridge_alpha", 1.0)),
                )
                model.fit(X_train, train)
                for episode in test:
                    prediction = model.predict(view.transform(episode, seed=int(seed)))
                    filename = (
                        f"{model_name}-{tier}-seed{seed}-{episode.episode_id}.npz"
                    )
                    _save_prediction(
                        Path(run_dir) / "predictions" / filename, prediction
                    )
                    prediction_manifest.append(
                        {
                            "episode_id": episode.episode_id,
                            "model": model_name,
                            "sensor_tier": tier,
                            "seed": int(seed),
                            "path": filename,
                        }
                    )
                    records.append(
                        evaluate_prediction(
                            episode,
                            prediction,
                            model=model_name,
                            sensor_tier=tier,
                            seed=int(seed),
                        )
                    )
    (Path(run_dir) / "predictions" / "manifest.json").write_text(
        json.dumps(prediction_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_records(records, Path(run_dir) / "metrics" / "episode_metrics.csv")
    write_summary(
        records,
        Path(run_dir) / "metrics" / "summary.json",
        iterations=int(config.get("bootstrap_iterations", 2000)),
    )
    configured_tiers = [str(value) for value in tiers]
    pairs = list(zip(configured_tiers[:-1], configured_tiers[1:]))
    if (
        "S4" in configured_tiers
        and "S5" in configured_tiers
        and ("S4", "S5") not in pairs
    ):
        pairs.append(("S4", "S5"))
    comparisons = []
    for metric in ("position_rmse_mm", "orientation_error_deg", "contact_auprc"):
        comparisons.extend(
            paired_sensor_comparisons(records, metric=metric, pairs=pairs)
        )
    (Path(run_dir) / "metrics" / "paired_comparisons.json").write_text(
        json.dumps(_json_ready(comparisons), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return records


def write_records(records: list[EvaluationRecord], path: str | Path) -> None:
    destination = Path(path)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0].as_dict()) if records else ["episode_id"]
        )
        writer.writeheader()
        for record in records:
            writer.writerow(record.as_dict())


def read_records(path: str | Path) -> list[EvaluationRecord]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return [
            EvaluationRecord(
                **{
                    key: (
                        int(value)
                        if key == "seed"
                        else value
                        if key in {"episode_id", "model", "sensor_tier"}
                        else float(value)
                    )
                    for key, value in row.items()
                }
            )
            for row in csv.DictReader(stream)
        ]


def write_summary(
    records: list[EvaluationRecord], path: str | Path, *, iterations: int = 2000
) -> None:
    grouped: dict[tuple[str, str, int], list[EvaluationRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.model, record.sensor_tier, record.seed)].append(record)
    summary = []
    for (model, tier, seed), group in sorted(grouped.items()):
        row: dict[str, Any] = {
            "model": model,
            "sensor_tier": tier,
            "seed": seed,
            "n_episodes": len(group),
        }
        for metric in METRICS:
            row[metric] = cluster_bootstrap(
                group, metric, iterations=iterations, seed=seed
            )
        summary.append(row)
    Path(path).write_text(
        json.dumps(
            _json_ready({"bootstrap_unit": "episode", "groups": summary}),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def profile_baseline(
    episodes: list[EpisodeData],
    split: SplitManifest,
    config: dict[str, Any],
    seed: int = 0,
) -> list[dict[str, Any]]:
    lookup = {episode.episode_id: episode for episode in episodes}
    train = [lookup[name] for name in split.train]
    test_episode = lookup[split.test[0]]
    results = []
    for tier in config.get("sensor_tiers", ["S4", "S5"]):
        view = SensorView(tier=tier, window_s=float(config.get("window_s", 0.5)))
        X_train = concatenate_features(train, view, seed)
        X_test = view.transform(test_episode, seed=seed)
        for name in config.get("models", ["mean", "ridge"]):
            model = JointBaseline(kind=name, seed=seed).fit(X_train, train)
            durations = []
            tracemalloc.start()
            for _ in range(10):
                start = time.perf_counter()
                model.predict(X_test)
                durations.append(time.perf_counter() - start)
            _, peak_memory = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results.append(
                {
                    "model": name,
                    "sensor_tier": tier,
                    "frames": len(X_test),
                    "median_ms_per_frame": 1000
                    * float(np.median(durations))
                    / len(X_test),
                    "parameter_count": _parameter_count(model),
                    "peak_python_memory_kib": peak_memory / 1024,
                }
            )
    return results


def _parameter_count(value: Any, seen: set[int] | None = None) -> int:
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        return int(value.size)
    if isinstance(value, dict):
        return sum(_parameter_count(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_parameter_count(item, seen) for item in value)
    if hasattr(value, "__dict__"):
        return sum(_parameter_count(item, seen) for item in vars(value).values())
    return 0


def make_paper_assets(run_dir: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(run_dir)
    records = read_records(root / "metrics" / "episode_metrics.csv")
    if not records:
        raise ValueError("no frozen evaluation records")
    groups: dict[tuple[str, str], list[EvaluationRecord]] = defaultdict(list)
    for record in records:
        groups[(record.model, record.sensor_tier)].append(record)
    labels = [f"{model}\n{tier}" for model, tier in sorted(groups)]
    pose = [
        np.nanmean([r.position_rmse_mm for r in groups[key]]) for key in sorted(groups)
    ]
    contact = [
        np.nanmean([r.contact_auprc for r in groups[key]]) for key in sorted(groups)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    axes[0].bar(labels, pose, color="#4472C4")
    axes[0].set_ylabel("Position RMSE (mm)")
    axes[1].bar(labels, contact, color="#ED7D31")
    axes[1].set_ylabel("Contact AUPRC")
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=30)
        axis.grid(axis="y", alpha=0.25)
    manifest_path = root / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        statuses = {row["data_status"] for row in manifest.get("episodes", [])}
        if statuses != {"measured"}:
            fig.suptitle(
                "SYNTHETIC PIPELINE CHECK — NOT PAPER EVIDENCE",
                color="#A61B1B",
                fontsize=10,
            )
    fig.tight_layout()
    fig.savefig(root / "figures" / "benchmark_summary.pdf", bbox_inches="tight")
    fig.savefig(
        root / "figures" / "benchmark_summary.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)
    with (root / "tables" / "benchmark_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "sensor_tier", "position_rmse_mm", "contact_auprc"])
        for key, p, c in zip(sorted(groups), pose, contact):
            writer.writerow([*key, p, c])
    latex_rows = [
        "\\begin{tabular}{llrr}",
        "Model & Tier & Position RMSE (mm) & Contact AUPRC \\\\",
        "\\hline",
    ]
    for key, p, c in zip(sorted(groups), pose, contact):
        latex_rows.append(f"{key[0]} & {key[1]} & {p:.3f} & {c:.3f} \\\\")
    latex_rows.append("\\end{tabular}")
    (root / "tables" / "benchmark_summary.tex").write_text(
        "\n".join(latex_rows) + "\n", encoding="utf-8"
    )


def initialize_run(
    config: dict[str, Any],
    output_root: str | Path,
    *,
    resume: bool,
    repo: str | Path = ".",
) -> Path:
    run_dir = create_run_directory(
        config, output_root, resume=resume, run_id=config.get("run_id")
    )
    write_provenance(run_dir, config=config, repo=repo)
    return run_dir
