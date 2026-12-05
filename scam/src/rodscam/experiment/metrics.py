"""Per-episode metrics and episode-clustered uncertainty summaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .schema import EpisodeData, JointPrediction


@dataclass(frozen=True)
class EvaluationRecord:
    episode_id: str
    model: str
    sensor_tier: str
    seed: int
    position_rmse_mm: float
    position_mae_mm: float
    tip_error_mm: float
    orientation_error_deg: float
    contact_auroc: float
    contact_auprc: float
    contact_f1: float
    contact_precision: float
    contact_recall: float
    contact_brier: float
    contact_ece: float
    contact_mask_f1: float
    contact_mask_iou: float
    contact_location_mae_mm: float
    contact_location_mae_normalized: float

    def as_dict(self) -> dict[str, str | float | int]:
        return asdict(self)


def quaternion_geodesic_deg(expected: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    expected = np.asarray(expected, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    expected = expected / np.linalg.norm(expected, axis=-1, keepdims=True)
    predicted = predicted / np.linalg.norm(predicted, axis=-1, keepdims=True)
    dot = np.abs(np.sum(expected * predicted, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0.0, 1.0)))


def expected_calibration_error(
    y_true: np.ndarray, probability: np.ndarray, bins: int = 10
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    result = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (probability >= low) & (
            probability < high if high < 1 else probability <= high
        )
        if np.any(selected):
            result += (
                np.sum(selected)
                / total
                * abs(np.mean(y_true[selected]) - np.mean(probability[selected]))
            )
    return float(result)


def _safe_rank_metric(function, target: np.ndarray, probability: np.ndarray) -> float:
    return (
        float(function(target, probability))
        if len(np.unique(target)) > 1
        else float("nan")
    )


def evaluate_prediction(
    episode: EpisodeData,
    prediction: JointPrediction,
    *,
    model: str,
    sensor_tier: str,
    seed: int,
) -> EvaluationRecord:
    position_error = np.linalg.norm(
        prediction.position_world_m - episode.position_world_m, axis=-1
    )
    orientation = quaternion_geodesic_deg(
        episode.orientation_world_quat_xyzw, prediction.orientation_world_quat_xyzw
    )
    probability_mask = np.clip(np.asarray(prediction.contact_probability), 0, 1)
    frame_probability = np.max(probability_mask, axis=1)
    target = episode.contact_present.astype(int)
    binary = frame_probability >= 0.5
    predicted_mask = probability_mask >= 0.5
    true_flat = episode.contact_mask.reshape(-1)
    pred_flat = predicted_mask.reshape(-1)
    intersection = np.sum(true_flat & pred_flat)
    union = np.sum(true_flat | pred_flat)
    mask_f1 = (
        1.0
        if not np.any(true_flat) and not np.any(pred_flat)
        else float(f1_score(true_flat, pred_flat, zero_division=0))
    )
    valid_location = episode.contact_present & ~episode.multiple_contact
    location_error = np.abs(
        prediction.primary_contact_s[valid_location]
        - episode.primary_contact_s[valid_location]
    )
    station_extent = float(episode.station_s[-1] - episode.station_s[0])
    normalized = (
        location_error / station_extent
        if station_extent > 0
        else np.full_like(location_error, np.nan)
    )
    return EvaluationRecord(
        episode_id=episode.episode_id,
        model=model,
        sensor_tier=sensor_tier,
        seed=seed,
        position_rmse_mm=float(np.sqrt(np.mean(position_error**2)) * 1e3),
        position_mae_mm=float(np.mean(position_error) * 1e3),
        tip_error_mm=float(np.mean(position_error[:, -1]) * 1e3),
        orientation_error_deg=float(np.mean(orientation)),
        contact_auroc=_safe_rank_metric(roc_auc_score, target, frame_probability),
        contact_auprc=_safe_rank_metric(
            average_precision_score, target, frame_probability
        ),
        contact_f1=float(f1_score(target, binary, zero_division=0)),
        contact_precision=float(precision_score(target, binary, zero_division=0)),
        contact_recall=float(recall_score(target, binary, zero_division=0)),
        contact_brier=float(brier_score_loss(target, frame_probability)),
        contact_ece=expected_calibration_error(target, frame_probability),
        contact_mask_f1=mask_f1,
        contact_mask_iou=float(intersection / union) if union else 1.0,
        contact_location_mae_mm=float(np.mean(location_error) * 1e3)
        if len(location_error)
        else float("nan"),
        contact_location_mae_normalized=float(np.mean(normalized))
        if len(normalized)
        else float("nan"),
    )


def cluster_bootstrap(
    records: Iterable[EvaluationRecord],
    metric: str,
    *,
    iterations: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    values = np.array(
        [float(getattr(record, metric)) for record in records], dtype=float
    )
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = np.mean(
        rng.choice(values, size=(iterations, len(values)), replace=True), axis=1
    )
    return {
        "mean": float(np.mean(values)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }
