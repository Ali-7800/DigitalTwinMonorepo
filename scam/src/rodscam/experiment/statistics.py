"""Predeclared paired comparisons with Holm family-wise correction."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.stats import wilcoxon

from .metrics import EvaluationRecord


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = np.asarray(list(p_values), dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def paired_sensor_comparisons(
    records: Iterable[EvaluationRecord],
    *,
    metric: str,
    pairs: Iterable[tuple[str, str]],
) -> list[dict[str, float | str | int]]:
    records = list(records)
    output = []
    raw_p = []
    for left, right in pairs:
        left_values = {
            (r.episode_id, r.model, r.seed): float(getattr(r, metric))
            for r in records
            if r.sensor_tier == left
        }
        right_values = {
            (r.episode_id, r.model, r.seed): float(getattr(r, metric))
            for r in records
            if r.sensor_tier == right
        }
        keys = sorted(set(left_values) & set(right_values))
        differences = np.asarray(
            [left_values[key] - right_values[key] for key in keys], dtype=float
        )
        differences = differences[np.isfinite(differences)]
        if len(differences) and np.any(differences != 0):
            p_value = float(wilcoxon(differences).pvalue)
        else:
            p_value = 1.0
        raw_p.append(p_value)
        output.append(
            {
                "metric": metric,
                "left": left,
                "right": right,
                "n_pairs": len(differences),
                "mean_difference": float(np.mean(differences))
                if len(differences)
                else float("nan"),
                "p_value": p_value,
            }
        )
    for row, adjusted in zip(output, holm_adjust(raw_p)):
        row["p_value_holm"] = adjusted
    return output
