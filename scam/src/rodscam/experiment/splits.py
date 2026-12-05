"""Immutable, episode-grouped dataset splits."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import EpisodeData


@dataclass(frozen=True)
class SplitManifest:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    grouping: str
    seed: int
    pilot_only: bool

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "SplitManifest":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("train", "validation", "test"):
            raw[key] = tuple(raw[key])
        return cls(**raw)

    def assert_disjoint(self) -> None:
        sets = [set(self.train), set(self.validation), set(self.test)]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("split manifest contains episode leakage")


def _partition(
    items: list[str], rng: np.random.Generator
) -> tuple[list[str], list[str], list[str]]:
    shuffled = list(items)
    rng.shuffle(shuffled)
    if len(shuffled) < 3:
        raise ValueError("at least three groups are required for train/validation/test")
    n_train = max(1, int(np.floor(0.6 * len(shuffled))))
    n_val = max(1, int(np.floor(0.2 * len(shuffled))))
    if n_train + n_val >= len(shuffled):
        n_train = len(shuffled) - 2
        n_val = 1
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_val],
        shuffled[n_train + n_val :],
    )


def make_grouped_split(episodes: Iterable[EpisodeData], seed: int = 0) -> SplitManifest:
    """Split by recording day when possible, otherwise by whole episode."""

    episode_list = list(episodes)
    ids = [episode.episode_id for episode in episode_list]
    if len(ids) != len(set(ids)):
        raise ValueError("episode_id values must be unique")
    days = sorted({str(e.metadata["recording_day"]) for e in episode_list})
    rng = np.random.default_rng(seed)
    if len(days) >= 3:
        train_days, val_days, test_days = _partition(days, rng)
        lookup = {e.episode_id: str(e.metadata["recording_day"]) for e in episode_list}

        def select(chosen: list[str]) -> tuple[str, ...]:
            return tuple(sorted(k for k, day in lookup.items() if day in chosen))

        manifest = SplitManifest(
            select(train_days),
            select(val_days),
            select(test_days),
            "recording_day",
            seed,
            False,
        )
    else:
        train, validation, test = _partition(ids, rng)
        manifest = SplitManifest(
            tuple(sorted(train)),
            tuple(sorted(validation)),
            tuple(sorted(test)),
            "episode",
            seed,
            True,
        )
    manifest.assert_disjoint()
    return manifest
