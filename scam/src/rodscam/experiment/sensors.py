"""Sensor-budget views with fixed targets and causal temporal windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import EpisodeData


def causal_window(features: np.ndarray, frames: int) -> np.ndarray:
    if frames <= 1:
        return np.asarray(features, dtype=float)
    padded = np.pad(features, ((frames - 1, 0), (0, 0)), mode="edge")
    return np.stack(
        [padded[i : i + len(features)] for i in range(frames)], axis=1
    ).reshape(len(features), -1)


@dataclass(frozen=True)
class SensorView:
    tier: str
    window_s: float = 0.0
    noise_std: float = 0.01
    sparse_stride: int = 2

    def transform(self, episode: EpisodeData, *, seed: int = 0) -> np.ndarray:
        tier = self.tier.upper()
        if tier == "S0":
            self._require_strain(episode)
            value = np.concatenate(
                [
                    episode.kappa.reshape(episode.n_frames, -1),
                    episode.sigma.reshape(episode.n_frames, -1),
                ],
                axis=1,
            )
        elif tier == "S1":
            self._require_strain(episode)
            raw = np.concatenate(
                [
                    episode.kappa[:, :: self.sparse_stride].reshape(
                        episode.n_frames, -1
                    ),
                    episode.sigma[:, :: self.sparse_stride].reshape(
                        episode.n_frames, -1
                    ),
                ],
                axis=1,
            )
            scale = np.std(raw, axis=0, keepdims=True) + 1e-12
            value = (
                raw
                + np.random.default_rng(seed).normal(size=raw.shape)
                * scale
                * self.noise_std
            )
        elif tier == "S2":
            self._require_strain(episode)
            value = episode.kappa.reshape(episode.n_frames, -1)
        elif tier == "S3":
            self._require_strain(episode)
            value = episode.sigma.reshape(episode.n_frames, -1)
        elif tier == "S4":
            value = np.concatenate(
                [
                    episode.tendon_command,
                    episode.tendon_displacement_m,
                    episode.tendon_load_n,
                ],
                axis=1,
            )
        elif tier == "S5":
            value = np.concatenate(
                [episode.tendon_command, episode.tendon_displacement_m], axis=1
            )
        elif tier == "H1":
            sparse_position = episode.position_world_m[
                :, :: self.sparse_stride
            ].reshape(episode.n_frames, -1)
            value = np.concatenate(
                [
                    episode.tendon_command,
                    episode.tendon_displacement_m,
                    episode.tendon_load_n,
                    sparse_position,
                ],
                axis=1,
            )
        else:
            raise ValueError(f"unknown sensor tier: {self.tier!r}")
        dt = float(np.median(np.diff(episode.time_s)))
        frames = max(1, int(round(self.window_s / dt)) + 1)
        return causal_window(value, frames)

    @staticmethod
    def _require_strain(episode: EpisodeData) -> None:
        if episode.kappa is None or episode.sigma is None:
            raise ValueError("sensor tier requires simulation strain fields")
