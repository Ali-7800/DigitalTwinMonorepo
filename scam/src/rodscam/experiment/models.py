"""Small, auditable baselines for the hardware identifiability gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .schema import EpisodeData, JointPrediction


class _StableRidge:
    """Closed-form ridge regression with explicit centering and scaling."""

    def __init__(self, alpha: float):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_StableRidge":
        self.x_mean_ = np.mean(X, axis=0)
        self.x_scale_ = np.std(X, axis=0)
        self.x_scale_[self.x_scale_ < 1e-12] = 1.0
        self.y_mean_ = np.mean(y, axis=0)
        standardized = (X - self.x_mean_) / self.x_scale_
        centered_y = y - self.y_mean_
        # Some macOS BLAS builds emit spurious floating-point warnings for
        # finite matrix products. Validate results explicitly instead.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            gram = standardized.T @ standardized
            gram.flat[:: len(gram) + 1] += self.alpha
            self.coef_ = np.linalg.solve(gram, standardized.T @ centered_y)
        if not np.all(np.isfinite(self.coef_)):
            raise FloatingPointError("ridge fit produced non-finite coefficients")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            result = (X - self.x_mean_) / self.x_scale_ @ self.coef_ + self.y_mean_
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("ridge prediction produced non-finite values")
        return result


def quaternions_to_rotvec(quaternions: np.ndarray) -> np.ndarray:
    shape = quaternions.shape[:-1]
    return (
        Rotation.from_quat(quaternions.reshape(-1, 4)).as_rotvec().reshape(shape + (3,))
    )


def rotvec_to_quaternions(rotvec: np.ndarray) -> np.ndarray:
    shape = rotvec.shape[:-1]
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_quat().reshape(shape + (4,))


def targets(episodes: list[EpisodeData]) -> dict[str, np.ndarray]:
    return {
        "position": np.concatenate(
            [e.position_world_m.reshape(e.n_frames, -1) for e in episodes]
        ),
        "orientation": np.concatenate(
            [
                quaternions_to_rotvec(e.orientation_world_quat_xyzw).reshape(
                    e.n_frames, -1
                )
                for e in episodes
            ]
        ),
        "contact_mask": np.concatenate([e.contact_mask.astype(int) for e in episodes]),
        "contact_s": np.concatenate(
            [
                np.nan_to_num(e.primary_contact_s, nan=float(np.mean(e.station_s)))
                for e in episodes
            ]
        ),
    }


@dataclass
class JointBaseline:
    kind: str = "ridge"
    seed: int = 0
    alpha: float = 1.0

    def fit(self, X: np.ndarray, episodes: list[EpisodeData]) -> "JointBaseline":
        y = targets(episodes)
        self.n_stations_ = episodes[0].n_stations
        if self.kind == "mean":
            self.mean_position_ = np.mean(y["position"], axis=0)
            self.mean_orientation_ = np.mean(y["orientation"], axis=0)
            return self
        if self.kind == "mlp":

            def regression():
                return MLPRegressor(
                    hidden_layer_sizes=(64, 64),
                    max_iter=300,
                    random_state=self.seed,
                    early_stopping=True,
                )

            def classifier():
                return MLPClassifier(
                    hidden_layer_sizes=(64,),
                    max_iter=300,
                    random_state=self.seed,
                    early_stopping=True,
                )
        elif self.kind == "ridge":

            def regression():
                return _StableRidge(alpha=self.alpha)

            def classifier():
                return LogisticRegression(
                    C=1 / self.alpha,
                    max_iter=500,
                    random_state=self.seed,
                    solver="liblinear",
                )
        else:
            raise ValueError(f"unknown baseline kind: {self.kind}")
        if self.kind == "ridge":
            self.position_model_ = regression().fit(X, y["position"])
            self.orientation_model_ = regression().fit(X, y["orientation"])
            self.location_model_ = regression().fit(X, y["contact_s"])
        else:
            self.position_model_ = make_pipeline(StandardScaler(), regression()).fit(
                X, y["position"]
            )
            self.orientation_model_ = make_pipeline(StandardScaler(), regression()).fit(
                X, y["orientation"]
            )
            self.location_model_ = make_pipeline(StandardScaler(), regression()).fit(
                X, y["contact_s"]
            )
        self.contact_models_ = []
        for column in y["contact_mask"].T:
            if len(np.unique(column)) == 1:
                self.contact_models_.append(float(column[0]))
            else:
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    fitted = make_pipeline(StandardScaler(), classifier()).fit(
                        X, column
                    )
                self.contact_models_.append(fitted)
        return self

    def predict(self, X: np.ndarray) -> JointPrediction:
        if self.kind == "mean":
            position = np.tile(self.mean_position_, (len(X), 1))
            orientation = np.tile(self.mean_orientation_, (len(X), 1))
            probability = np.zeros((len(X), self.n_stations_))
            contact_s = np.zeros(len(X))
        else:
            position = self.position_model_.predict(X)
            orientation = self.orientation_model_.predict(X)
            contact_s = self.location_model_.predict(X)
            columns = []
            for contact_model in self.contact_models_:
                if isinstance(contact_model, float):
                    columns.append(np.full(len(X), contact_model))
                else:
                    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                        columns.append(contact_model.predict_proba(X)[:, 1])
            probability = np.stack(columns, axis=1)
        return JointPrediction(
            position_world_m=position.reshape(len(X), self.n_stations_, 3),
            orientation_world_quat_xyzw=rotvec_to_quaternions(
                orientation.reshape(len(X), self.n_stations_, 3)
            ),
            contact_probability=probability,
            primary_contact_s=np.asarray(contact_s),
        )
