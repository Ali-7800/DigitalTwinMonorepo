__doc__ = """Simple threshold-based contact detector module."""

import logging
import numpy as np
from numpy.typing import NDArray
import sklearn.preprocessing as sklearn_preprocessing
from scipy.optimize import minimize

from ..detector_protocol import BaseContactDetector

logger = logging.getLogger(__name__)


class Threshold(BaseContactDetector):
    """
    Global threshold-based contact detector.

    Detects contact for all elements of the rod simultaneously.
    """

    def __init__(
        self,
        *,
        n_features: int,
        n_elements: int,
        feature_weights: NDArray[np.float64] | None = None,
        thresholds: NDArray[np.float64] | None = None,
    ) -> None:
        """
        Initialize the global threshold detector.

        Parameters:
        -----------
        n_features : int
            Number of input features
        n_elements : int
            Number of elements in the rod
        feature_weights : NDArray[np.float64] | None, optional
            Initial feature weights. If None, uses ones.
            Defaults to None.
        thresholds : NDArray[np.float64] | None, optional
            Initial thresholds. If None, uses ones.
            Defaults to None.
        """
        super().__init__(detector_type="threshold")
        self.n_features = n_features
        self.n_elements = n_elements
        if feature_weights is None:
            feature_weights = np.ones((n_features, n_elements), dtype=np.float64)
        self.feature_weights = feature_weights
        if thresholds is None:
            thresholds = np.ones(n_elements, dtype=np.float64)
        self.thresholds = thresholds

    def fit(self, X: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        """
        Fit the global threshold detector by optimizing feature_weights and thresholds.

        Parameters:
        -----------
        X : NDArray[np.float64]
            Training data of shape (n_samples, n_features)
        y : NDArray[np.bool_]
            Training labels of shape (n_samples, n_elements)
        """

        def objective(params: NDArray[np.float64]) -> float:
            """Objective function: negative balanced accuracy with regularization."""
            # Reshape parameters to feature_weights
            feature_weights = params.reshape(self.n_features, self.n_elements)
            weighted_sums = X @ feature_weights
            thresholds = np.mean(weighted_sums - y.astype(np.float64), axis=0)
            predictions = weighted_sums > thresholds
            # Balanced accuracy = (sensitivity + specificity) / 2
            tp = np.sum((predictions == True) & (y == True))
            tn = np.sum((predictions == False) & (y == False))
            fp = np.sum((predictions == True) & (y == False))
            fn = np.sum((predictions == False) & (y == True))
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            accuracy = (sensitivity + specificity) / 2.0
            regularization = np.sum(np.abs(feature_weights)) * 0.01

            logger.info(
                f"Balanced Accuracy: {accuracy}, Sensitivity: {sensitivity}, Specificity: {specificity}, Regularization: {regularization}"
            )
            return 1 - accuracy + regularization

        # Initial guess: flatten current feature_weights
        initial_params = self.feature_weights.flatten()

        # Bounds: feature_weights must be positive
        bounds = [(1e-6, 1e3)] * (self.n_features * self.n_elements)

        # Optimize
        result = minimize(
            objective,
            initial_params,
            method="SLSQP",
            bounds=bounds,
        )

        # Update feature_weights
        self.feature_weights = result.x.reshape(self.n_features, self.n_elements)

        # Update thresholds: compute from optimized feature_weights
        weighted_sums = X @ self.feature_weights
        self.thresholds = np.mean(weighted_sums - y.astype(np.float64), axis=0)

        # If minimize fails, print warning
        if not bool(result.success):
            logger.warning("Optimization failed to converge.")

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.bool_]:
        """
        Predict contact for all elements of the rod.

        Parameters:
        -----------
        X : NDArray[np.float64]
            Input features of shape (batch_size, n_features)

        Returns:
        --------
        NDArray[np.bool_]
            Contact predictions of shape (batch_size, n_elements)
        """
        return (X @ self.feature_weights) > self.thresholds
