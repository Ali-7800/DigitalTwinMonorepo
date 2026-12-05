"""Oscillator-based contact detector module."""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from ..detector_protocol import BaseContactDetector
from ..oscillator_filter import (
    OscillatorFilter,
    OscillatorParticleFilterObservationModel,
)


class OscillatorContactDetector(BaseContactDetector):
    """
    Contact detector using oscillator filter.

    Uses an oscillator particle filter to track oscillatory signals and detect
    contact based on changes in the signal characteristics.
    """

    def __init__(
        self,
        *,
        n_features: int,
        n_elements: int,
        n_particle: int = 100,
        omega_0: float = 1.0,
        sigma_W: float = 0.1,
        delta: float = 0.05,
        learning: bool = False,
        learning_rate: float = 0.15,
    ) -> None:
        """
        Initialize the oscillator contact detector.

        Parameters:
        -----------
        n_features : int
            Number of input features (sensors)
        n_elements : int
            Number of elements in the rod
        n_particle : int, optional
            Number of particles in the filter ensemble. Defaults to 100.
        omega_0 : float, optional
            Nominal angular frequency. Defaults to 1.0.
        sigma_W : float, optional
            Process noise standard deviation. Defaults to 0.1.
        delta : float, optional
            Frequency spread parameter. Defaults to 0.05.
        learning : bool, optional
            Whether to enable online learning. Defaults to False.
        learning_rate : float, optional
            Learning rate for gradient descent. Defaults to 0.15.
        """
        super().__init__(detector_type="Filter")
        self.n_features = n_features
        self.n_elements = n_elements

        # Create one filter per element
        self.filters = []
        for _ in range(n_elements):
            # Create observation model with default coefficients
            # For each sensor, use 2 harmonics (sin and cos terms)
            # Initialize with zeros (will be learned or set during fitting)
            c = np.zeros((n_features, 2), dtype=np.float64)  # (M, m_c)
            s = np.zeros((n_features, 2), dtype=np.float64)  # (M, m_s)
            h_fun = OscillatorParticleFilterObservationModel(c, s)

            # Initialize the oscillator filter
            filter_instance = OscillatorFilter(
                n_particle=n_particle,
                omega_0=omega_0,
                sigma_W=sigma_W,
                delta=delta,
                h_fun=h_fun,
                learning=learning,
                learning_rate=learning_rate,
                recorder=None,
            )
            self.filters.append(filter_instance)

        # Initialize thresholds (will be optimized during fit) - one per element
        self.thresholds = np.full(n_elements, 0.1, dtype=np.float64)
        
        # Keep backward compatibility: self.filter points to first filter
        self.filter = self.filters[0] if self.filters else None

    def fit(self, X: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        """
        Fit the oscillator contact detector.

        Runs the filter on the training data to learn the observation model
        coefficients. With learning enabled, the filter adapts to the training data.
        Optimizes the threshold for contact detection.

        Parameters:
        -----------
        X : NDArray[np.float64]
            Training data of shape (n_samples, n_features)
        y : NDArray[np.bool_]
            Training labels of shape (n_samples, n_elements)
        """
        n_samples = X.shape[0]
        dt = 0.1  # Time step for filter updates

        # Handle both old format (n_samples,) and new format (n_samples, n_elements)
        if len(y.shape) == 1:
            # Old format: convert to (n_samples, n_elements) by broadcasting
            y = np.broadcast_to(y[:, np.newaxis], (n_samples, self.n_elements))
        
        # Process each training sample sequentially for all filters
        for i in range(n_samples):
            for filter_instance in self.filters:
                # Time update (advance phases)
                filter_instance.time_update(dt)
                # Info update (incorporate observation and update coefficients if learning)
                filter_instance.info_update(X[i], dt)

        # Optimize threshold for each element
        for element_idx, filter_instance in enumerate(self.filters):
            # Save current filter state (after fit)
            saved_filter_state = {
                "theta": filter_instance.theta.copy(),
                "omega": filter_instance.omega.copy(),
                "h_bar_integral": filter_instance.h_bar_integral.copy(),
            }

            # Reset only h_bar_integral to compute integral differences (matching predict behavior)
            # Keep theta and omega as they are (from after fit)
            baseline_integral = filter_instance.h_bar_integral.copy()
            filter_instance.h_bar_integral = np.zeros(self.n_features, dtype=np.float64)

            # Collect integral differences for each sample (same logic as predict)
            integral_differences = []

            for i in range(n_samples):
                # Time update (advance phases)
                filter_instance.time_update(dt)
                # Info update (incorporate observation)
                filter_instance.info_update(X[i], dt)
                # Compute integral difference (same as in predict)
                current_integral = filter_instance.h_bar_integral
                integral_sum = np.sum(current_integral)
                baseline_sum = np.sum(baseline_integral)
                integral_differences.append(integral_sum - baseline_sum)

            integral_differences = np.array(integral_differences)

            # Restore filter state to saved state (after fit)
            filter_instance.theta = saved_filter_state["theta"]
            filter_instance.omega = saved_filter_state["omega"]
            filter_instance.h_bar_integral = saved_filter_state["h_bar_integral"]

            # Optimize threshold to maximize accuracy for this element
            def objective(threshold_array: NDArray[np.float64]) -> float:
                """Objective function: negative accuracy."""
                threshold = float(threshold_array[0])
                predictions = integral_differences > threshold
                accuracy = np.mean(predictions == y[:, element_idx])
                return 1.0 - accuracy  # Minimize (1 - accuracy) = maximize accuracy

            # Find optimal threshold
            # Use bounds that cover a reasonable range
            bounds = (integral_differences.min() - 1.0, integral_differences.max() + 1.0)
            result = minimize(
                objective,
                x0=np.array([self.thresholds[element_idx]]),
                method="L-BFGS-B",
                bounds=[bounds],
            )

            # Update threshold for this element
            self.thresholds[element_idx] = float(result.x[0])

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.bool_]:
        """
        Predict contact for input features.

        Uses h_bar_integral to detect contact. When contact occurs, signal
        characteristics change, which affects the integral accumulation.

        Parameters:
        -----------
        X : NDArray[np.float64]
            Input features of shape (batch_size, n_features)

        Returns:
        --------
        NDArray[np.bool_]
            Contact predictions of shape (batch_size, n_elements)
        """
        n_samples = X.shape[0]
        dt = 0.1  # Time step for filter updates
        predictions = np.zeros((n_samples, self.n_elements), dtype=np.bool_)

        # Predict for each element using its corresponding filter
        for element_idx, filter_instance in enumerate(self.filters):
            # Store initial h_bar_integral as baseline
            baseline_integral = filter_instance.h_bar_integral.copy()

            # Process each sample
            for i in range(n_samples):
                # Time update (advance phases)
                filter_instance.time_update(dt)
                # Info update (incorporate observation)
                filter_instance.info_update(X[i], dt)
                # Detect contact based on h_bar_integral change
                # Contact is detected when the integral increases significantly
                # Use a threshold on the total integral value
                current_integral = filter_instance.h_bar_integral
                integral_sum = np.sum(current_integral)
                baseline_sum = np.sum(baseline_integral)
                # Use optimized threshold for contact detection for this element
                predictions[i, element_idx] = (integral_sum - baseline_sum) > self.thresholds[element_idx]

        return predictions
