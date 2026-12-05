"""Demo script for OscillatorFilter.

This script generates synthetic oscillatory data and uses OscillatorFilter
to track the signal. Results are plotted and saved to a file.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add the src directory to the path so we can import rodscam
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rodscam.oscillator_filter import (
    OscillatorFilter,
    OscillatorParticleFilterObservationModel,
)


def generate_synthetic_signal(omega, amplitude, phase, time_points, noise_level=0.0):
    """Generate synthetic oscillatory signal with optional noise.

    Args:
        omega: Angular frequency (rad/s)
        amplitude: Signal amplitude
        phase: Initial phase (rad)
        time_points: Array of time points
        noise_level: Standard deviation of Gaussian noise (default: 0.0)

    Returns:
        Array of signal values
    """
    signal = amplitude * np.sin(omega * time_points + phase)
    if noise_level > 0:
        noise = np.random.normal(0, noise_level, len(time_points))
        signal = signal + noise
    return signal


def main():
    """Main demo function."""
    # Parameters
    omega_true = 1.0  # True angular frequency (rad/s)
    amplitude = 1.0  # Signal amplitude
    phase_initial = 0.0  # Initial phase
    dt = 0.1  # Time step
    num_steps = 200  # Number of time steps
    noise_level = 0.1  # Observation noise level

    # Generate time points
    time_points = np.arange(num_steps) * dt

    # Generate synthetic observations
    observations = generate_synthetic_signal(
        omega_true, amplitude, phase_initial, time_points, noise_level
    )

    # Create observation model
    # Using Fourier basis: h(θ) = s[0]*sin(θ) + c[0]*cos(θ) + ...
    # For sin(omega*t), we use s[0] = 1.0
    c = np.array([[0.0, 0.0]])  # 1 sensor, 2 harmonics (cos terms)
    s = np.array([[1.0, 0.0]])  # 1 sensor, 2 harmonics (sin terms)
    h_fun = OscillatorParticleFilterObservationModel(c, s)

    # Initialize filter
    filter_instance = OscillatorFilter(
        n_particle=100,
        omega_0=omega_true,
        sigma_W=0.1,
        delta=0.05,
        h_fun=h_fun,
        learning=False,
        learning_rate=0.15,
        recorder=None,
    )

    # Track results
    predictions = []
    phase_estimates = []
    h_bar_integral_values = []

    # Run the filter
    for i, y_obs in enumerate(observations):
        # Time update
        filter_instance.time_update(dt)

        # Info update
        filter_instance.info_update(np.array([y_obs]), dt)

        # Store results
        predictions.append(filter_instance.h_bar[0])
        phase_estimates.append(filter_instance.theta[0].mean())
        h_bar_integral_values.append(filter_instance.h_bar_integral[0])

    # Convert to numpy arrays
    predictions = np.array(predictions)
    phase_estimates = np.array(phase_estimates)
    h_bar_integral_values = np.array(h_bar_integral_values)

    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    # Plot 1: Observations vs Predictions
    axes[0].plot(
        time_points, observations, "b-", label="Observations", alpha=0.7, linewidth=1.5
    )
    axes[0].plot(
        time_points, predictions, "r--", label="Filter Predictions", linewidth=2
    )
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Signal Value")
    axes[0].set_title("Oscillator Filter: Observations vs Predictions")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Phase Estimates
    expected_phases = (omega_true * time_points + phase_initial) % (2.0 * np.pi)
    axes[1].plot(
        time_points, phase_estimates, "g-", label="Estimated Phase", linewidth=2
    )
    axes[1].plot(
        time_points,
        expected_phases,
        "k--",
        label="Expected Phase",
        alpha=0.7,
        linewidth=1.5,
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Phase (rad)")
    axes[1].set_title("Phase Tracking")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 2 * np.pi])

    # Plot 3: h_bar_integral (for force sensing)
    axes[2].plot(time_points, h_bar_integral_values, "m-", linewidth=2)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("h_bar_integral")
    axes[2].set_title("Force Sensing: h_bar_integral Accumulation")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_file = os.path.join(os.path.dirname(__file__), "demo_oscillator_filter.png")
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"Demo completed successfully! Plot saved to: {output_file}")

    # Print some statistics
    prediction_errors = np.abs(observations - predictions)
    print("\nStatistics:")
    print(f"  Mean prediction error: {np.mean(prediction_errors):.4f}")
    print(f"  Max prediction error: {np.max(prediction_errors):.4f}")
    print(f"  Final phase estimate: {phase_estimates[-1]:.4f} rad")
    print(f"  Expected final phase: {expected_phases[-1]:.4f} rad")
    print(f"  Final h_bar_integral: {h_bar_integral_values[-1]:.4f}")


if __name__ == "__main__":
    main()
