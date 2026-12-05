"""Demo script for OscillatorContactDetector.

This script demonstrates how to use the OscillatorContactDetector for contact
detection on simulation data. It loads data from files, trains the detector,
and visualizes the results.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from typing import Optional, List
from numpy.typing import NDArray

# Add the src directory to the path so we can import rodscam
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rodscam.io.dataset import Dataset
from rodscam.model.oscillator import OscillatorContactDetector
from rodscam.data_structure import SimulationData
from rodscam.utility.calculus import discrete_derivative


def feature_extractor(
    data: SimulationData, rod_range: Optional[List[int]] = None
) -> NDArray[np.float64]:
    """
    Feature extractor that extracts kappa features for oscillator-based detection.

    This extracts features similar to benchmark_local.py but focuses on
    oscillatory patterns in the curvature data.
    """
    kappa = data.kappa
    T, _, n_voronoi = kappa.shape
    elem_kappa = np.zeros((T, 3, n_voronoi + 1))
    elem_kappa[:, :, :-1] += 0.5 * kappa
    elem_kappa[:, :, 1:] += 0.5 * kappa
    if rod_range is not None:
        start, end = rod_range[0], rod_range[1]
        elem_kappa = elem_kappa[:, :, start:end]
    T, _, n_elements = elem_kappa.shape
    kappa_features = elem_kappa.transpose(0, 2, 1).reshape(T * n_elements, 3)
    hess_kappa_features = discrete_derivative(elem_kappa, order=2, axis=-1)
    hess_kappa_features = hess_kappa_features.transpose(0, 2, 1).reshape(
        T * n_elements, 3
    )
    sigma_features = data.sigma.transpose(0, 2, 1).reshape(T * n_elements, 3)
    hess_sigma_features = discrete_derivative(data.sigma, order=2, axis=-1)
    hess_sigma_features = hess_sigma_features.transpose(0, 2, 1).reshape(
        T * n_elements, 3
    )
    features = np.concatenate(
        [
            kappa_features,
            hess_kappa_features,
            sigma_features,
            hess_sigma_features,
        ],
        axis=1,
    )

    return features


def compute_metrics(y_pred: NDArray[np.bool_], y_true: NDArray[np.bool_]) -> dict:
    """Compute performance metrics for predictions."""
    true_positives = np.sum(y_pred & y_true)
    false_positives = np.sum(y_pred & ~y_true)
    false_negatives = np.sum(~y_pred & y_true)
    true_negatives = np.sum(~y_pred & ~y_true)

    accuracy = np.mean(y_pred == y_true)
    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0.0
    )
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
    }


def main():
    """Main demo function."""
    import click

    @click.command()
    @click.argument("data_paths", nargs=-1, required=True, type=click.Path(exists=True))
    def run_demo(data_paths):
        """Run the OscillatorContactDetector demo.

        DATA_PATHS: One or more paths to data files (can be specified multiple times).
        """
        print("=" * 80)
        print("OscillatorContactDetector Demo")
        print("=" * 80)

        # Load dataset
        file_paths = list(data_paths)
        dataset = Dataset(file_paths)

        print(f"\nLoaded {len(file_paths)} dataset file(s)")
        total_samples = dataset.count_data()
        print(f"Total samples: {total_samples}")

        # Prepare training and validation split
        # Use a reasonable subset for demo purposes
        max_samples = min(total_samples, 1000)  # Limit to 1000 samples for demo
        n_train = int(0.8 * max_samples)
        n_val = max_samples - n_train

        print(
            f"\nUsing {max_samples} samples: {n_train} for training, {n_val} for validation"
        )

        # Draw samples
        X_all, y_all = dataset.draw(max_samples, feature_extractor=feature_extractor)

        # Split into training and validation
        X_train = X_all[:n_train]
        y_train = y_all[:n_train]
        X_val = X_all[n_train:]
        y_val = y_all[n_train:]

        print(f"Training data: X shape {X_train.shape}, y shape {y_train.shape}")
        print(f"Validation data: X shape {X_val.shape}, y shape {y_val.shape}")
        print(f"Training y statistics: {y_train.mean():.4f} true rate")

        # Create detector
        n_features = X_train.shape[1]
        print(f"\nCreating OscillatorContactDetector with {n_features} features...")

        detector = OscillatorContactDetector(
            n_features=n_features,
            n_particle=100,
            omega_0=1.0,
            sigma_W=0.1,
            delta=0.05,
            learning=True,
            learning_rate=0.15,
        )

        # Train detector
        print("Training detector...")
        detector.fit(X_train, y_train)
        print("Training complete.")

        # Make predictions
        print("Making predictions on validation set...")
        y_pred = detector.predict(X_val)
        print("Prediction complete.")

        # Compute metrics
        metrics = compute_metrics(y_pred, y_val)

        print("\n" + "=" * 80)
        print("PERFORMANCE METRICS")
        print("=" * 80)
        print(
            f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)"
        )
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        print("\nConfusion Matrix:")
        print(f"  True Positives:  {metrics['true_positives']}")
        print(f"  False Positives: {metrics['false_positives']}")
        print(f"  False Negatives: {metrics['false_negatives']}")
        print(f"  True Negatives:  {metrics['true_negatives']}")

        # Create visualizations
        print("\nCreating visualizations...")

        # Figure 1: Predictions vs True Labels over time
        fig1, axes1 = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        # Plot 1: Predictions and true labels
        time_points = np.arange(len(y_val))
        axes1[0].plot(
            time_points,
            y_val.astype(float),
            "b-",
            label="True Labels",
            alpha=0.7,
            linewidth=2,
        )
        axes1[0].plot(
            time_points,
            y_pred.astype(float),
            "r--",
            label="Predictions",
            alpha=0.7,
            linewidth=2,
        )
        axes1[0].set_ylabel("Contact (1=Yes, 0=No)")
        axes1[0].set_title("OscillatorContactDetector: Predictions vs True Labels")
        axes1[0].legend()
        axes1[0].grid(True, alpha=0.3)
        axes1[0].set_ylim([-0.1, 1.1])

        # Plot 2: Prediction errors
        errors = (y_pred != y_val).astype(float)
        axes1[1].plot(time_points, errors, "g-", alpha=0.7, linewidth=1.5)
        axes1[1].fill_between(time_points, 0, errors, alpha=0.3, color="green")
        axes1[1].set_xlabel("Sample Index")
        axes1[1].set_ylabel("Prediction Error (1=Error, 0=Correct)")
        axes1[1].set_title("Prediction Errors Over Time")
        axes1[1].grid(True, alpha=0.3)
        axes1[1].set_ylim([-0.1, 1.1])

        plt.tight_layout()
        output_file1 = os.path.join(
            os.path.dirname(__file__),
            "demo_oscillator_contact_detector_predictions.png",
        )
        plt.savefig(output_file1, dpi=150, bbox_inches="tight")
        plt.close(fig1)
        print(f"Predictions plot saved to: {output_file1}")

        # Figure 2: Feature visualization (first few features)
        n_features_to_plot = min(6, n_features)
        fig2, axes2 = plt.subplots(2, 3, figsize=(15, 10))
        axes2 = axes2.flatten()

        for i in range(n_features_to_plot):
            ax = axes2[i]
            contact_features = X_val[y_val, i]
            no_contact_features = X_val[~y_val, i]

            ax.hist(
                no_contact_features,
                bins=50,
                alpha=0.6,
                label="No Contact",
                color="tab:blue",
                density=True,
            )
            ax.hist(
                contact_features,
                bins=50,
                alpha=0.6,
                label="Contact",
                color="tab:red",
                density=True,
            )
            ax.set_xlabel(f"Feature {i} Value")
            ax.set_ylabel("Density")
            ax.set_title(f"Feature {i} Distribution")
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(n_features_to_plot, len(axes2)):
            axes2[i].axis("off")

        plt.tight_layout()
        output_file2 = os.path.join(
            os.path.dirname(__file__), "demo_oscillator_contact_detector_features.png"
        )
        plt.savefig(output_file2, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print(f"Features plot saved to: {output_file2}")

        # Figure 3: Filter state visualization (if available)
        # Show h_bar_integral evolution during prediction
        # Note: This requires accessing the filter state, which may not be directly available
        # We'll create a simple visualization of prediction confidence over time

        fig3, ax3 = plt.subplots(1, 1, figsize=(12, 6))

        # Create a simple confidence metric based on prediction consistency
        # (This is a placeholder - in a real scenario, you might use filter state)
        window_size = 10
        confidence = np.zeros(len(y_pred))
        for i in range(len(y_pred)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(y_pred), i + window_size // 2 + 1)
            window_preds = y_pred[start_idx:end_idx]
            # Confidence is based on consistency in the window
            confidence[i] = np.mean(window_preds == y_pred[i])

        ax3.plot(
            time_points, confidence, "m-", linewidth=2, label="Prediction Confidence"
        )
        ax3.axhline(y=0.5, color="k", linestyle="--", alpha=0.5, label="Threshold")
        ax3.set_xlabel("Sample Index")
        ax3.set_ylabel("Confidence")
        ax3.set_title("Prediction Confidence Over Time")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 1.1])

        plt.tight_layout()
        output_file3 = os.path.join(
            os.path.dirname(__file__), "demo_oscillator_contact_detector_confidence.png"
        )
        plt.savefig(output_file3, dpi=150, bbox_inches="tight")
        plt.close(fig3)
        print(f"Confidence plot saved to: {output_file3}")

        print("\n" + "=" * 80)
        print("Demo completed successfully!")
        print("=" * 80)

    # Run the demo
    run_demo()


if __name__ == "__main__":
    main()
