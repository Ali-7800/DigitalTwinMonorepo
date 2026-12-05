"""
Benchmark script comparing confusion matrices between different detectors.

This script evaluates and compares:
- RegressorDetector (ML-based)
- DConvDetector (Dilated Convolution)
- ConvTransformerDetector (Convolution Transformer)

Usage:
    python examples/benchmark.py [data_path]
"""

import argparse
import logging
import sys
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    mean_squared_error,
)

from rodscam.data_structure import SimulationData
from rodscam.model import RegressorDetector, DConvDetector, ConvTransformerDetector
from rodscam.utility.calculus import discrete_derivative

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def custom_feature_extractor(
    data: SimulationData, rod_range: list[int] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Feature extractor that extracts kappa and sigma features.

    Returns:
    --------
    features : NDArray[np.float64]
        Shape: (T, N, F) where T is timeframe, N is number of elements, F is feature channels
    labels : NDArray[np.float64]
        Shape: (T, N) where T is timeframe, N is number of elements
    """
    kappa = data.kappa
    sigma = data.sigma
    T, _, n_voronoi = kappa.shape
    elem_kappa = np.zeros((T, 3, n_voronoi + 1))
    elem_kappa[:, :, :-1] += 0.5 * kappa
    elem_kappa[:, :, 1:] += 0.5 * kappa
    if rod_range is not None:
        start, end = rod_range[0], rod_range[1]
        elem_kappa = elem_kappa[:, :, start:end]
        sigma = sigma[:, :, start:end]
    T, _, n_elements = elem_kappa.shape

    kappa_features = elem_kappa.transpose(0, 2, 1)
    hess_kappa_features = discrete_derivative(elem_kappa, order=2, axis=-1)
    hess_kappa_features = hess_kappa_features.transpose(0, 2, 1)
    sigma_features = sigma.transpose(0, 2, 1)
    hess_sigma_features = discrete_derivative(sigma, order=2, axis=-1)
    hess_sigma_features = hess_sigma_features.transpose(0, 2, 1)

    features = np.concatenate(
        [
            kappa_features,
            hess_kappa_features,
            sigma_features,
            hess_sigma_features,
        ],
        axis=2,
    )

    if rod_range is not None:
        labels = data.contact_labels[:, rod_range[0] : rod_range[1]]
    else:
        labels = data.contact_labels

    return features.astype(np.float64), labels.astype(np.float64)


def evaluate_detector(
    detector, features: NDArray[np.float64], labels: NDArray[np.float64], name: str
):
    """
    Evaluate a detector and return metrics.

    Parameters:
    -----------
    detector : BaseContactDetector
        The detector to evaluate
    features : NDArray[np.float64]
        Input features of shape (T, N, F)
    labels : NDArray[np.float64]
        Ground truth labels of shape (T, N)
    name : str
        Name of the detector for logging

    Returns:
    --------
    predictions : NDArray[np.float64]
        Predictions from the detector
    cm : NDArray
        Confusion matrix
    mse : float
        Mean squared error
    """
    logger.info(f"Training {name}...")
    detector.fit(features, labels)

    logger.info(f"Predicting with {name}...")
    predictions = detector.predict(features)

    labels_flat = labels.flatten()
    predictions_binary = (predictions > 0.5).astype(int)
    predictions_binary_flat = predictions_binary.flatten()

    cm = confusion_matrix(labels_flat, predictions_binary_flat)
    mse = mean_squared_error(labels_flat, predictions.flatten())

    logger.info(f"{name} - MSE: {mse:.4f}")
    logger.info(f"{name} - Classification Report:\n{classification_report(labels_flat, predictions_binary_flat)}")

    return predictions, cm, mse


def main():
    """Main function to run the benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark different contact detectors"
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default="/home/sharing/Localization/3/0.013_1_1_True/data.dat",
        help="Path to the simulation data file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs for neural network detectors (default: 50)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device for neural network detectors (default: cpu)",
    )
    args = parser.parse_args()

    # Load data
    path = args.data_path
    logger.info(f"Loading data from {path}...")
    try:
        data = SimulationData.from_file(path)
    except FileNotFoundError:
        logger.error(f"Data file not found: {path}")
        logger.error("Please provide a valid path to the simulation data file.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        sys.exit(1)

    logger.info(f"Loaded data with shape: {data.position_collection.shape}")
    logger.info(f"Time frames: {data.position_collection.shape[0]}")

    # Extract features
    logger.info("Extracting features...")
    features, labels = custom_feature_extractor(data)
    T_frames, n_elements, n_features = features.shape

    # Analyze label imbalance
    n_total = labels.size
    n_positive = np.count_nonzero(labels)
    n_negative = n_total - n_positive
    positive_ratio = n_positive / n_total
    negative_ratio = n_negative / n_total

    logger.info(
        f"Label imbalance analysis:\n"
        f"  Total samples: {n_total}\n"
        f"  Positive (contact): {n_positive} ({positive_ratio:.3%})\n"
        f"  Negative (non-contact): {n_negative} ({negative_ratio:.3%})"
    )

    # Initialize detectors
    detectors = {
        "RegressorDetector": RegressorDetector(),
        "DConvDetector": DConvDetector(epochs=args.epochs, device=args.device),
        "ConvTransformerDetector": ConvTransformerDetector(
            epochs=args.epochs, device=args.device
        ),
    }

    # Evaluate each detector
    results = {}
    for name, detector in detectors.items():
        predictions, cm, mse = evaluate_detector(detector, features, labels, name)
        results[name] = {
            "predictions": predictions,
            "confusion_matrix": cm,
            "mse": mse,
        }

    # Plot confusion matrices side by side
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (name, result) in enumerate(results.items()):
        cm = result["confusion_matrix"]
        cm_normalized = confusion_matrix(
            labels.flatten(),
            (result["predictions"] > 0.5).astype(int).flatten(),
            normalize="true",
        )
        ConfusionMatrixDisplay(cm_normalized).plot(ax=axes[idx], values_format=".2f")
        axes[idx].set_title(f"{name}\nMSE: {result['mse']:.4f}")

    plt.tight_layout()
    plt.savefig("benchmark_confusion_matrices.png", dpi=150, bbox_inches="tight")
    logger.info("Saved confusion matrices to benchmark_confusion_matrices.png")

    # Plot raw confusion matrices (counts)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (name, result) in enumerate(results.items()):
        cm = result["confusion_matrix"]
        ConfusionMatrixDisplay(cm).plot(ax=axes[idx], values_format="d")
        axes[idx].set_title(f"{name}\nMSE: {result['mse']:.4f}")

    plt.tight_layout()
    plt.savefig("benchmark_confusion_matrices_counts.png", dpi=150, bbox_inches="tight")
    logger.info("Saved confusion matrices (counts) to benchmark_confusion_matrices_counts.png")

    # Summary table
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"{'Detector':<25} {'MSE':<15} {'TP':<10} {'TN':<10} {'FP':<10} {'FN':<10}")
    print("-" * 80)
    for name, result in results.items():
        cm = result["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()
        print(
            f"{name:<25} {result['mse']:<15.4f} {tp:<10} {tn:<10} {fp:<10} {fn:<10}"
        )
    print("=" * 80)

    plt.show()


if __name__ == "__main__":
    main()
