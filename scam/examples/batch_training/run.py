"""
Tutorial: Batch Training with Buffered Dataset Drawing

This tutorial demonstrates how to train a neural network detector using the
buffered drawing method from Dataset for efficient I/O during training.

The script is organized into cells (marked with # %%) that can be run step-by-step.
This allows you to:
- Understand each part of the training pipeline
- Experiment with different configurations
- Debug issues incrementally
- Learn how buffered drawing improves performance

Usage:
    # Run as a script (all cells):
    python examples/batch_training/run.py [OPTIONS] DATA_PATHS...
    
    # Or run interactively in VS Code/PyCharm (execute cells with # %%)
    # Each cell can be run independently after previous cells have been executed
"""

# %%
# Imports and Setup
# -----------------
# First, we import all necessary libraries and set up logging.
# This cell should always be run first.

import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    mean_squared_error,
    f1_score,
)

from rodscam.data_structure import SimulationData
from rodscam.io.dataset import Dataset
from rodscam.model import ConvTransformerDetector
from rodscam.utility.calculus import discrete_derivative

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# %%
# Configuration
# -------------
# Set up your training parameters here. Adjust these values based on your needs:
# - data_paths: List of paths to your simulation data files
# - epochs: Number of training epochs (more epochs = longer training, potentially better results)
# - device: "cpu", "cuda" (for NVIDIA GPUs), or "mps" (for Apple Silicon)
# - batch_size: Number of samples to draw per batch (larger = more memory, faster)
# - train_samples: Number of samples for training (None = use all available minus test_samples)
# - test_samples: Number of samples for testing
# - lr: Learning rate (smaller = slower but more stable, larger = faster but may overshoot)

# Example: Single data file
# data_paths = [Path("data/data.dat")]

# Example: Multiple data files
# data_paths = [Path("data/file1.dat"), Path("data/file2.dat")]

# For command-line usage, these will be set via click arguments
# For interactive use, uncomment and modify the lines above

# Training parameters
epochs = 1000
device = "cpu"  # Change to "cuda" or "mps" if available
batch_size = 128
train_samples = None  # None means use all available minus test_samples
test_samples = 1000
lr = 1e-4

# Directories for outputs
tensorboard_dir = Path("logs")
model_dir = Path("models")

# Optional: Restrict to specific rod segments (e.g., [0, 10] for first 10 elements)
rod_range = None  # Or set to (start, end) tuple

# %%
# Feature Extractor
# -----------------
# Define a custom feature extractor that processes SimulationData into features and labels.
# This extractor computes:
# - kappa (curvature) features
# - Hessian of kappa (second derivative, captures spatial smoothness)
# - sigma (strain) features  
# - Hessian of sigma
# All features are concatenated to create a 12-channel feature vector per element.

def custom_feature_extractor(
    data: SimulationData, rod_range: list[int] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Feature extractor that extracts kappa and sigma features with their derivatives.
    
    This extractor:
    1. Computes element-level kappa and sigma from voronoi-level data
    2. Calculates second derivatives (Hessian) for spatial smoothness
    3. Returns flattened features: (T * n_elements, 12) where 12 = 4 feature types × 3 channels
    
    Returns:
    --------
    features : NDArray[np.float64]
        Shape: (T * n_elements, 12) - flattened features
    labels : NDArray[np.float64]
        Shape: (T * n_elements,) - flattened boolean contact labels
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

    # Extract features: transpose to (T, n_elements, 3) format
    kappa_features = elem_kappa.transpose(0, 2, 1)  # (T, n_elements, 3)
    hess_kappa_features = discrete_derivative(elem_kappa, order=2, axis=-1)
    hess_kappa_features = hess_kappa_features.transpose(0, 2, 1)  # (T, n_elements, 3)
    sigma_features = sigma.transpose(0, 2, 1)  # (T, n_elements, 3)
    hess_sigma_features = discrete_derivative(sigma, order=2, axis=-1)
    hess_sigma_features = hess_sigma_features.transpose(0, 2, 1)  # (T, n_elements, 3)

    # Concatenate all features along the channel dimension
    features_3d = np.concatenate(
        [
            kappa_features,
            hess_kappa_features,
            sigma_features,
            hess_sigma_features,
        ],
        axis=2,  # Total: 12 channels
    )  # Shape: (T, n_elements, 12)

    # Flatten to (T * n_elements, 12) for Dataset compatibility
    features = features_3d.reshape(T * n_elements, 12)

    if rod_range is not None:
        labels = data.contact_labels[:, rod_range[0] : rod_range[1]]
    else:
        labels = data.contact_labels  # Shape: (T, n_elements)

    labels = labels.reshape(-1)

    return features.astype(np.float64), labels.astype(np.float64)

# %%
# Helper Function: Accumulate Batches from Buffered Drawing
# ---------------------------------------------------------
# This function demonstrates how to use the buffered_draw() context manager
# to efficiently load data in batches. The buffered drawing:
# - Uses background workers to preprocess data in parallel
# - Maintains a buffer of preprocessed samples
# - Reduces I/O wait time during training
#
# Note: Dataset.draw() returns flattened samples (N, n_features), but the model
# expects 3D input (N, n_elements, n_features). This function reshapes accordingly.

def accumulate_batches_from_buffered_draw(
    dataset: Dataset,
    batch_size: int,
    total_samples: int,
    n_elements: int,
    n_features: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """
    Accumulate batches from buffered drawing and reshape to 3D format.
    
    This function:
    1. Uses buffered_draw() context manager for efficient I/O
    2. Draws samples in batches to avoid memory issues
    3. Reshapes flattened samples to 3D format expected by the model
    
    Parameters:
    -----------
    dataset : Dataset
        Dataset instance with buffered_draw() method
    batch_size : int
        Size of each batch to draw
    total_samples : int
        Total number of samples to accumulate (should be multiple of n_elements)
    n_elements : int
        Number of rod elements (needed for reshaping)
    n_features : int
        Number of feature channels (12 in our case)
    
    Returns:
    --------
    X_3d : NDArray[np.float64]
        Features of shape (N, n_elements, n_features) where N = total_samples // n_elements
    y_2d : NDArray[np.bool_]
        Labels of shape (N, n_elements)
    """
    # Ensure total_samples is a multiple of n_elements for clean reshaping
    n_time_frames = total_samples // n_elements
    actual_samples = n_time_frames * n_elements
    if actual_samples != total_samples:
        logger.warning(
            f"Total samples ({total_samples}) is not a multiple of n_elements ({n_elements}). "
            f"Using {actual_samples} samples ({n_time_frames} time frames)."
        )
    
    all_X_flat = []
    all_y_flat = []

    # Use buffered drawing context manager
    # This starts background workers that preprocess data in parallel
    # buffer_size: How many samples to keep in the buffer
    # num_workers: Number of parallel workers (more = faster but more memory)
    with dataset.buffered_draw(buffer_size=1000, num_workers=2) as ctx:
        samples_drawn = 0
        while samples_drawn < actual_samples:
            # Draw a batch from the buffer
            remaining = actual_samples - samples_drawn
            current_batch_size = min(batch_size, remaining)
            
            # ctx.draw() returns (X, y) tuple just like dataset.draw()
            # but uses the buffer for faster access
            X_batch_flat, y_batch_flat = ctx.draw(current_batch_size)
            
            all_X_flat.append(X_batch_flat)
            all_y_flat.append(y_batch_flat)
            
            samples_drawn += current_batch_size
            # Log progress every 10 time frames
            if samples_drawn % (n_elements * 10) == 0:
                logger.info(
                    f"Accumulated {samples_drawn}/{actual_samples} samples "
                    f"({samples_drawn // n_elements} time frames)"
                )

    # Concatenate all batches
    X_flat = np.concatenate(all_X_flat, axis=0)  # (actual_samples, n_features)
    y_flat = np.concatenate(all_y_flat, axis=0)  # (actual_samples,)

    # Reshape to 3D: (n_time_frames * n_elements, n_features) -> (n_time_frames, n_elements, n_features)
    # Note: Since Dataset.draw() returns randomly sampled pairs, consecutive samples
    # may not represent actual time frames. For production, consider modifying
    # Dataset to support drawing full time frames.
    X_3d = X_flat.reshape(n_time_frames, n_elements, n_features)
    y_2d = y_flat.reshape(n_time_frames, n_elements)

    logger.info(f"Reshaped to: X={X_3d.shape}, y={y_2d.shape}")
    return X_3d, y_2d

# %%
# Helper Function: Model Evaluation
# ----------------------------------
# This function evaluates a trained model by:
# 1. Making predictions on test data
# 2. Finding the optimal threshold for binary classification (maximizes F1 score)
# 3. Computing various metrics (confusion matrix, MSE, classification report)

def evaluate_model(
    detector, X: NDArray[np.float64], y: NDArray[np.bool_]
) -> dict:
    """
    Evaluate the trained model and return comprehensive metrics.
    
    This function:
    - Makes predictions (returns probabilities in [0, 1])
    - Optimizes threshold for binary classification
    - Computes confusion matrix, MSE, and classification report
    
    Parameters:
    -----------
    detector : BaseContactDetector
        Trained detector model
    X : NDArray[np.float64]
        Test features of shape (N, n_elements, n_features)
    y : NDArray[np.bool_]
        Ground truth labels of shape (N, n_elements)
    
    Returns:
    --------
    dict
        Dictionary containing:
        - predictions: Raw probability predictions
        - confusion_matrix: Confusion matrix
        - mse: Mean squared error
        - optimal_threshold: Threshold that maximizes F1 score
        - optimal_f1: Best F1 score achieved
        - f1_at_0_5: F1 score at default threshold 0.5
    """
    logger.info("Making predictions...")
    predictions = detector.predict(X)  # Shape: (N, n_elements), values in [0, 1]

    # Flatten for metric computation
    labels_flat = y.flatten()
    predictions_flat = predictions.flatten()

    # Optimize threshold for F1 score
    # Try thresholds from 0.0 to 1.0 and find the one that maximizes F1
    thresholds = np.linspace(0.0, 1.0, 101)
    f1_scores = []
    for threshold in thresholds:
        predictions_binary_thresh = (predictions_flat > threshold).astype(int)
        f1 = f1_score(labels_flat, predictions_binary_thresh, zero_division=0)
        f1_scores.append(f1)

    optimal_threshold_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_threshold_idx]
    optimal_f1 = f1_scores[optimal_threshold_idx]

    logger.info("Threshold optimization:")
    logger.info(f"  Optimal threshold: {optimal_threshold:.4f}")
    logger.info(f"  Optimal F1 score: {optimal_f1:.4f}")
    logger.info(f"  (Default threshold 0.5 F1 score: {f1_scores[50]:.4f})")

    # Use optimal threshold for binary predictions
    predictions_binary = (predictions > optimal_threshold).astype(int)
    predictions_binary_flat = predictions_binary.flatten()

    # Compute metrics
    cm = confusion_matrix(labels_flat, predictions_binary_flat)
    mse = mean_squared_error(labels_flat, predictions_flat)

    logger.info("\nClassification Report:")
    logger.info(classification_report(labels_flat, predictions_binary_flat))

    logger.info(f"\nMean Squared Error: {mse:.4f}")

    return {
        "predictions": predictions,
        "confusion_matrix": cm,
        "mse": mse,
        "optimal_threshold": optimal_threshold,
        "optimal_f1": optimal_f1,
        "f1_at_0_5": f1_scores[50],
    }

# %%
# Step 1: Load and Prepare Dataset
# ---------------------------------
# Create a Dataset instance with your data files and feature extractor.
# The Dataset will handle lazy loading and provide the buffered_draw() method.
#
# For interactive use: Set data_paths in the Configuration cell above
# For script use: data_paths will be provided via command-line arguments

def setup_dataset(data_paths_input, rod_range_input=None):
    """Setup and return a Dataset instance."""
    # Handle different input types
    if isinstance(data_paths_input, (str, Path)):
        data_paths_list = [Path(data_paths_input)]
    elif isinstance(data_paths_input, (list, tuple)):
        data_paths_list = [Path(p) for p in data_paths_input]
    else:
        data_paths_list = list(data_paths_input)
    
    # Validate data paths
    for path in data_paths_list:
        if not path.exists():
            logger.error(f"Data file not found: {path}")
            raise FileNotFoundError(f"Data file not found: {path}")
    
    logger.info(f"Loading dataset from {len(data_paths_list)} file(s)...")
    
    # Create dataset with custom feature extractor
    dataset = Dataset(
        file_paths=[str(p) for p in data_paths_list],
        rod_range=rod_range_input,
        feature_extractor=custom_feature_extractor,
    )
    
    # Get dataset information
    total_samples = dataset.count_data()
    logger.info(f"Total samples in dataset: {total_samples}")
    
    return dataset, data_paths_list

# For interactive use: Uncomment and modify the line below
# dataset, data_paths_list = setup_dataset([Path("data/data.dat")], rod_range=rod_range)

# %%
# Step 2: Determine Training/Test Split
# --------------------------------------
# Decide how many samples to use for training and testing.
# The remaining samples will be used for training (if train_samples is None).

def determine_split(total_samples, train_samples_input, test_samples_input):
    """Determine training and test sample counts."""
    actual_train_samples = train_samples_input if train_samples_input is not None else total_samples - test_samples_input
    if actual_train_samples > total_samples:
        logger.warning(
            f"Requested {actual_train_samples} training samples, but only {total_samples} available. "
            f"Using all available samples."
        )
        actual_train_samples = total_samples
        test_samples_input = 0
    
    logger.info(f"Training samples: {actual_train_samples}")
    logger.info(f"Test samples: {test_samples_input}")
    return actual_train_samples, test_samples_input

# For interactive use: Uncomment after running Step 1
# actual_train_samples, test_samples = determine_split(total_samples, train_samples, test_samples)

# %%
# Step 3: Infer Data Structure
# -----------------------------
# We need to know the number of elements and features to properly reshape the data.
# This information is extracted from the first data file.

def infer_data_structure(data_paths_list_input, rod_range_input=None):
    """Infer n_elements and n_features from the data."""
    logger.info("Inferring data structure from first file...")
    first_data = SimulationData.from_file(str(data_paths_list_input[0]))
    if rod_range_input:
        n_elements = rod_range_input[1] - rod_range_input[0]
    else:
        n_elements = first_data.contact_labels.shape[1]
    
    # n_features from our custom extractor is 12 (4 feature types × 3 channels)
    n_features = 12
    
    logger.info(f"Data structure: n_elements={n_elements}, n_features={n_features}")
    return n_elements, n_features

# For interactive use: Uncomment after running Step 1
# n_elements, n_features = infer_data_structure(data_paths_list, rod_range)

# %%
# Step 4: Load Training Data with Buffered Drawing
# -------------------------------------------------
# This is where buffered drawing shines! Instead of loading all data at once
# (which can be slow and memory-intensive), we use buffered_draw() to:
# - Load data in batches
# - Use background workers for parallel preprocessing
# - Maintain a buffer for fast access
#
# This step may take a while depending on your dataset size, but it's much
# faster than loading everything synchronously.

# For interactive use: Uncomment after running Steps 1-3
# logger.info("Accumulating training data using buffered drawing...")
# X_train, y_train = accumulate_batches_from_buffered_draw(
#     dataset=dataset,
#     batch_size=batch_size,
#     total_samples=actual_train_samples,
#     n_elements=n_elements,
#     n_features=n_features,
# )
# logger.info(f"Training data shape: X={X_train.shape}, y={y_train.shape}")

# %%
# Step 5: Analyze Label Distribution
# -----------------------------------
# Check the class distribution in your training data. This helps understand:
# - Whether classes are balanced or imbalanced
# - If you need to adjust loss functions or sampling strategies

def analyze_labels(y):
    """Analyze and log label distribution."""
    n_total = y.size
    n_positive = np.count_nonzero(y)
    n_negative = n_total - n_positive
    positive_ratio = n_positive / n_total
    negative_ratio = n_negative / n_total
    
    logger.info(
        f"Label imbalance analysis:\n"
        f"  Total samples: {n_total}\n"
        f"  Positive (contact): {n_positive} ({positive_ratio:.3%})\n"
        f"  Negative (non-contact): {n_negative} ({negative_ratio:.3%})"
    )

# For interactive use: Uncomment after running Step 4
# analyze_labels(y_train)

# %%
# Step 6: Initialize the Model
# ------------------------------
# Create a ConvTransformerDetector instance with your chosen hyperparameters.
# The model will automatically handle:
# - Network architecture
# - Loss functions (BCE with logits, spatial smoothness, etc.)
# - Optimizer setup
# - TensorBoard logging (if tensorboard_dir is provided)

def create_detector(epochs_input, lr_input, device_input, tensorboard_dir_input, model_dir_input):
    """Create and return a detector instance."""
    logger.info("Initializing detector...")
    detector = ConvTransformerDetector(
        epochs=epochs_input,
        lr=lr_input,
        device=device_input,
        tensorboard_log_dir=str(tensorboard_dir_input),
        save_model_dir=str(model_dir_input),
    )
    
    logger.info(f"Model initialized on device: {device_input}")
    logger.info(f"TensorBoard logs: {tensorboard_dir_input}")
    logger.info(f"Model save directory: {model_dir_input}")
    return detector

# For interactive use: Uncomment and modify parameters as needed
# detector = create_detector(epochs, lr, device, tensorboard_dir, model_dir)

# %%
# Step 7: Train the Model
# -----------------------
# This is the main training step. The model will:
# - Process all training data
# - Update weights using gradient descent
# - Log metrics to TensorBoard (if enabled)
# - Save checkpoints periodically
#
# Training time depends on:
# - Number of epochs
# - Dataset size
# - Device (CPU is slower than GPU/MPS)
# - Model complexity

# For interactive use: Uncomment after running Steps 4 and 6
# logger.info("Training model...")
# logger.info("This may take a while. Progress will be shown below...")
# detector.fit(X_train, y_train)
# logger.info("Training completed!")

# %%
# Step 8: Load Test Data and Evaluate
# -------------------------------------
# If you have test samples, load them and evaluate the trained model.
# This step uses the same buffered drawing approach for consistency.

def evaluate_on_test_data(dataset_input, detector_input, test_samples_input, 
                          batch_size_input, n_elements_input, n_features_input):
    """Load test data and evaluate the model."""
    if test_samples_input > 0:
        logger.info("Accumulating test data using buffered drawing...")
        X_test, y_test = accumulate_batches_from_buffered_draw(
            dataset=dataset_input,
            batch_size=batch_size_input,
            total_samples=test_samples_input,
            n_elements=n_elements_input,
            n_features=n_features_input,
        )
        logger.info(f"Test data shape: X={X_test.shape}, y={y_test.shape}")

        # Evaluate the model
        results = evaluate_model(detector_input, X_test, y_test)
        logger.info("Evaluation completed!")
        return X_test, y_test, results
    return None, None, None

# For interactive use: Uncomment after running Steps 1, 3, 6, and 7
# X_test, y_test, results = evaluate_on_test_data(
#     dataset, detector, test_samples, batch_size, n_elements, n_features
# )

# %%
# Step 9: Visualize Results (Optional)
# --------------------------------------
# Create a confusion matrix plot to visualize model performance.
# This requires matplotlib to be installed.

def plot_confusion_matrix(detector_input, X_test_input, y_test_input, results_input):
    """Create and save confusion matrix plot."""
    try:
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(8, 6))
        cm_normalized = confusion_matrix(
            y_test_input.flatten(),
            (detector_input.predict(X_test_input) > results_input["optimal_threshold"]).astype(int).flatten(),
            normalize="true",
        )
        ConfusionMatrixDisplay(cm_normalized).plot(ax=ax, values_format=".2f")
        ax.set_title(
            f"Confusion Matrix (Normalized)\n"
            f"MSE: {results_input['mse']:.4f}, F1: {results_input['optimal_f1']:.4f}"
        )
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
        logger.info("Saved confusion matrix to confusion_matrix.png")
        plt.show()
    except ImportError:
        logger.warning("matplotlib not available, skipping confusion matrix plot")

# For interactive use: Uncomment after running Step 8
# if results is not None:
#     plot_confusion_matrix(detector, X_test, y_test, results)

# %%
# Command-Line Interface (for script execution)
# ---------------------------------------------
# The code below enables running this script from the command line.
# When run as a script, click handles argument parsing and calls main().
# When run interactively (cell-by-cell), the cells above are executed directly.

import click

# %%
# Command-Line Interface (for script execution)
# ---------------------------------------------
# The code below enables running this script from the command line.
# When run as a script, it executes the full training pipeline.
# When run interactively (cell-by-cell), execute the cells above step by step.

import click

@click.command()
@click.argument("data_paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--epochs", type=int, default=1000, help="Number of training epochs", show_default=True)
@click.option("--device", type=click.Choice(["cpu", "cuda", "mps"], case_sensitive=False), 
              default="cpu", help="Device for neural network", show_default=True)
@click.option("--batch-size", type=int, default=128, help="Batch size for drawing samples", show_default=True)
@click.option("--train-samples", type=int, default=None, 
              help="Number of training samples to use (default: use all available minus test samples)")
@click.option("--test-samples", type=int, default=1000, help="Number of test samples to use", show_default=True)
@click.option("--lr", type=float, default=1e-4, help="Learning rate", show_default=True)
@click.option("--tensorboard-dir", type=click.Path(path_type=Path), default="logs", 
              help="Directory for TensorBoard logs", show_default=True)
@click.option("--model-dir", type=click.Path(path_type=Path), default="models", 
              help="Directory to save models", show_default=True)
@click.option("--rod-range", type=(int, int), default=None, 
              help="Rod range as start end (e.g., --rod-range 0 10)")
def main(
    data_paths: Tuple[Path, ...],
    epochs: int,
    device: str,
    batch_size: int,
    train_samples: Optional[int],
    test_samples: int,
    lr: float,
    tensorboard_dir: Path,
    model_dir: Path,
    rod_range: Optional[Tuple[int, int]],
):
    """Train neural network detector using buffered dataset drawing.
    
    DATA_PATHS: Paths to simulation data files (one or more)
    
    This function executes the full training pipeline when run as a script.
    For interactive use, run the cells above step by step.
    """
    logger.info("=" * 80)
    logger.info("Starting Training Pipeline")
    logger.info("=" * 80)
    
    # Step 1: Setup dataset
    dataset, data_paths_list = setup_dataset(data_paths, rod_range)
    total_samples = dataset.count_data()
    
    # Step 2: Determine split
    actual_train_samples, actual_test_samples = determine_split(
        total_samples, train_samples, test_samples
    )
    
    # Step 3: Infer data structure
    n_elements, n_features = infer_data_structure(data_paths_list, rod_range)
    
    # Step 4: Load training data
    logger.info("Accumulating training data using buffered drawing...")
    X_train, y_train = accumulate_batches_from_buffered_draw(
        dataset=dataset,
        batch_size=batch_size,
        total_samples=actual_train_samples,
        n_elements=n_elements,
        n_features=n_features,
    )
    logger.info(f"Training data shape: X={X_train.shape}, y={y_train.shape}")
    
    # Step 5: Analyze labels
    analyze_labels(y_train)
    
    # Step 6: Initialize model
    detector = create_detector(epochs, lr, device, tensorboard_dir, model_dir)
    
    # Step 7: Train model
    logger.info("Training model...")
    logger.info("This may take a while. Progress will be shown below...")
    detector.fit(X_train, y_train)
    logger.info("Training completed!")
    
    # Step 8: Evaluate on test data
    if actual_test_samples > 0:
        X_test, y_test, results = evaluate_on_test_data(
            dataset, detector, actual_test_samples, batch_size, n_elements, n_features
        )
        
        # Step 9: Visualize results
        if results is not None:
            plot_confusion_matrix(detector, X_test, y_test, results)
    
    logger.info("=" * 80)
    logger.info("Training Pipeline Completed")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
