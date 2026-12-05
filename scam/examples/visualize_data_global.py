"""
Visualize simulation data using Open3D.

This example demonstrates how to load and visualize position_collection
and contact points from simulation data using Open3D.
"""

# %%

import gc
import time
import logging
import os
import sys
import tempfile
import shutil

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import open3d as o3d

import imageio

from rodscam.data_structure import SimulationData
# from rodscam import RegressorDetector as Method
from rodscam import DConvDetector as Method
# from rodscam import ConvTransformerDetector as Method

# Configure logging
logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger(__name__)

# %%
# Load data from file
# -------------------
# Specify the path to your data file and load it using SimulationData.from_file()

#path = "/home/sharing/Localization/3/0.013_1_1_True/data.dat"
path = "data/data.dat"
data = SimulationData.from_file(path)

logger.info(f"Loaded data with shape: {data.position_collection.shape}")
logger.info(f"Time frames: {data.position_collection.shape[0]}")
logger.info(f"Number of nodes: {data.position_collection.shape[2]}")


# %%
# Custom feature extractor
# ------------------------
from rodscam.utility.calculus import discrete_derivative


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

    # Transpose to (T, N, F) format where F is the channel dimension
    kappa_features = elem_kappa.transpose(0, 2, 1)  # (T, n_elements, 3)
    hess_kappa_features = discrete_derivative(elem_kappa, order=2, axis=-1)
    hess_kappa_features = hess_kappa_features.transpose(0, 2, 1)  # (T, n_elements, 3)
    sigma_features = sigma.transpose(0, 2, 1)  # (T, n_elements, 3)
    hess_sigma_features = discrete_derivative(sigma, order=2, axis=-1)
    hess_sigma_features = hess_sigma_features.transpose(0, 2, 1)  # (T, n_elements, 3)

    elem_rest_kappa = np.zeros((T, 3, n_elements))
    elem_rest_kappa[:, :, :-1] += 0.5 * data.rest_kappa
    elem_rest_kappa[:, :, 1:] += 0.5 * data.rest_kappa
    elem_rest_kappa_features = elem_rest_kappa.transpose(0, 2, 1)  # (T, n_elements, 3)
    elem_rest_sigma_features = data.rest_sigma.transpose(0, 2, 1)  # (T, n_elements, 3)

    # Concatenate along the feature (channel) axis
    features = np.concatenate(
        [
            kappa_features,
            hess_kappa_features,
            sigma_features,
            hess_sigma_features,
            elem_rest_kappa_features,
            elem_rest_sigma_features,
        ],
        axis=2,  # Concatenate along feature dimension
    )  # Shape: (T, n_elements, F)

    if rod_range is not None:
        labels = data.contact_labels[
            :, rod_range[0] : rod_range[1]
        ]  # Shape: (T, n_elements)
    else:
        labels = data.contact_labels  # Shape: (T, n_elements)

    return features, labels


# %%
# Prepare data for training
# -------------------------
# Extract features and labels for training
features, labels = custom_feature_extractor(data)  # features: (T, N, F), labels: (T, N)
print(f"{features.shape=}")
T_frames, n_elements, n_features = features.shape

# Analyze label imbalance (percentage of positive vs negative contact labels)
n_total = labels.size
assert n_total > 0, "No samples found"
n_positive = np.count_nonzero(labels)
n_negative = n_total - n_positive
positive_ratio = n_positive / n_total
negative_ratio = n_negative / n_total

print(
    f"Label imbalance analysis:\n"
    f"  Total samples: {n_total}\n"
    f"  Positive (contact): {n_positive} ({positive_ratio:.3%})\n"
    f"  Negative (non-contact): {n_negative} ({negative_ratio:.3%})"
)


# %%
# Initialize and train model
# --------------------------
# GlobalRegressorDetector takes (n_samples, n_features) features and (n_samples, n_elements) labels
# For global prediction, reshape features from (T, N, F) to (T, N*F) - each time frame has all element features concatenated
# Labels are already (T, N) which matches the expected output shape

detector = Method(
    epochs=10_000,
    lr=1e-4,
    device="mps",
    tensorboard_log_dir="logs",
    save_model_dir="models"
)
detector.fit(features, labels)
predictions = detector.predict(features)  # Shape: (T, N), values in [0, 1]
logger.info(
    f"Model training completed. n_features: {n_features}, n_elements: {n_elements}"
)

fig, axes = plt.subplots(2, 1, figsize=(10, 5))
im = axes[0].imshow(labels.T, vmin=0.0, vmax=1.0)
axes[0].set_title("Ground Truth")
plt.colorbar(im, ax=axes[0])
im = axes[1].imshow(predictions.T, vmin=0.0, vmax=1.0)
axes[1].set_title("Predictions")
plt.colorbar(im, ax=axes[1])
plt.tight_layout()

# %%
# Evaluation metrics
# ------------------
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    mean_squared_error,
    f1_score,
)

# Optimize threshold for F1 score
labels_flat = labels.flatten()
predictions_flat = predictions.flatten()

# Try different thresholds and find the one that maximizes F1 score
thresholds = np.linspace(0.0, 1.0, 101)
f1_scores = []
for threshold in thresholds:
    predictions_binary_thresh = (predictions_flat > threshold).astype(int)
    f1 = f1_score(labels_flat, predictions_binary_thresh, zero_division=0)
    f1_scores.append(f1)

optimal_threshold_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_threshold_idx]
optimal_f1 = f1_scores[optimal_threshold_idx]

print(f"Threshold optimization:")
print(f"  Optimal threshold: {optimal_threshold:.4f}")
print(f"  Optimal F1 score: {optimal_f1:.4f}")
print(f"  (Default threshold 0.5 F1 score: {f1_scores[50]:.4f})")

# Visualize F1 score vs threshold
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(thresholds, f1_scores, "b-", linewidth=2, label="F1 Score")
ax.axvline(optimal_threshold, color="r", linestyle="--", linewidth=2, label=f"Optimal threshold ({optimal_threshold:.4f})")
ax.axvline(0.5, color="g", linestyle="--", linewidth=1, alpha=0.7, label="Default threshold (0.5)")
ax.set_xlabel("Threshold")
ax.set_ylabel("F1 Score")
ax.set_title("F1 Score vs Threshold")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()

# Use optimal threshold for binary predictions
predictions_binary = (predictions > optimal_threshold).astype(int)
predictions_binary_flat = predictions_binary.flatten()

print(classification_report(labels_flat, predictions_binary_flat))

fig, ax = plt.subplots()
cm = confusion_matrix(labels_flat, predictions_binary_flat, normalize="true")
ConfusionMatrixDisplay(cm).plot(ax=ax)

fig, ax = plt.subplots()
cm = confusion_matrix(labels_flat, predictions_binary_flat)
ConfusionMatrixDisplay(cm).plot(ax=ax)

# Regression metrics
mse = mean_squared_error(labels.flatten(), predictions.flatten())
print(f"Mean Squared Error: {mse:.4f}")

plt.show()

# Weights
# weights = detector.importance_scores(features, labels)
# n_features = weights.shape[0]
# for i in range(n_features):
#     plt.figure()
#     plt.imshow(weights[i])
#     plt.colorbar()
#     plt.title(f"Importance Scores for Feature {i}")
#     plt.xlabel("Output data")
#     plt.ylabel("Input data")
#     plt.tight_layout()

# %%
# Visualize position_collection and contact points
# ------------------------------------------------
# Convert position_collection to line sets for visualization
# position_collection shape: (T, 3, n_elements+1)
# contact_labels shape: (T, n_elements)

T, n_elements = data.shape

# Video recording configuration
RECORD_VIDEO = True # Set to True to record video
OUTPUT_VIDEO_PATH = "visualization_output.mp4"  # Output video file path
FPS = 20  # Frames per second for output video

# Setup temporary directory for frame capture if recording
temp_frame_dir = None
frame_paths = []
if RECORD_VIDEO:
    temp_frame_dir = tempfile.mkdtemp(prefix="visualization_frames_")
    logger.info(f"Video recording enabled. Frames will be saved to: {temp_frame_dir}")
    logger.info(f"Output video will be saved to: {OUTPUT_VIDEO_PATH}")

vis = o3d.visualization.Visualizer()
vis.create_window(window_name="Rod and contact Visualization", width=800, height=1200)

# Black background
render_option = vis.get_render_option()
render_option.background_color = np.array([0.1, 0.1, 0.1])  # Black background
# render_option.line_width = 1.5
# render_option.show_coordinate_frame = True

# coordinate frame
coor_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.01)
vis.add_geometry(coor_frame)

# Create line set for the rod
# Color the rod (blue to red based on node index)
line_set = o3d.geometry.LineSet()
vis.add_geometry(line_set)

lines = []
for i in range(n_elements):
    lines.append([i, i + 1])
line_set.lines = o3d.utility.Vector2iVector(lines)
line_colors = np.zeros((len(lines), 3))
for i in range(len(lines)):
    line_colors[i] = [i / len(lines), 0.5, 1.0 - i / len(lines)]
line_set.colors = o3d.utility.Vector3dVector(line_colors)

# Create point cloud
contact_pcd = o3d.geometry.PointCloud()
vis.add_geometry(contact_pcd)

# Cache for contact history to avoid O(n²) recalculation
cached_contact_points = None
cached_contact_colors = None

# Video recording state
frames_captured = 0


def get_contact_colors(ground_truth, likelihood, element_positions):
    """
    Get colors for contact points based on likelihood predictions.

    Only shows points where ground_truth is True (actual contacts).
    Colors are based on how well the model predicted the contact:
    - Green: high likelihood (good prediction)
    - Yellow: medium likelihood
    - Red: low likelihood (missed contact)

    Parameters:
    -----------
    ground_truth : NDArray[np.bool_]
        Ground truth contact labels, shape: (n_elements,)
    likelihood : NDArray[np.float64]
        Model likelihood predictions, shape: (n_elements,), values in [0, 1]
    element_positions : NDArray[np.float64]
        Element positions, shape: (n_elements, 3)

    Returns:
    --------
    contact_points : NDArray[np.float64]
        Contact point positions, shape: (n_contacts, 3)
    colors : NDArray[np.float64]
        Colors for contact points, shape: (n_contacts, 3)
        Color gradient from red (low likelihood) to green (high likelihood)
    """
    # Only show actual contact points
    contact_mask = ground_truth.astype(bool)
    if contact_mask.sum() == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    contact_points = element_positions[contact_mask]
    contact_likelihood = likelihood[contact_mask]

    # Color gradient: red (0) -> yellow (0.5) -> green (1)
    # R: 1 -> 1 -> 0 (stays 1 until 0.5, then decreases)
    # G: 0 -> 1 -> 1 (increases until 0.5, then stays 1)
    # B: 0 -> 0 -> 0 (always 0)
    n_contacts = len(contact_likelihood)
    colors = np.zeros((n_contacts, 3))

    # Red channel: 1 for likelihood < 0.5, decreases to 0 for likelihood > 0.5
    colors[:, 0] = np.where(
        contact_likelihood < 0.5, 1.0, 2.0 * (1.0 - contact_likelihood)
    )
    # Green channel: increases from 0 to 1 as likelihood goes from 0 to 0.5, then stays 1
    colors[:, 1] = np.where(contact_likelihood < 0.5, 2.0 * contact_likelihood, 1.0)

    return contact_points, colors


def reset_contact_points():
    """Reset contact point cloud for t=0 initialization."""
    global cached_contact_points, cached_contact_colors

    # Initialize with frame 0
    t = 0
    element_positions = data.element_positions_at(t)  # Shape: (3, n_elements)
    ground_truth = data.contact_labels[t]  # Shape: (n_elements,)
    likelihood = predictions[t]  # Shape: (n_elements,), values in [0, 1]

    # Build initial cache from frame 0
    cached_contact_points, cached_contact_colors = get_contact_colors(
        ground_truth, likelihood, element_positions.T
    )
    contact_pcd.points = o3d.utility.Vector3dVector(cached_contact_points)
    contact_pcd.colors = o3d.utility.Vector3dVector(cached_contact_colors)


def update_contact_points(t):
    """Update contact point cloud based on current frame and history flag."""
    global cached_contact_points, cached_contact_colors

    # Get current frame contacts
    element_positions = data.element_positions_at(t)  # Shape: (3, n_elements)
    ground_truth = data.contact_labels[t]  # Shape: (n_elements,)
    likelihood = predictions[t]  # Shape: (n_elements,), values in [0, 1]

    contact_points, colors = get_contact_colors(
        ground_truth, likelihood, element_positions.T
    )
    if contact_points.shape[0] > 0:
        cached_contact_points = np.concatenate(
            [cached_contact_points, contact_points], axis=0
        )
        cached_contact_colors = np.concatenate([cached_contact_colors, colors], axis=0)

    # Update point cloud from cache
    contact_pcd.points = o3d.utility.Vector3dVector(cached_contact_points)
    contact_pcd.colors = o3d.utility.Vector3dVector(cached_contact_colors)


def update_geometry(vis):
    """Update the line set and contact points with current frame data."""
    global frame_idx, frames_captured
    frame_start_time = time.perf_counter()

    positions = data.position_collection[frame_idx]  # Shape: (3, n_nodes)

    # Update rod in graphics
    line_set.colors = o3d.utility.Vector3dVector(line_colors)
    line_set.points = o3d.utility.Vector3dVector(positions.T)
    vis.update_geometry(line_set)

    if frame_idx == 0:
        reset_contact_points()
    else:
        update_contact_points(frame_idx)
        vis.update_geometry(contact_pcd)

    # Capture frame for video if recording
    if RECORD_VIDEO:
        frame_path = os.path.join(temp_frame_dir, f"frame_{frames_captured:05d}.png")
        vis.capture_screen_image(frame_path, do_render=True)
        frame_paths.append(frame_path)
        frames_captured += 1

        # Log progress every 100 frames
        if frames_captured % 100 == 0:
            logger.info(f"Captured {frames_captured} frames...")

    # Calculate and print processing time
    frame_end_time = time.perf_counter()
    processing_time = (
        frame_end_time - frame_start_time
    ) * 1000  # Convert to milliseconds
    # logger.info(f"Frame {frame_idx}: Processing time: {processing_time:.2f} ms")

    # Update frame index for next iteration
    frame_idx = (frame_idx + 1) % T
    if frame_idx == 0:
        gc.collect()
        vis.close()

    time.sleep(0.05)  # Probably not needed. Here just for slowing down the animation

    return False  # Continue animation


# Initialize with first frame
frame_idx = 0
positions = data.position_collection[frame_idx]
line_set.colors = o3d.utility.Vector3dVector(line_colors)
line_set.points = o3d.utility.Vector3dVector(positions.T)
vis.update_geometry(line_set)  # Ensure geometry is updated before animation starts
reset_contact_points()
vis.register_animation_callback(update_geometry)

# Set up view
view_ctl = vis.get_view_control()
view_ctl.set_front([0, 1, 0])
view_ctl.set_up([0, 0, 1])
# view_ctl.set_lookat([0, 0, 0])
view_ctl.set_zoom(8.00)
view_ctl.camera_local_translate(forward=-0.01, right=-0.02, up=-0.035)
# view_ctl.scale(0.70)
# view_ctl.set_lookat([0, 0, 0])

# https://github.com/isl-org/Open3D/issues/497
# cam = vis.get_view_control().convert_to_pinhole_camera_parameters()
# vis.reset_view_point(True)
# vis.get_view_control().convert_from_pinhole_camera_parameters(cam)

# Run visualization
if RECORD_VIDEO:
    logger.info("Starting visualization with video recording.")
    logger.info("Recording one complete loop of frames...")
else:
    logger.info("Starting visualization.")
    logger.info("Close the window to exit.")
vis.run()
vis.clear_geometries()
vis.destroy_window()

# Create video from captured frames
if RECORD_VIDEO and frame_paths:
    try:
        logger.info(f"Creating video from {len(frame_paths)} frames...")
        with imageio.get_writer(
            OUTPUT_VIDEO_PATH, fps=FPS, codec="libx264", quality=8
        ) as writer:
            for frame_path in frame_paths:
                if os.path.exists(frame_path):
                    image = imageio.v2.imread(frame_path)
                    writer.append_data(image)
        logger.info(f"Video saved successfully to: {OUTPUT_VIDEO_PATH}")
    except Exception as e:
        logger.error(f"Failed to create video: {e}")
    finally:
        # Clean up temporary frame files
        if temp_frame_dir and os.path.exists(temp_frame_dir):
            shutil.rmtree(temp_frame_dir)
            logger.info("Cleaned up temporary frame files.")

# %%
