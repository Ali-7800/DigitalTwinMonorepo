"""Open3D visualization helpers for rodscam data structures."""

import numpy as np
from numpy.typing import NDArray
from typing import Callable
import open3d as o3d

from .geometry import create_rod_lineset
from ..data_structure import SimulationData


class _CreateLineset:
    """Namespace class for create_lineset functions."""
    
    @staticmethod
    def from_simulation_data(
        data: SimulationData,
        time_frame: int = 0,
        colors: str | NDArray[np.float64] | None = None,
    ) -> tuple[list[o3d.geometry.LineSet], Callable[[int], None]]:
        """
        Create an Open3D LineSet from SimulationData with an update function.
        
        Parameters
        ----------
        data : SimulationData
            Simulation data containing position_collection
        time_frame : int, optional
            Time frame index (default: 0)
        colors : str | NDArray[np.float64] | None, optional
            Colors for lines. If "index", generates gradient colors based on element index.
            If array, should be shape (n_elements, 3) for RGB values in [0, 1].
            If None, no colors are applied.
        
        Returns
        -------
        tuple[list[o3d.geometry.LineSet], Callable[[int], None]]
            Tuple of (rod_linesets, update_fn). rod_linesets is a list of LineSet objects.
            update_fn is a callable that accepts frame_idx and updates the LineSets in-place.
        """
        # Validate time_frame
        T = data.position_collection.shape[0]  # Number of time frames
        if time_frame < 0 or time_frame >= T:
            raise IndexError(
                f"time_frame {time_frame} is out of bounds. "
                f"Valid range is [0, {T-1}] (data has {T} time frames)."
            )
        
        # Extract positions from SimulationData at the given time frame
        # position_collection shape: (T, 3, n_nodes)
        positions = data.position_collection[time_frame]  # Shape: (3, n_nodes)
        
        # Transpose to (n_nodes, 3) format expected by create_rod_lineset
        positions = positions.T  # Shape: (n_nodes, 3)
        
        # Get number of elements
        n_elements = len(data)
        
        # Handle colors parameter
        colors_array = None
        if isinstance(colors, str) and colors == "index":
            # Generate gradient colors based on element index
            # Gradient from blue (0, 0.5, 1.0) to red (1.0, 0.5, 0.0)
            colors_array = np.zeros((n_elements, 3), dtype=np.float64)
            for i in range(n_elements):
                colors_array[i] = [i / n_elements, 0.5, 1.0 - i / n_elements]
        elif colors is not None:
            # Assume it's an array
            colors_array = colors
        
        # Create the LineSet using the existing function
        lineset = create_rod_lineset(positions, n_elements, colors=colors_array)
        rod_linesets = [lineset]
        
        # Create update function closure
        def update_fn(frame_idx: int) -> None:
            """Update LineSet points (and colors if needed) for the given frame_idx."""
            # Validate frame_idx
            if frame_idx < 0 or frame_idx >= T:
                raise IndexError(
                    f"frame_idx {frame_idx} is out of bounds. "
                    f"Valid range is [0, {T-1}] (data has {T} time frames)."
                )
            
            # Extract positions for the new frame
            new_positions = data.position_collection[frame_idx]  # Shape: (3, n_nodes)
            new_positions = new_positions.T  # Shape: (n_nodes, 3)
            
            # Update points in-place
            rod_linesets[0].points = o3d.utility.Vector3dVector(new_positions)
            
            # Update colors if they were set
            if colors_array is not None:
                rod_linesets[0].colors = o3d.utility.Vector3dVector(colors_array)
        
        return (rod_linesets, update_fn)


class _CreateContactPointCloud:
    """Namespace class for create_contact_pointcloud functions."""

    @staticmethod
    def from_simulation_data(
        data: SimulationData,
        time_frame: int = 0,
        colors: str | NDArray[np.float64] | None = None,
        cache_frames: int | None = None,
    ) -> tuple[list[o3d.geometry.PointCloud], Callable[[int], None]]:
        """
        Create an Open3D PointCloud (or PointClouds) from SimulationData with an update function.

        Shows contact points by filtering element positions using contact_labels.
        Only displays element positions where contacts occur (contact_labels are True).

        Parameters:
        -----------
        data : SimulationData
            The simulation data containing position and contact information.
        time_frame : int, default=0
            Initial time frame to display.
        colors : str | NDArray[np.float64] | None, optional
            Color specification for the point cloud.
        cache_frames : int | None, optional
            Number of frames to cache. When None, only current frame's contact points
            are shown (no caching). When provided, accumulates contact points from
            the last N frames.
        """
        # Validate cache_frames parameter
        if cache_frames is not None and cache_frames < 0:
            raise ValueError(f"cache_frames must be non-negative, got {cache_frames}")

        # Validate time_frame
        T = data.position_collection.shape[0]
        if time_frame < 0 or time_frame >= T:
            raise IndexError(
                f"time_frame {time_frame} is out of bounds. "
                f"Valid range is [0, {T-1}] (data has {T} time frames)."
            )

        # Get element positions (midpoints between nodes) and filter by contact labels
        # element_positions_at returns shape (3, n_elements)
        element_positions = data.element_positions_at(time_frame)  # (3, n_elements)
        element_positions = element_positions.T  # (n_elements, 3)

        # Filter to only show contact points (where contact_labels are True)
        # data.contact_labels shape: (T, n_elements)
        contact_for_frame = data.contact_labels[time_frame].astype(bool)
        if contact_for_frame.shape[0] == element_positions.shape[0]:
            contact_positions = element_positions[contact_for_frame]
        else:
            contact_positions = np.empty((0, 3), dtype=np.float64)

        pointcloud = o3d.geometry.PointCloud()
        pointcloud.points = o3d.utility.Vector3dVector(contact_positions)
        
        # Handle colors parameter
        if isinstance(colors, str) and colors == "labels":
            # Assign green color to contact points
            if contact_positions.shape[0] > 0:
                contact_colors = np.tile([0.0, 1.0, 0.0], (contact_positions.shape[0], 1))
                pointcloud.colors = o3d.utility.Vector3dVector(contact_colors)
        
        contact_pointclouds: list[o3d.geometry.PointCloud] = [pointcloud]

        # Initialize cache if caching is enabled
        if cache_frames is not None and cache_frames > 1:
            cached_frames: list[int] = [time_frame]
        else:
            cached_frames = None

        def update_fn(frame_idx: int) -> None:
            # Validate frame_idx
            if frame_idx < 0 or frame_idx >= T:
                raise IndexError(
                    f"frame_idx {frame_idx} is out of bounds. "
                    f"Valid range is [0, {T-1}] (data has {T} time frames)."
                )

            # Get element positions for the new frame and filter by contact labels
            new_element_positions = data.element_positions_at(frame_idx)  # (3, n_elements)
            new_element_positions = new_element_positions.T  # (n_elements, 3)
            contact_for_frame = data.contact_labels[frame_idx].astype(bool)
            new_contact_positions = new_element_positions[contact_for_frame]

            # Handle caching
            if cached_frames is not None and cache_frames is not None and cache_frames > 1:
                # Add current frame to cache
                cached_frames.append(frame_idx)
                # Keep only last cache_frames frames
                if len(cached_frames) > cache_frames:
                    cached_frames.pop(0)

                # Accumulate contact points from all cached frames
                all_contact_positions = []
                all_contact_colors = []
                for cached_frame_idx in cached_frames:
                    cached_element_positions = data.element_positions_at(cached_frame_idx)
                    cached_element_positions = cached_element_positions.T
                    cached_contact_for_frame = data.contact_labels[cached_frame_idx].astype(bool)
                    cached_contact_positions = cached_element_positions[cached_contact_for_frame]
                    if cached_contact_positions.shape[0] > 0:
                        all_contact_positions.append(cached_contact_positions)
                        # Add colors for cached points if colors="labels"
                        if isinstance(colors, str) and colors == "labels":
                            cached_colors = np.tile([0.0, 1.0, 0.0], (cached_contact_positions.shape[0], 1))
                            all_contact_colors.append(cached_colors)

                if len(all_contact_positions) > 0:
                    accumulated_positions = np.vstack(all_contact_positions)
                    contact_pointclouds[0].points = o3d.utility.Vector3dVector(accumulated_positions)
                    # Update colors if colors="labels"
                    if isinstance(colors, str) and colors == "labels":
                        accumulated_colors = np.vstack(all_contact_colors)
                        contact_pointclouds[0].colors = o3d.utility.Vector3dVector(accumulated_colors)
                else:
                    accumulated_positions = np.empty((0, 3), dtype=np.float64)
                    contact_pointclouds[0].points = o3d.utility.Vector3dVector(accumulated_positions)
                    # Clear colors if no points
                    if isinstance(colors, str) and colors == "labels":
                        contact_pointclouds[0].colors = o3d.utility.Vector3dVector(np.empty((0, 3), dtype=np.float64))
            else:
                # No caching: just replace with current frame's points
                contact_pointclouds[0].points = o3d.utility.Vector3dVector(new_contact_positions)
                # Update colors if colors="labels"
                if isinstance(colors, str) and colors == "labels":
                    if new_contact_positions.shape[0] > 0:
                        new_colors = np.tile([0.0, 1.0, 0.0], (new_contact_positions.shape[0], 1))
                        contact_pointclouds[0].colors = o3d.utility.Vector3dVector(new_colors)
                    else:
                        contact_pointclouds[0].colors = o3d.utility.Vector3dVector(np.empty((0, 3), dtype=np.float64))

        return contact_pointclouds, update_fn


# Create the namespace objects
_create_lineset_namespace = _CreateLineset()
_create_contact_pointcloud_namespace = _CreateContactPointCloud()


def create_lineset(
    data: SimulationData,
    time_frame: int = 0,
    colors: str | NDArray[np.float64] | None = None,
) -> list[o3d.geometry.LineSet]:
    """
    Create Open3D LineSets from SimulationData.
    
    This is a convenience function that returns just the list of LineSets.
    For the update function, use create_lineset.from_simulation_data() which returns (rod_linesets, update_fn).
    """
    rod_linesets, _ = _create_lineset_namespace.from_simulation_data(data, time_frame, colors)
    return rod_linesets


def create_contact_pointcloud(
    data: SimulationData,
    time_frame: int = 0,
    colors: str | NDArray[np.float64] | None = None,
) -> list[o3d.geometry.PointCloud]:
    """
    Create Open3D PointClouds for contact visualization from SimulationData.

    This is a convenience function that returns just the list of PointClouds.
    For the update function, use create_contact_pointcloud.from_simulation_data()
    which returns (contact_pointclouds, update_fn).
    """
    contact_pointclouds, _ = _create_contact_pointcloud_namespace.from_simulation_data(
        data, time_frame, colors
    )
    return contact_pointclouds


# Also expose the namespace methods for advanced usage
create_lineset.from_simulation_data = _create_lineset_namespace.from_simulation_data
create_contact_pointcloud.from_simulation_data = (
    _create_contact_pointcloud_namespace.from_simulation_data
)
