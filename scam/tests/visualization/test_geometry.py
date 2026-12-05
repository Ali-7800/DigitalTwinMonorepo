"""Tests for contact PointCloud visualization helpers."""

import pytest
import numpy as np

# Skip all tests if open3d is not available
open3d = pytest.importorskip("open3d", reason="open3d is required for visualization tests")
import open3d as o3d

from rodscam.visualization.geometry import create_contact_pointcloud
from rodscam.data_structure import SimulationData


def _create_simulation_data(T: int, n_elements: int, position_values=None) -> SimulationData:
    """Helper to create SimulationData for testing contact point clouds."""
    n_nodes = n_elements + 1

    if position_values is None:
        position_collection = np.zeros((T, 3, n_nodes), dtype=np.float64)
    else:
        position_collection = np.array(position_values, dtype=np.float64)

    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    return SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )


def test_create_contact_pointcloud_exists_and_can_be_imported():
    """Low-level `create_contact_pointcloud` exists and is callable."""
    assert create_contact_pointcloud is not None
    assert callable(create_contact_pointcloud)

    element_positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    ground_truth = np.array([True, False, True], dtype=np.bool_)
    predictions = np.array([0.8, 0.2, 0.9], dtype=np.float64)

    result = create_contact_pointcloud(element_positions, ground_truth, predictions)
    assert result is not None


def test_create_contact_pointcloud_from_simulation_data_exists_and_can_be_imported():
    """`create_contact_pointcloud.from_simulation_data` exists and is callable."""
    import rodscam.visualization.open3d as rodvis

    assert hasattr(rodvis, "create_contact_pointcloud")
    assert hasattr(rodvis.create_contact_pointcloud, "from_simulation_data")
    assert callable(rodvis.create_contact_pointcloud.from_simulation_data)

    T, n_elements = 3, 3
    position_collection = [
        [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        [[2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0]],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)

    result = rodvis.create_contact_pointcloud.from_simulation_data(data)
    assert result is not None
    result2 = rodvis.create_contact_pointcloud.from_simulation_data(data, time_frame=1)
    assert result2 is not None
    result3 = rodvis.create_contact_pointcloud.from_simulation_data(data, colors="labels")
    assert result3 is not None


def test_create_contact_pointcloud_from_simulation_data_returns_tuple_with_updater():
    """`create_contact_pointcloud.from_simulation_data` returns (list[PointCloud], update_fn)."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        [[2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0]],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)

    result = rodvis.create_contact_pointcloud.from_simulation_data(data)
    assert isinstance(result, tuple)
    assert len(result) == 2
    contact_pointclouds, update_fn = result
    assert isinstance(contact_pointclouds, list)
    assert len(contact_pointclouds) > 0
    for pc in contact_pointclouds:
        assert isinstance(pc, o3d.geometry.PointCloud)
    assert callable(update_fn)
    update_fn(0)
    update_fn(1)


def test_create_contact_pointcloud_from_simulation_data_creates_correct_positions():
    """PointCloud points should match element midpoints from SimulationData."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 2, 3
    # Node positions along x, y=z=0
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set all contact labels to True so all element positions are shown
    data.contact_labels[0] = np.array([True, True, True], dtype=np.bool_)

    contact_pcs, _ = rodvis.create_contact_pointcloud.from_simulation_data(data, time_frame=0)
    pc0 = contact_pcs[0]
    points0 = np.asarray(pc0.points)
    assert points0.shape == (n_elements, 3)
    expected0 = np.array(
        [
            [0.5, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.5, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_almost_equal(points0, expected0)


def test_create_contact_pointcloud_with_colors_labels_filters_by_contact_labels():
    """When colors='labels', only points with True in contact_labels are shown."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 1, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels so that only elements 0 and 2 are contacts
    data.contact_labels[0] = np.array([True, False, True], dtype=np.bool_)

    contact_pcs, _ = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, colors="labels"
    )
    pc = contact_pcs[0]
    points = np.asarray(pc.points)
    # Only 2 contact elements should be present
    assert points.shape == (2, 3)
    expected = np.array([[0.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float64)
    np.testing.assert_array_almost_equal(points, expected)


def test_update_fn_validates_frame_idx():
    """`update_fn` validates frame_idx. Should raise `IndexError` if `frame_idx` is out of bounds."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        [[2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0]],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)

    _, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(data)

    # Test negative frame_idx
    with pytest.raises(IndexError, match="frame_idx -1 is out of bounds"):
        update_fn(-1)

    # Test frame_idx >= T
    with pytest.raises(IndexError, match="frame_idx 3 is out of bounds"):
        update_fn(3)

    # Test frame_idx == T (boundary case)
    with pytest.raises(IndexError, match="frame_idx 3 is out of bounds"):
        update_fn(T)

    # Test valid frame indices should not raise
    update_fn(0)  # Should not raise
    update_fn(1)  # Should not raise
    update_fn(2)  # Should not raise
    update_fn(T - 1)  # Should not raise (last valid frame)


def test_create_contact_pointcloud_handles_empty_contacts_gracefully():
    """`create_contact_pointcloud.from_simulation_data()` handles empty contacts gracefully."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 2, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set all contact labels to False (no contacts)
    data.contact_labels[0] = np.array([False, False, False], dtype=np.bool_)
    data.contact_labels[1] = np.array([False, False, False], dtype=np.bool_)

    # Should not raise an error, should return PointCloud with zero points
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0
    )
    pc = contact_pcs[0]
    points = np.asarray(pc.points)
    assert points.shape == (0, 3), "PointCloud should have zero points when no contacts exist"

    # Update to another frame with no contacts - should not raise
    update_fn(1)
    points_after_update = np.asarray(pc.points)
    assert (
        points_after_update.shape == (0, 3)
    ), "PointCloud should still have zero points after updating to frame with no contacts"


def test_create_contact_pointcloud_accepts_cache_frames_parameter():
    """Test: `create_contact_pointcloud.from_simulation_data()` accepts optional `cache_frames` parameter."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: frame 0 has contacts at elements 0,1; frame 1 at element 1; frame 2 at element 2
    data.contact_labels[0] = np.array([True, True, False], dtype=np.bool_)
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)

    # Test 1: When cache_frames is not provided (None), should work as before
    contact_pcs1, update_fn1 = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0
    )
    pc1 = contact_pcs1[0]
    points_frame0 = np.asarray(pc1.points)
    assert points_frame0.shape[0] == 2, "Frame 0 should have 2 contact points"

    # Update to frame 1 - should replace points (not accumulate)
    update_fn1(1)
    points_frame1 = np.asarray(pc1.points)
    assert points_frame1.shape[0] == 1, "Frame 1 should have 1 contact point (replaced, not accumulated)"
    # Verify it's the correct point from frame 1
    expected_frame1_positions = data.element_positions_at(1).T[data.contact_labels[1]]
    np.testing.assert_array_almost_equal(
        points_frame1, expected_frame1_positions, decimal=10
    )

    # Test 2: When cache_frames=None explicitly, should behave same as not providing it
    contact_pcs2, update_fn2 = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=None
    )
    pc2 = contact_pcs2[0]
    points_frame0_explicit = np.asarray(pc2.points)
    assert points_frame0_explicit.shape[0] == 2, "Frame 0 should have 2 contact points"

    # Update to frame 1 - should replace points
    update_fn2(1)
    points_frame1_explicit = np.asarray(pc2.points)
    assert points_frame1_explicit.shape[0] == 1, "Frame 1 should have 1 contact point (replaced, not accumulated)"
    np.testing.assert_array_almost_equal(
        points_frame1_explicit, expected_frame1_positions, decimal=10
    )


def test_create_contact_pointcloud_with_cache_frames_1_shows_only_current_frame():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=1` shows only current frame."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: frame 0 has contacts at elements 0,1; frame 1 at element 1; frame 2 at element 2
    data.contact_labels[0] = np.array([True, True, False], dtype=np.bool_)
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)

    # Create with cache_frames=1
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=1
    )
    pc = contact_pcs[0]
    
    # Initial frame 0 should have 2 contact points
    points_frame0 = np.asarray(pc.points)
    assert points_frame0.shape[0] == 2, "Frame 0 should have 2 contact points"
    expected_frame0_positions = data.element_positions_at(0).T[data.contact_labels[0]]
    np.testing.assert_array_almost_equal(
        points_frame0, expected_frame0_positions, decimal=10
    )

    # Update to frame 1 - should contain only frame 1's points (not accumulated with frame 0)
    update_fn(1)
    points_frame1 = np.asarray(pc.points)
    assert points_frame1.shape[0] == 1, "Frame 1 should have 1 contact point (not accumulated with frame 0)"
    expected_frame1_positions = data.element_positions_at(1).T[data.contact_labels[1]]
    np.testing.assert_array_almost_equal(
        points_frame1, expected_frame1_positions, decimal=10
    )

    # Update to frame 2 - should contain only frame 2's points (not accumulated with frame 1)
    update_fn(2)
    points_frame2 = np.asarray(pc.points)
    assert points_frame2.shape[0] == 1, "Frame 2 should have 1 contact point (not accumulated with frame 1)"
    expected_frame2_positions = data.element_positions_at(2).T[data.contact_labels[2]]
    np.testing.assert_array_almost_equal(
        points_frame2, expected_frame2_positions, decimal=10
    )


def test_create_contact_pointcloud_with_cache_frames_3_accumulates_contact_points():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=3` accumulates contact points."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 4, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [30.0, 31.0, 32.0, 33.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: each frame has contacts at different elements
    data.contact_labels[0] = np.array([True, False, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)  # 1 contact
    data.contact_labels[3] = np.array([True, True, False], dtype=np.bool_)  # 2 contacts

    # Create with cache_frames=3
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=3
    )
    pc = contact_pcs[0]

    # Initial frame 0 should have 1 contact point
    points_frame0 = np.asarray(pc.points)
    assert points_frame0.shape[0] == 1, "Frame 0 should have 1 contact point"
    expected_frame0_positions = data.element_positions_at(0).T[data.contact_labels[0]]
    np.testing.assert_array_almost_equal(
        points_frame0, expected_frame0_positions, decimal=10
    )

    # Update to frame 1 - should accumulate: frame 0 + frame 1 = 2 points
    update_fn(1)
    points_frame1 = np.asarray(pc.points)
    assert points_frame1.shape[0] == 2, "After frame 1, should have 2 points (frame 0 + frame 1)"
    expected_frame1_positions = np.vstack([
        data.element_positions_at(0).T[data.contact_labels[0]],
        data.element_positions_at(1).T[data.contact_labels[1]],
    ])
    np.testing.assert_array_almost_equal(
        points_frame1, expected_frame1_positions, decimal=10
    )

    # Update to frame 2 - should accumulate: frame 0 + frame 1 + frame 2 = 3 points
    update_fn(2)
    points_frame2 = np.asarray(pc.points)
    assert points_frame2.shape[0] == 3, "After frame 2, should have 3 points (frames 0, 1, 2)"
    expected_frame2_positions = np.vstack([
        data.element_positions_at(0).T[data.contact_labels[0]],
        data.element_positions_at(1).T[data.contact_labels[1]],
        data.element_positions_at(2).T[data.contact_labels[2]],
    ])
    np.testing.assert_array_almost_equal(
        points_frame2, expected_frame2_positions, decimal=10
    )


def test_create_contact_pointcloud_with_cache_frames_3_maintains_only_last_n_frames():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=3` maintains only last N frames."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 4, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [30.0, 31.0, 32.0, 33.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: each frame has contacts at different elements
    data.contact_labels[0] = np.array([True, False, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)  # 1 contact
    data.contact_labels[3] = np.array([True, True, False], dtype=np.bool_)  # 2 contacts

    # Create with cache_frames=3
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=3
    )
    pc = contact_pcs[0]

    # Update through frames 0, 1, 2, 3
    update_fn(0)  # Frame 0: 1 point
    update_fn(1)  # Frames 0, 1: 2 points
    update_fn(2)  # Frames 0, 1, 2: 3 points
    update_fn(3)  # Frames 1, 2, 3: 3 points (frame 0 removed)

    # After updating to frame 3, should contain only frames 1, 2, 3 (frame 0 removed)
    points_after_frame3 = np.asarray(pc.points)
    assert points_after_frame3.shape[0] == 4, "After frame 3, should have 4 points (1+1+2 from frames 1,2,3)"
    
    # Verify it contains points from frames 1, 2, 3 (not frame 0)
    expected_positions = np.vstack([
        data.element_positions_at(1).T[data.contact_labels[1]],
        data.element_positions_at(2).T[data.contact_labels[2]],
        data.element_positions_at(3).T[data.contact_labels[3]],
    ])
    np.testing.assert_array_almost_equal(
        points_after_frame3, expected_positions, decimal=10
    )

    # Verify frame 0's point is NOT in the result
    frame0_positions = data.element_positions_at(0).T[data.contact_labels[0]]
    for point in points_after_frame3:
        # Check that no point matches frame 0's position
        distances = np.linalg.norm(point - frame0_positions, axis=1)
        assert np.all(distances > 1e-6), "Frame 0's point should not be in the cached points"


def test_create_contact_pointcloud_with_cache_frames_3_handles_frame_wraparound():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=3` handles frame wraparound."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 4, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [30.0, 31.0, 32.0, 33.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: each frame has contacts at different elements
    data.contact_labels[0] = np.array([True, False, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)  # 1 contact
    data.contact_labels[3] = np.array([True, True, False], dtype=np.bool_)  # 2 contacts

    # Create with cache_frames=3, starting at frame 0
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=3
    )
    pc = contact_pcs[0]

    # Test wraparound: T-1, 0, 1 (frame 3, 0, 1)
    # Start at frame 0 (already set)
    update_fn(T - 1)  # Frame 3: should have frame 3 only (wraparound, cache resets or maintains)
    points_after_T_minus_1 = np.asarray(pc.points)
    
    # After jumping to T-1, cache should contain frame T-1
    # The behavior could be: either reset cache to just T-1, or maintain order
    # Based on the test description, it should "maintain correct order and limit"
    # So if we go from 0 to T-1, the cache should have [0, T-1] (2 frames)
    # But wait, the test says "wrap around (e.g., T-1, 0, 1)" - this suggests
    # we're calling update_fn in sequence: T-1, then 0, then 1
    
    # Let's test the sequence: T-1, 0, 1
    update_fn(T - 1)  # Frame 3
    update_fn(0)      # Frame 0
    update_fn(1)      # Frame 1
    
    # After this sequence, cache should contain frames T-1, 0, 1 (last 3 frames in order)
    points_after_wraparound = np.asarray(pc.points)
    assert points_after_wraparound.shape[0] == 4, "After wraparound sequence, should have 4 points (1+1+2 from frames 3,0,1)"
    
    # Verify it contains points from frames T-1, 0, 1 in order
    expected_positions = np.vstack([
        data.element_positions_at(T - 1).T[data.contact_labels[T - 1]],
        data.element_positions_at(0).T[data.contact_labels[0]],
        data.element_positions_at(1).T[data.contact_labels[1]],
    ])
    np.testing.assert_array_almost_equal(
        points_after_wraparound, expected_positions, decimal=10
    )
    
    # Verify cache maintains limit: if we add one more frame, oldest should be removed
    update_fn(2)  # Frame 2
    points_after_frame2 = np.asarray(pc.points)
    # Cache should now contain frames 0, 1, 2 (T-1 removed, maintaining last 3)
    expected_positions_after_frame2 = np.vstack([
        data.element_positions_at(0).T[data.contact_labels[0]],
        data.element_positions_at(1).T[data.contact_labels[1]],
        data.element_positions_at(2).T[data.contact_labels[2]],
    ])
    np.testing.assert_array_almost_equal(
        points_after_frame2, expected_positions_after_frame2, decimal=10
    )


def test_create_contact_pointcloud_with_cache_frames_0_behaves_same_as_none():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=0` behaves same as `cache_frames=None`."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: frame 0 has contacts at elements 0,1; frame 1 at element 1; frame 2 at element 2
    data.contact_labels[0] = np.array([True, True, False], dtype=np.bool_)
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)

    # Test with cache_frames=0
    contact_pcs0, update_fn0 = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=0
    )
    pc0 = contact_pcs0[0]

    # Test with cache_frames=None
    contact_pcs_none, update_fn_none = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=None
    )
    pc_none = contact_pcs_none[0]

    # Both should have same initial points
    points0_initial = np.asarray(pc0.points)
    points_none_initial = np.asarray(pc_none.points)
    np.testing.assert_array_almost_equal(
        points0_initial, points_none_initial, decimal=10,
        err_msg="cache_frames=0 and cache_frames=None should have same initial points"
    )

    # Update both to frame 1 - should both replace points (not accumulate)
    update_fn0(1)
    update_fn_none(1)
    points0_frame1 = np.asarray(pc0.points)
    points_none_frame1 = np.asarray(pc_none.points)
    assert points0_frame1.shape[0] == 1, "cache_frames=0: Frame 1 should have 1 contact point (replaced, not accumulated)"
    assert points_none_frame1.shape[0] == 1, "cache_frames=None: Frame 1 should have 1 contact point (replaced, not accumulated)"
    np.testing.assert_array_almost_equal(
        points0_frame1, points_none_frame1, decimal=10,
        err_msg="cache_frames=0 and cache_frames=None should have same points after update"
    )

    # Update both to frame 2 - should both replace points
    update_fn0(2)
    update_fn_none(2)
    points0_frame2 = np.asarray(pc0.points)
    points_none_frame2 = np.asarray(pc_none.points)
    assert points0_frame2.shape[0] == 1, "cache_frames=0: Frame 2 should have 1 contact point (replaced, not accumulated)"
    assert points_none_frame2.shape[0] == 1, "cache_frames=None: Frame 2 should have 1 contact point (replaced, not accumulated)"
    np.testing.assert_array_almost_equal(
        points0_frame2, points_none_frame2, decimal=10,
        err_msg="cache_frames=0 and cache_frames=None should have same points after second update"
    )


def test_create_contact_pointcloud_with_cache_frames_handles_varying_contacts_per_frame():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames` handles varying number of contacts per frame."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: frame 0 has 2 contacts, frame 1 has 0 contacts, frame 2 has 3 contacts
    data.contact_labels[0] = np.array([True, True, False], dtype=np.bool_)  # 2 contacts
    data.contact_labels[1] = np.array([False, False, False], dtype=np.bool_)  # 0 contacts
    data.contact_labels[2] = np.array([True, True, True], dtype=np.bool_)  # 3 contacts

    # Create with cache_frames=2
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=2
    )
    pc = contact_pcs[0]

    # Update through all frames: 0, 1, 2
    update_fn(0)  # Frame 0: 2 contacts
    update_fn(1)  # Frames 0, 1: 2 contacts (frame 1 has 0 contacts, so still 2 total)
    update_fn(2)  # Frames 1, 2: 3 contacts (frame 0 removed, frame 1 has 0, frame 2 has 3)

    # After updating through all frames with cache_frames=2, should contain contacts from last 2 frames with contacts
    # Last 2 frames are 1 and 2, but frame 1 has 0 contacts, so effectively just frame 2
    # Actually, the cache maintains frames 1 and 2 (last 2 frames), so it should have contacts from frame 2 only
    points_after_all = np.asarray(pc.points)
    assert points_after_all.shape[0] == 3, "After all frames, should have 3 contacts from frame 2 (frame 1 has 0 contacts)"
    
    # Verify it contains points from frame 2 (last frame with contacts)
    expected_positions = data.element_positions_at(2).T[data.contact_labels[2]]
    np.testing.assert_array_almost_equal(
        points_after_all, expected_positions, decimal=10,
        err_msg="Should contain contacts from frame 2 (last frame with contacts)"
    )

    # Verify frame 0's points are NOT in the result (removed because cache_frames=2)
    frame0_positions = data.element_positions_at(0).T[data.contact_labels[0]]
    for point in points_after_all:
        distances = np.linalg.norm(point - frame0_positions, axis=1)
        assert np.all(distances > 1e-6), "Frame 0's points should not be in the cached points"


def test_create_contact_pointcloud_with_cache_frames_validates_parameter():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames` validates parameter."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 2, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    data.contact_labels[0] = np.array([True, False, False], dtype=np.bool_)
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)

    # Test with negative cache_frames - should raise ValueError
    with pytest.raises(ValueError, match="cache_frames must be non-negative"):
        rodvis.create_contact_pointcloud.from_simulation_data(
            data, time_frame=0, cache_frames=-1
        )

    # Test with another negative value
    with pytest.raises(ValueError, match="cache_frames must be non-negative"):
        rodvis.create_contact_pointcloud.from_simulation_data(
            data, time_frame=0, cache_frames=-5
        )

    # Valid values should not raise
    rodvis.create_contact_pointcloud.from_simulation_data(data, time_frame=0, cache_frames=0)
    rodvis.create_contact_pointcloud.from_simulation_data(data, time_frame=0, cache_frames=1)
    rodvis.create_contact_pointcloud.from_simulation_data(data, time_frame=0, cache_frames=10)
    rodvis.create_contact_pointcloud.from_simulation_data(data, time_frame=0, cache_frames=None)


def test_create_contact_pointcloud_with_cache_frames_works_with_colors_labels():
    """Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames` works correctly with `colors="labels"`."""
    import rodscam.visualization.open3d as rodvis

    T, n_elements = 3, 3
    position_collection = [
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [10.0, 11.0, 12.0, 13.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        [
            [20.0, 21.0, 22.0, 23.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    ]
    data = _create_simulation_data(T, n_elements, position_collection)
    # Set contact labels: each frame has contacts at different elements
    data.contact_labels[0] = np.array([True, False, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[1] = np.array([False, True, False], dtype=np.bool_)  # 1 contact
    data.contact_labels[2] = np.array([False, False, True], dtype=np.bool_)  # 1 contact

    # Create with cache_frames=3 and colors="labels"
    contact_pcs, update_fn = rodvis.create_contact_pointcloud.from_simulation_data(
        data, time_frame=0, cache_frames=3, colors="labels"
    )
    pc = contact_pcs[0]

    # Initial frame 0 should have colors
    points_frame0 = np.asarray(pc.points)
    colors_frame0 = np.asarray(pc.colors) if pc.has_colors() else None
    assert points_frame0.shape[0] == 1, "Frame 0 should have 1 contact point"
    assert colors_frame0 is not None, "PointCloud should have colors when colors='labels'"
    assert colors_frame0.shape == (1, 3), "Colors should have shape (1, 3) for 1 point"

    # Update to frame 1 - should accumulate points and colors
    update_fn(1)
    points_frame1 = np.asarray(pc.points)
    colors_frame1 = np.asarray(pc.colors) if pc.has_colors() else None
    assert points_frame1.shape[0] == 2, "After frame 1, should have 2 points (frames 0, 1)"
    assert colors_frame1 is not None, "PointCloud should still have colors"
    assert colors_frame1.shape == (2, 3), "Colors should have shape (2, 3) for 2 points"

    # Update to frame 2 - should accumulate points and colors from all 3 frames
    update_fn(2)
    points_frame2 = np.asarray(pc.points)
    colors_frame2 = np.asarray(pc.colors) if pc.has_colors() else None
    assert points_frame2.shape[0] == 3, "After frame 2, should have 3 points (frames 0, 1, 2)"
    assert colors_frame2 is not None, "PointCloud should still have colors"
    assert colors_frame2.shape == (3, 3), "Colors should have shape (3, 3) for 3 points"

    # Verify that colors are maintained correctly (each point should have a color)
    # Colors for contact points should be consistent (e.g., green for contacts)
    # The exact color values depend on the implementation, but all points should have valid colors
    assert np.all(colors_frame2 >= 0.0) and np.all(colors_frame2 <= 1.0), "Colors should be in [0, 1] range"
