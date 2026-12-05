import pickle
import numpy as np
import pytest
from rodscam.data_structure import SimulationData, peek_time_frames


@pytest.fixture
def mock_simulation_data():
    """Fixture that creates mock data resembling SimulationData structure."""
    T, n_elements = 10, 5
    return [
        {
            "position": np.random.rand(T, 3, n_elements + 1).astype(np.float64),
            "director": np.random.rand(T, 3, 3, n_elements).astype(np.float64),
            "kappa": np.random.rand(T, 3, n_elements - 1).astype(np.float64),
            "sigma": np.random.rand(T, 3, n_elements).astype(np.float64),
            "rest_kappa": np.random.rand(T, 3, n_elements - 1).astype(np.float64),
            "rest_sigma": np.random.rand(T, 3, n_elements).astype(np.float64),
        },
        {
            "contact_positions": np.random.rand(T, 3, n_elements).astype(np.float64),
        },
    ]


def test_from_file_loads_all_data(tmpdir, mock_simulation_data):
    """Test: SimulationData.from_file method loads all data from file."""
    # Create a pickle file
    file_path = tmpdir.join("data.pkl")
    with open(file_path, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    # Test loading all data
    data = SimulationData.from_file(str(file_path))
    T = 10
    assert data.position_collection.shape[0] == T
    assert data.kappa.shape[0] == T
    assert data.contact_labels.shape[0] == T


def test_peek_time_frames(tmpdir, mock_simulation_data):
    """Test: peek_time_frames function briefly loads data, checks the length, and closes the file without creating entire SimulationData."""
    # Create a pickle file
    file_path = tmpdir.join("data.pkl")
    with open(file_path, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    # Peek at the file to get number of time frames and elements
    T, n_elements = peek_time_frames(str(file_path))

    # Should return the number of time frames (10 from the fixture)
    assert T == 10, f"Expected 10 time frames, got {T}"

    # Should return the number of elements (5 from the fixture, but kappa has n_elements-1)
    # kappa shape is (T, 3, n_elements-1), so n_elements = 5
    expected_n_elements = 5
    assert n_elements == expected_n_elements, (
        f"Expected {expected_n_elements} elements, got {n_elements}"
    )

    # Verify they are integers
    assert isinstance(T, (int, np.integer)), f"Expected integer for T, got {type(T)}"
    assert isinstance(n_elements, (int, np.integer)), (
        f"Expected integer for n_elements, got {type(n_elements)}"
    )


def test_simulation_data_roi_returns_bounding_box():
    """Test: SimulationData.roi method, returning bounding box based on the position_collection."""
    # Create deterministic position data
    # Shape: (T, 3, n_elements+1) = (3, 3, 4)
    # Use known values to verify bounding box calculation
    T, n_elements = 3, 3
    position_collection = np.array(
        [
            [
                [0.0, 1.0, 2.0],
                [3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0],
            ],  # t=0
            [
                [-1.0, 0.0, 1.0],
                [2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0],
                [8.0, 9.0, 10.0],
            ],  # t=1
            [
                [-2.0, -1.0, 0.0],
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
            ],  # t=2
        ],
        dtype=np.float64,
    )

    # Create other required arrays with matching shapes
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    # Create SimulationData instance
    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Call roi method
    min_bound, max_bound = data.roi()

    # Verify return types and shapes
    assert isinstance(min_bound, np.ndarray), "min_bound should be a numpy array"
    assert isinstance(max_bound, np.ndarray), "max_bound should be a numpy array"
    assert min_bound.shape == (3,), (
        f"min_bound should have shape (3,), got {min_bound.shape}"
    )
    assert max_bound.shape == (3,), (
        f"max_bound should have shape (3,), got {max_bound.shape}"
    )

    # Verify values: min should be [-2.0, -1.0, 0.0], max should be [9.0, 10.0, 11.0]
    expected_min = np.array([-2.0, -1.0, 0.0], dtype=np.float64)
    expected_max = np.array([9.0, 10.0, 11.0], dtype=np.float64)

    np.testing.assert_array_almost_equal(
        min_bound, expected_min, err_msg="min_bound does not match expected values"
    )
    np.testing.assert_array_almost_equal(
        max_bound, expected_max, err_msg="max_bound does not match expected values"
    )


def test_simulation_data_element_positions_at():
    """Test: SimulationData should have method `element_positions_at` that returns the positions of the elements at the given time frame. Element positions are the midpoints of the nodes."""
    # Create deterministic position data
    # Shape: (T, 3, n_elements+1) = (3, 3, 4)
    # Use known values to verify element position calculation
    T, n_elements = 3, 3
    # Structure: (T, 3, n_elements+1) where 3 is spatial dimensions (x, y, z)
    # For t=0: nodes are [0,1,2], [3,4,5], [6,7,8], [9,10,11]
    position_collection = np.array(
        [
            [
                [0.0, 3.0, 6.0, 9.0],  # x-coordinates of 4 nodes at t=0
                [1.0, 4.0, 7.0, 10.0],  # y-coordinates of 4 nodes at t=0
                [2.0, 5.0, 8.0, 11.0],
            ],  # z-coordinates of 4 nodes at t=0
            [
                [-1.0, 2.0, 5.0, 8.0],  # x-coordinates of 4 nodes at t=1
                [0.0, 3.0, 6.0, 9.0],  # y-coordinates of 4 nodes at t=1
                [1.0, 4.0, 7.0, 10.0],
            ],  # z-coordinates of 4 nodes at t=1
            [
                [-2.0, 1.0, 4.0, 7.0],  # x-coordinates of 4 nodes at t=2
                [-1.0, 2.0, 5.0, 8.0],  # y-coordinates of 4 nodes at t=2
                [0.0, 3.0, 6.0, 9.0],
            ],  # z-coordinates of 4 nodes at t=2
        ],
        dtype=np.float64,
    )

    # Create other required arrays with matching shapes
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    # Create SimulationData instance
    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Test element_positions_at for time frame 0
    # Nodes at t=0: [0,1,2], [3,4,5], [6,7,8], [9,10,11]
    # Element 0: midpoint of node 0 and node 1 = [1.5, 2.5, 3.5]
    # Element 1: midpoint of node 1 and node 2 = [4.5, 5.5, 6.5]
    # Element 2: midpoint of node 2 and node 3 = [7.5, 8.5, 9.5]
    element_positions = data.element_positions_at(0)

    # Verify return type and shape
    assert isinstance(element_positions, np.ndarray), (
        "element_positions should be a numpy array"
    )
    assert element_positions.shape == (3, n_elements), (
        f"element_positions should have shape (3, {n_elements}), got {element_positions.shape}"
    )

    # Verify values
    # The implementation returns shape (3, n_elements), so we need to transpose the expected values
    expected_positions = np.array(
        [
            [1.5, 4.5, 7.5],  # x-coordinates: midpoint of [0,3,6,9] and [1,4,7,10]
            [2.5, 5.5, 8.5],  # y-coordinates: midpoint of [1,4,7,10] and [2,5,8,11]
            [
                3.5,
                6.5,
                9.5,
            ],  # z-coordinates: midpoint of [2,5,8,11] and [3,6,9,12] (but last is 11)
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_almost_equal(
        element_positions,
        expected_positions,
        err_msg="element_positions at t=0 do not match expected values",
    )

    # Test element_positions_at for time frame 1
    # Nodes at t=1: [-1,0,1], [2,3,4], [5,6,7], [8,9,10]
    # Element 0: midpoint of node 0 and node 1 = [0.5, 1.5, 2.5]
    # Element 1: midpoint of node 1 and node 2 = [3.5, 4.5, 5.5]
    # Element 2: midpoint of node 2 and node 3 = [6.5, 7.5, 8.5]
    element_positions_t1 = data.element_positions_at(1)

    expected_positions_t1 = np.array(
        [
            [0.5, 3.5, 6.5],  # x-coordinates
            [1.5, 4.5, 7.5],  # y-coordinates
            [2.5, 5.5, 8.5],  # z-coordinates
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_almost_equal(
        element_positions_t1,
        expected_positions_t1,
        err_msg="element_positions at t=1 do not match expected values",
    )


def test_simulation_data_rotate_method_exists_and_callable():
    """Test: SimulationData class has a method `.rotate(angle, axis)` that exists and is callable."""
    T, n_elements = 3, 3
    position_collection = np.zeros((T, 3, n_elements + 1), dtype=np.float64)
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Test that rotate method exists
    assert hasattr(data, "rotate"), "SimulationData should have a 'rotate' method"
    assert callable(data.rotate), "rotate should be callable"

    # Test that it accepts angle and axis parameters
    angle = 0.0  # radians
    axis = np.array([0.0, 0.0, 1.0])  # z-axis

    # Should not raise an error when called (even if implementation is minimal)
    data.rotate(angle, axis)


def test_simulation_data_rotate_rotates_position_collection():
    """Test: `.rotate(angle, axis)` rotates `position_collection` correctly."""
    T, n_elements = 2, 2
    # Create position data with a known point at [1, 0, 0] at t=0, node 0
    position_collection = np.array(
        [
            [
                [1.0, 2.0, 3.0],  # x-coordinates: node 0 at x=1, node 1 at x=2, node 2 at x=3
                [0.0, 0.0, 0.0],  # y-coordinates: all zeros
                [0.0, 0.0, 0.0],  # z-coordinates: all zeros
            ],
            [
                [1.0, 2.0, 3.0],  # Same for t=1
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
        ],
        dtype=np.float64,
    )

    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Store original positions for comparison
    original_positions = data.position_collection.copy()

    # Rotate 90 degrees (π/2 radians) around z-axis
    angle = np.pi / 2.0
    axis = np.array([0.0, 0.0, 1.0])  # z-axis

    data.rotate(angle, axis)

    # After 90° rotation around z-axis:
    # [1, 0, 0] should become [0, 1, 0]
    # [2, 0, 0] should become [0, 2, 0]
    # [3, 0, 0] should become [0, 3, 0]
    expected_positions = np.array(
        [
            [
                [0.0, 0.0, 0.0],  # x-coordinates: all zeros after rotation
                [1.0, 2.0, 3.0],  # y-coordinates: original x values
                [0.0, 0.0, 0.0],  # z-coordinates: unchanged
            ],
            [
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0],
                [0.0, 0.0, 0.0],
            ],
        ],
        dtype=np.float64,
    )

    # Verify all positions are rotated
    np.testing.assert_array_almost_equal(
        data.position_collection,
        expected_positions,
        decimal=10,
        err_msg="position_collection was not rotated correctly",
    )

    # Verify original was modified (in-place)
    assert not np.array_equal(
        data.position_collection, original_positions
    ), "position_collection should be modified in-place"


def test_simulation_data_rotate_rotates_vector_quantities():
    """Test: `.rotate(angle, axis)` rotates vector quantities correctly."""
    T, n_elements = 2, 3
    # Create position data
    position_collection = np.zeros((T, 3, n_elements + 1), dtype=np.float64)

    # Create vector quantities with known values along x-axis
    # kappa: (T, 3, n_elements-1)
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    kappa[:, 0, :] = 1.0  # x-component is 1.0

    # sigma: (T, 3, n_elements)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    sigma[:, 0, :] = 2.0  # x-component is 2.0

    # rest_kappa: (T, 3, n_elements-1)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_kappa[:, 0, :] = 3.0  # x-component is 3.0

    # rest_sigma: (T, 3, n_elements)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_sigma[:, 0, :] = 4.0  # x-component is 4.0

    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Store original values
    original_kappa = data.kappa.copy()
    original_sigma = data.sigma.copy()
    original_rest_kappa = data.rest_kappa.copy()
    original_rest_sigma = data.rest_sigma.copy()

    # Rotate 90 degrees (π/2 radians) around z-axis
    angle = np.pi / 2.0
    axis = np.array([0.0, 0.0, 1.0])  # z-axis

    data.rotate(angle, axis)

    # After 90° rotation around z-axis, x-component should become y-component
    # [1, 0, 0] -> [0, 1, 0]
    # [2, 0, 0] -> [0, 2, 0]
    # [3, 0, 0] -> [0, 3, 0]
    # [4, 0, 0] -> [0, 4, 0]

    # Verify kappa is rotated
    expected_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    expected_kappa[:, 1, :] = 1.0  # y-component should be 1.0 (was x)
    np.testing.assert_array_almost_equal(
        data.kappa, expected_kappa, decimal=10, err_msg="kappa was not rotated correctly"
    )

    # Verify sigma is rotated
    expected_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    expected_sigma[:, 1, :] = 2.0  # y-component should be 2.0 (was x)
    np.testing.assert_array_almost_equal(
        data.sigma, expected_sigma, decimal=10, err_msg="sigma was not rotated correctly"
    )

    # Verify rest_kappa is rotated
    expected_rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    expected_rest_kappa[:, 1, :] = 3.0  # y-component should be 3.0 (was x)
    np.testing.assert_array_almost_equal(
        data.rest_kappa,
        expected_rest_kappa,
        decimal=10,
        err_msg="rest_kappa was not rotated correctly",
    )

    # Verify rest_sigma is rotated
    expected_rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    expected_rest_sigma[:, 1, :] = 4.0  # y-component should be 4.0 (was x)
    np.testing.assert_array_almost_equal(
        data.rest_sigma,
        expected_rest_sigma,
        decimal=10,
        err_msg="rest_sigma was not rotated correctly",
    )

    # Verify velocity_collection is rotated (if present)
    if data.velocity_collection is not None:
        # velocity_collection is computed in __post_init__ from position_collection
        # Since position_collection is all zeros, velocity_collection should also be zeros
        # But we should verify it exists and has correct shape
        assert data.velocity_collection.shape == (
            T - 1,
            3,
            n_elements + 1,
        ), "velocity_collection should have shape (T-1, 3, n_elements+1)"

    # Verify original values were modified (in-place)
    assert not np.array_equal(data.kappa, original_kappa), "kappa should be modified"
    assert not np.array_equal(data.sigma, original_sigma), "sigma should be modified"
    assert not np.array_equal(
        data.rest_kappa, original_rest_kappa
    ), "rest_kappa should be modified"
    assert not np.array_equal(
        data.rest_sigma, original_rest_sigma
    ), "rest_sigma should be modified"


def test_simulation_data_rotate_does_not_modify_contact_labels():
    """Test: `.rotate(angle, axis)` does not modify `contact_labels`."""
    T, n_elements = 2, 3
    position_collection = np.zeros((T, 3, n_elements + 1), dtype=np.float64)
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)

    # Create contact_labels with specific pattern
    contact_labels = np.array(
        [[True, False, True], [False, True, False]], dtype=np.bool_
    )

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Store original contact_labels
    original_contact_labels = data.contact_labels.copy()

    # Rotate by any angle and axis
    angle = np.pi / 2.0
    axis = np.array([0.0, 0.0, 1.0])  # z-axis

    data.rotate(angle, axis)

    # Verify contact_labels are unchanged
    np.testing.assert_array_equal(
        data.contact_labels,
        original_contact_labels,
        err_msg="contact_labels should not be modified by rotation",
    )

    # Verify the specific values are still correct
    expected_labels = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
    np.testing.assert_array_equal(
        data.contact_labels,
        expected_labels,
        err_msg="contact_labels should maintain their original boolean values",
    )


def test_simulation_data_rotate_modifies_data_in_place():
    """Test: `.rotate(angle, axis)` modifies data in-place."""
    T, n_elements = 2, 3
    position_collection = np.array(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            [
                [1.0, 2.0, 3.0, 4.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        ],
        dtype=np.float64,
    )
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Store references to the original arrays
    original_position_id = id(data.position_collection)
    original_kappa_id = id(data.kappa)
    original_sigma_id = id(data.sigma)

    # Store copies of the original data for comparison
    original_position_copy = data.position_collection.copy()
    original_kappa_copy = data.kappa.copy()
    original_sigma_copy = data.sigma.copy()

    # Rotate the data
    angle = np.pi / 2.0
    axis = np.array([0.0, 0.0, 1.0])
    result = data.rotate(angle, axis)

    # Verify the method returns None (in-place modification, no return value)
    assert result is None, "rotate() should return None (modifies in-place)"

    # Verify the arrays are the same objects (same memory address)
    assert (
        id(data.position_collection) == original_position_id
    ), "position_collection should be modified in-place (same object)"
    assert id(data.kappa) == original_kappa_id, "kappa should be modified in-place (same object)"
    assert id(data.sigma) == original_sigma_id, "sigma should be modified in-place (same object)"

    # Verify the data was actually modified (not just same object but unchanged)
    # position_collection has non-zero values, so it should change
    assert not np.array_equal(
        data.position_collection, original_position_copy
    ), "position_collection should have different values after rotation"

    # Verify that the instance itself is the same (not a new instance)
    # This confirms in-place modification rather than returning a new object
    assert data is not None, "data instance should still exist"


def test_simulation_data_rotate_handles_90_degree_rotation_around_z_axis():
    """Test: `.rotate(angle, axis)` handles 90-degree rotation around z-axis correctly."""
    T, n_elements = 1, 1
    # Create a single point at [1, 0, 0]
    position_collection = np.array(
        [
            [
                [1.0, 0.0],  # x-coordinates: point at x=1, second point at x=0
                [0.0, 0.0],  # y-coordinates: both at y=0
                [0.0, 0.0],  # z-coordinates: both at z=0
            ]
        ],
        dtype=np.float64,
    )

    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Rotate 90 degrees (π/2 radians) around z-axis
    angle = np.pi / 2.0
    axis = np.array([0.0, 0.0, 1.0])  # z-axis

    data.rotate(angle, axis)

    # After 90° rotation around z-axis, [1, 0, 0] should become [0, 1, 0]
    expected_position = np.array(
        [
            [
                [0.0, 0.0],  # x-coordinates: should be 0 (or very close due to floating point)
                [1.0, 0.0],  # y-coordinates: should be 1 (original x value)
                [0.0, 0.0],  # z-coordinates: unchanged
            ]
        ],
        dtype=np.float64,
    )

    # Use decimal=6 for floating point precision (90° rotation should be exact)
    np.testing.assert_array_almost_equal(
        data.position_collection,
        expected_position,
        decimal=6,
        err_msg="90° rotation around z-axis: [1, 0, 0] should become [0, 1, 0]",
    )


def test_simulation_data_rotate_handles_180_degree_rotation():
    """Test: `.rotate(angle, axis)` handles 180-degree rotation correctly."""
    T, n_elements = 1, 1
    # Create a point at [1, 0, 0]
    position_collection = np.array(
        [
            [
                [1.0, 0.0],  # x-coordinates: point at x=1, second point at x=0
                [0.0, 0.0],  # y-coordinates: both at y=0
                [0.0, 0.0],  # z-coordinates: both at z=0
            ]
        ],
        dtype=np.float64,
    )

    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Rotate 180 degrees (π radians) around z-axis
    angle = np.pi
    axis = np.array([0.0, 0.0, 1.0])  # z-axis

    data.rotate(angle, axis)

    # After 180° rotation around z-axis, [1, 0, 0] should become [-1, 0, 0]
    expected_position = np.array(
        [
            [
                [-1.0, 0.0],  # x-coordinates: should be -1 (opposite side)
                [0.0, 0.0],  # y-coordinates: should be 0
                [0.0, 0.0],  # z-coordinates: unchanged
            ]
        ],
        dtype=np.float64,
    )

    # Use decimal=6 for floating point precision
    np.testing.assert_array_almost_equal(
        data.position_collection,
        expected_position,
        decimal=6,
        err_msg="180° rotation around z-axis: [1, 0, 0] should become [-1, 0, 0]",
    )

    # Test with a different axis: rotate [0, 1, 0] 180° around x-axis
    # Should become [0, -1, 0]
    position_collection2 = np.array(
        [
            [
                [0.0, 0.0],
                [1.0, 0.0],  # y-coordinate is 1
                [0.0, 0.0],
            ]
        ],
        dtype=np.float64,
    )

    data2 = SimulationData(
        position_collection=position_collection2,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Rotate 180 degrees around x-axis
    axis_x = np.array([1.0, 0.0, 0.0])  # x-axis
    data2.rotate(angle, axis_x)

    expected_position2 = np.array(
        [
            [
                [0.0, 0.0],
                [-1.0, 0.0],  # y-coordinate should be -1 (opposite)
                [0.0, 0.0],
            ]
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_almost_equal(
        data2.position_collection,
        expected_position2,
        decimal=6,
        err_msg="180° rotation around x-axis: [0, 1, 0] should become [0, -1, 0]",
    )


def test_simulation_data_rotate_handles_zero_angle_rotation():
    """Test: `.rotate(angle, axis)` handles zero angle rotation."""
    T, n_elements = 2, 3
    # Create data with known values
    position_collection = np.array(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
            ],
            [
                [10.0, 20.0, 30.0, 40.0],
                [50.0, 60.0, 70.0, 80.0],
                [90.0, 100.0, 110.0, 120.0],
            ],
        ],
        dtype=np.float64,
    )

    kappa = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        ],
        dtype=np.float64,
    )
    sigma = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [70.0, 80.0, 90.0]],
        ],
        dtype=np.float64,
    )
    rest_kappa = kappa.copy()
    rest_sigma = sigma.copy()
    contact_labels = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Store copies of all data before rotation
    original_position = data.position_collection.copy()
    original_kappa = data.kappa.copy()
    original_sigma = data.sigma.copy()
    original_rest_kappa = data.rest_kappa.copy()
    original_rest_sigma = data.rest_sigma.copy()
    original_contact_labels = data.contact_labels.copy()

    # Rotate by 0 radians (should leave everything unchanged)
    angle = 0.0
    axis = np.array([0.0, 0.0, 1.0])  # Any axis, doesn't matter for zero angle

    data.rotate(angle, axis)

    # Verify all data is unchanged
    np.testing.assert_array_almost_equal(
        data.position_collection,
        original_position,
        decimal=10,
        err_msg="position_collection should be unchanged after 0° rotation",
    )
    np.testing.assert_array_almost_equal(
        data.kappa, original_kappa, decimal=10, err_msg="kappa should be unchanged after 0° rotation"
    )
    np.testing.assert_array_almost_equal(
        data.sigma, original_sigma, decimal=10, err_msg="sigma should be unchanged after 0° rotation"
    )
    np.testing.assert_array_almost_equal(
        data.rest_kappa,
        original_rest_kappa,
        decimal=10,
        err_msg="rest_kappa should be unchanged after 0° rotation",
    )
    np.testing.assert_array_almost_equal(
        data.rest_sigma,
        original_rest_sigma,
        decimal=10,
        err_msg="rest_sigma should be unchanged after 0° rotation",
    )
    np.testing.assert_array_equal(
        data.contact_labels,
        original_contact_labels,
        err_msg="contact_labels should be unchanged after 0° rotation",
    )


def test_simulation_data_rotate_normalizes_axis_vector():
    """Test: `.rotate(angle, axis)` normalizes the axis vector."""
    T, n_elements = 1, 1
    # Create a point at [1, 0, 0]
    position_collection = np.array(
        [
            [
                [1.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ]
        ],
        dtype=np.float64,
    )

    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    # Test with unit axis vector
    data1 = SimulationData(
        position_collection=position_collection.copy(),
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    angle = np.pi / 2.0
    unit_axis = np.array([0.0, 0.0, 1.0])  # Unit vector
    data1.rotate(angle, unit_axis)

    # Test with non-unit axis vector (should be normalized)
    data2 = SimulationData(
        position_collection=position_collection.copy(),
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    non_unit_axis = np.array([0.0, 0.0, 5.0])  # Non-unit vector (5x longer)
    data2.rotate(angle, non_unit_axis)

    # Both should produce the same result
    np.testing.assert_array_almost_equal(
        data1.position_collection,
        data2.position_collection,
        decimal=10,
        err_msg="Non-unit axis vector should produce same result as unit vector after normalization",
    )

    # Test with another non-unit axis
    data3 = SimulationData(
        position_collection=position_collection.copy(),
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    non_unit_axis2 = np.array([0.0, 0.0, 0.5])  # Non-unit vector (0.5x shorter)
    data3.rotate(angle, non_unit_axis2)

    # Should also produce the same result
    np.testing.assert_array_almost_equal(
        data1.position_collection,
        data3.position_collection,
        decimal=10,
        err_msg="Non-unit axis vector (0.5x) should produce same result as unit vector after normalization",
    )


def test_simulation_data_rotate_validates_axis_parameter():
    """Test: `.rotate(angle, axis)` validates axis parameter."""
    T, n_elements = 1, 1
    position_collection = np.zeros((T, 3, n_elements + 1), dtype=np.float64)
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    angle = np.pi / 2.0

    # Test with invalid axis shapes - should raise ValueError
    # 2D vector (wrong shape)
    with pytest.raises(ValueError, match="axis must have shape \\(3,\\), got"):
        data.rotate(angle, np.array([1.0, 0.0]))  # shape (2,)

    # 4D vector (wrong shape)
    with pytest.raises(ValueError, match="axis must have shape \\(3,\\), got"):
        data.rotate(angle, np.array([1.0, 0.0, 0.0, 0.0]))  # shape (4,)

    # 2D array (wrong shape)
    with pytest.raises(ValueError, match="axis must have shape \\(3,\\), got"):
        data.rotate(angle, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))  # shape (2, 3)

    # Empty array (wrong shape)
    with pytest.raises(ValueError, match="axis must have shape \\(3,\\), got"):
        data.rotate(angle, np.array([]))  # shape (0,)

    # Valid 3D vector should not raise
    valid_axis = np.array([0.0, 0.0, 1.0])  # shape (3,)
    data.rotate(angle, valid_axis)  # Should not raise


def test_simulation_data_rotate_handles_multiple_rotations():
    """Test: `.rotate(angle, axis)` handles multiple rotations correctly."""
    T, n_elements = 1, 1
    # Create a point at [1, 0, 0]
    position_collection = np.array(
        [
            [
                [1.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ]
        ],
        dtype=np.float64,
    )

    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    # Test sequential rotations
    data1 = SimulationData(
        position_collection=position_collection.copy(),
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Apply two rotations sequentially: 90° around z, then 90° around y
    angle1 = np.pi / 2.0
    axis1 = np.array([0.0, 0.0, 1.0])  # z-axis
    data1.rotate(angle1, axis1)

    angle2 = np.pi / 2.0
    axis2 = np.array([0.0, 1.0, 0.0])  # y-axis
    data1.rotate(angle2, axis2)

    # Test combined rotation
    # To combine rotations, we need to compute R2 @ R1 (apply R1 first, then R2)
    # Helper function to create rotation matrix
    def rotation_matrix(angle, axis):
        axis = np.asarray(axis, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        K = np.array(
            [
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0],
            ],
            dtype=np.float64,
        )
        return (
            np.eye(3) * cos_a + sin_a * K + (1 - cos_a) * np.outer(axis, axis)
        )

    R1 = rotation_matrix(angle1, axis1)
    R2 = rotation_matrix(angle2, axis2)
    R_combined = R2 @ R1  # Combined rotation matrix

    data2 = SimulationData(
        position_collection=position_collection.copy(),
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Apply combined rotation manually
    data2.position_collection[0] = R_combined @ data2.position_collection[0]
    for t in range(T):
        data2.kappa[t] = R_combined @ data2.kappa[t]
        data2.sigma[t] = R_combined @ data2.sigma[t]
        data2.rest_kappa[t] = R_combined @ data2.rest_kappa[t]
        data2.rest_sigma[t] = R_combined @ data2.rest_sigma[t]

    # Verify both produce the same result
    np.testing.assert_array_almost_equal(
        data1.position_collection,
        data2.position_collection,
        decimal=6,
        err_msg="Sequential rotations should produce same result as combined rotation",
    )


def test_simulation_data_rotate_preserves_vector_magnitudes():
    """Test: `.rotate(angle, axis)` preserves vector magnitudes."""
    T, n_elements = 2, 3
    position_collection = np.zeros((T, 3, n_elements + 1), dtype=np.float64)

    # Create vector quantities with known magnitudes
    # kappa: (T, 3, n_elements-1)
    kappa = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        ],
        dtype=np.float64,
    )

    # sigma: (T, 3, n_elements)
    sigma = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [70.0, 80.0, 90.0]],
        ],
        dtype=np.float64,
    )

    rest_kappa = kappa.copy()
    rest_sigma = sigma.copy()
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    # Compute magnitudes before rotation
    # For kappa: compute magnitude of each vector (across the 3 spatial dimensions)
    kappa_magnitudes_before = np.linalg.norm(data.kappa, axis=1)  # (T, n_elements-1)
    sigma_magnitudes_before = np.linalg.norm(data.sigma, axis=1)  # (T, n_elements)
    rest_kappa_magnitudes_before = np.linalg.norm(data.rest_kappa, axis=1)  # (T, n_elements-1)
    rest_sigma_magnitudes_before = np.linalg.norm(data.rest_sigma, axis=1)  # (T, n_elements)

    # Rotate by arbitrary angle and axis
    angle = np.pi / 3.0  # 60 degrees
    axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)  # Normalized axis
    data.rotate(angle, axis)

    # Compute magnitudes after rotation
    kappa_magnitudes_after = np.linalg.norm(data.kappa, axis=1)
    sigma_magnitudes_after = np.linalg.norm(data.sigma, axis=1)
    rest_kappa_magnitudes_after = np.linalg.norm(data.rest_kappa, axis=1)
    rest_sigma_magnitudes_after = np.linalg.norm(data.rest_sigma, axis=1)

    # Verify magnitudes are preserved
    np.testing.assert_array_almost_equal(
        kappa_magnitudes_before,
        kappa_magnitudes_after,
        decimal=10,
        err_msg="kappa vector magnitudes should be preserved after rotation",
    )
    np.testing.assert_array_almost_equal(
        sigma_magnitudes_before,
        sigma_magnitudes_after,
        decimal=10,
        err_msg="sigma vector magnitudes should be preserved after rotation",
    )
    np.testing.assert_array_almost_equal(
        rest_kappa_magnitudes_before,
        rest_kappa_magnitudes_after,
        decimal=10,
        err_msg="rest_kappa vector magnitudes should be preserved after rotation",
    )
    np.testing.assert_array_almost_equal(
        rest_sigma_magnitudes_before,
        rest_sigma_magnitudes_after,
        decimal=10,
        err_msg="rest_sigma vector magnitudes should be preserved after rotation",
    )

    # Test with velocity_collection if present
    if data.velocity_collection is not None:
        velocity_magnitudes_before = np.linalg.norm(data.velocity_collection, axis=1)
        # Note: velocity_collection is computed in __post_init__, so we need to recompute after rotation
        # Actually, velocity_collection is computed from position_collection, so it will change
        # But the magnitude of each velocity vector should be preserved if we rotate it
        # Let's test with a manually set velocity_collection
        data2 = SimulationData(
            position_collection=position_collection,
            kappa=kappa,
            sigma=sigma,
            rest_kappa=rest_kappa,
            rest_sigma=rest_sigma,
            contact_labels=contact_labels,
        )
        # Manually set velocity_collection
        velocity_collection = np.array(
            [
                [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
            ],
            dtype=np.float64,
        )
        data2.velocity_collection = velocity_collection
        velocity_magnitudes_before2 = np.linalg.norm(data2.velocity_collection, axis=1)
        data2.rotate(angle, axis)
        velocity_magnitudes_after2 = np.linalg.norm(data2.velocity_collection, axis=1)
        np.testing.assert_array_almost_equal(
            velocity_magnitudes_before2,
            velocity_magnitudes_after2,
            decimal=10,
            err_msg="velocity_collection vector magnitudes should be preserved after rotation",
        )


def test_simulation_data_rotate_handles_zero_length_axis():
    """Test: `.rotate(angle, axis)` handles edge case of zero-length axis."""
    T, n_elements = 1, 1
    position_collection = np.zeros((T, 3, n_elements + 1), dtype=np.float64)
    kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    rest_kappa = np.zeros((T, 3, n_elements - 1), dtype=np.float64)
    rest_sigma = np.zeros((T, 3, n_elements), dtype=np.float64)
    contact_labels = np.zeros((T, n_elements), dtype=np.bool_)

    data = SimulationData(
        position_collection=position_collection,
        kappa=kappa,
        sigma=sigma,
        rest_kappa=rest_kappa,
        rest_sigma=rest_sigma,
        contact_labels=contact_labels,
    )

    angle = np.pi / 2.0

    # Test with zero vector - should raise ValueError
    zero_axis = np.array([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="axis cannot be a zero vector"):
        data.rotate(angle, zero_axis)

    # Test with very small vector (close to zero) - should also raise
    tiny_axis = np.array([1e-11, 1e-11, 1e-11])  # Very small, below threshold
    with pytest.raises(ValueError, match="axis cannot be a zero vector"):
        data.rotate(angle, tiny_axis)

    # Test with small but above threshold vector - should not raise
    small_axis = np.array([1e-9, 1e-9, 1e-9])  # Small but above 1e-10 threshold
    data.rotate(angle, small_axis)  # Should not raise
