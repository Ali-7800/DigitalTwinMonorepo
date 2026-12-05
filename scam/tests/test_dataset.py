import pickle
import numpy as np
import pytest
from unittest.mock import Mock, patch, MagicMock
from rodscam.io.dataset import Dataset
from rodscam.data_structure import SimulationData


def _create_mock_simulation_data(T: int, n_elements: int):
    """Helper function that creates mock data resembling SimulationData structure."""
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


@pytest.fixture
def mock_simulation_data():
    """Fixture that creates mock data resembling SimulationData structure."""
    return _create_mock_simulation_data(T=10, n_elements=5)


@pytest.fixture
def mock_simulation_data_T8():
    """Fixture that creates mock data with T=8 time steps."""
    return _create_mock_simulation_data(T=8, n_elements=5)


def test_dataset_receives_file_paths_and_checks_existence(tmpdir, mock_simulation_data):
    """Test: Dataset receives a list of file paths. It makes sure that all files exist. Each data resembles the structure of SimulationData class."""
    # Create valid pickle files
    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    # Write pickle files
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    # Convert to string paths for Dataset
    file1_str = str(file1)
    file2_str = str(file2)

    # Test with valid files
    dataset = Dataset([file1_str, file2_str])
    assert len(dataset.file_paths) == 2
    assert dataset.file_paths[0] == file1_str
    assert dataset.file_paths[1] == file2_str

    # Test with non-existent file - should raise an error
    non_existent_file = str(tmpdir.join("nonexistent.pkl"))
    with pytest.raises(FileNotFoundError):
        Dataset([file1_str, non_existent_file])


def test_count_data_method(tmpdir, mock_simulation_data, mock_simulation_data_T8):
    """Test: count_data method: returns total number of samples (time frames * n_elements) in the dataset."""
    # Create files with different number of time steps
    T1 = 10
    T2 = 8
    n_elements = 5  # Both files have the same n_elements

    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Count total samples (time frames * n_elements)
    total_samples = dataset.count_data()

    # Should be sum of (T * n_elements) from all files: (T1 * n_elements) + (T2 * n_elements) = (10 * 5) + (8 * 5) = 90
    expected_total = (T1 * n_elements) + (T2 * n_elements)
    assert total_samples == expected_total, (
        f"Expected {expected_total} samples, got {total_samples}"
    )


def test_count_files_method(tmpdir, mock_simulation_data, mock_simulation_data_T8):
    """Test: count_files method: returns total number of files and number of samples (time frames * n_elements) in each files as a list."""
    # Create files with different number of time steps
    T1 = 10
    T2 = 8
    n_elements = 5  # Both files have the same n_elements

    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Count files and samples per file
    num_files, samples_per_file = dataset.count_files()

    # Should return total number of files
    assert num_files == 2, f"Expected 2 files, got {num_files}"

    # Should return list of samples per file (T * n_elements)
    assert isinstance(samples_per_file, list), (
        f"Expected list, got {type(samples_per_file)}"
    )
    assert len(samples_per_file) == 2, (
        f"Expected list of length 2, got {len(samples_per_file)}"
    )
    assert samples_per_file[0] == T1 * n_elements, (
        f"Expected {T1 * n_elements} samples in file 1, got {samples_per_file[0]}"
    )
    assert samples_per_file[1] == T2 * n_elements, (
        f"Expected {T2 * n_elements} samples in file 2, got {samples_per_file[1]}"
    )


def test_draw_method_default_kappa(
    tmpdir, mock_simulation_data, mock_simulation_data_T8
):
    """Test: draw method: draw N samples randomly without replacement from the list of files. Try to be efficient, such that it doesn't load all data into memory at once. First check how many files and data are in each file. Next, figure out how many samples will be drawn from each files. Once it is decided, draw data using from_file index parameter and concatenate. Each file may contain different number of samples. Returns tuple of (X, y) where X is a numpy array of shape (N, n_features) and y is a numpy array of shape (N,). By default, it only draws "kappa" from data as a features. Method will receive a callable that takes a SimulationData object and returns a numpy array of shape (N, n_features). By default, this callable is None, which means it only returns the kappa."""
    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Draw N samples (N < total samples: T1 + T2 = 18)
    N = 5
    X, y = dataset.draw(N)

    # Check shapes - X should be (N, n_features), y should be (N,)
    assert len(X.shape) == 2, f"Expected X to be 2D, got shape {X.shape}"
    assert X.shape[0] == N, f"Expected X.shape[0] == N, got {X.shape[0]}"
    assert X.shape[1] > 0, f"Expected n_features > 0, got {X.shape[1]}"
    assert y.shape == (N,), f"Expected y shape (N,), got {y.shape}"

    # Check types
    assert X.dtype == np.float64
    assert y.dtype == np.bool_

    # Verify samples are drawn from kappa (default behavior)
    # default_feature_extractor returns (T * n_elements, 3) where each row has 3 features
    # (the 3 components of kappa for that (time, element) combination)
    # So each sample has 3 features
    expected_n_features = 3
    assert X.shape[1] == expected_n_features, (
        f"Expected n_features={expected_n_features}, got {X.shape[1]}"
    )


def test_draw_method_with_rod_range(tmpdir, mock_simulation_data):
    """Test: draw method: it has additional argument call "rod_range". If it is give, it draw samples from the range of rods."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    # Draw samples with rod_range specified
    # rod_range should filter which rod segments to consider
    # For kappa: shape is (T, 3, n_elements-1), so rod_range [0, 2] means segments 0, 1, 2
    # For contact_labels: shape is (T, n_elements), so rod_range [0, 2] means segments 0, 1, 2
    rod_range = [0, 2]  # Include rod segments 0, 1, 2 (inclusive)
    dataset = Dataset([str(file1)], rod_range=rod_range)
    N = 3
    X, y = dataset.draw(N)

    # Check shapes - X should be (N, n_features), y should be (N,)
    assert len(X.shape) == 2, f"Expected X to be 2D, got shape {X.shape}"
    assert X.shape[0] == N, f"Expected X.shape[0] == N, got {X.shape[0]}"
    assert y.shape == (N,), f"Expected y shape (N,), got {y.shape}"

    # With rod_range [0, 2], default_feature_extractor still returns 3 features per sample
    # (the 3 components of kappa for each (time, element) combination)
    expected_n_features = 3
    assert X.shape[1] == expected_n_features, (
        f"Expected n_features={expected_n_features} for rod_range {rod_range}, got {X.shape[1]}"
    )

    # Check types
    assert X.dtype == np.float64
    assert y.dtype == np.bool_


def test_draw_method_with_feature_extractor(tmpdir, mock_simulation_data):
    """Test: draw method: test with arbitrary feature_extractor."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    # Define a custom feature extractor that extracts sigma instead of kappa
    def extract_sigma(
        data: SimulationData, rod_range=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract sigma features instead of kappa."""
        sigma = data.sigma  # shape: (T, 3, n_elements)
        if rod_range is not None:
            start, end = rod_range[0], rod_range[1]
            sigma = sigma[:, :, start:end]
        T, _, n_elements = sigma.shape
        features = sigma.transpose(0, 2, 1).reshape(
            T * n_elements, 3
        )  # Flatten to (T * n_elements, 3)

        # Extract labels
        labels_all = data.contact_labels  # Shape: (T, n_elements)
        if rod_range is not None:
            start, end = rod_range[0], rod_range[1]
            labels_all = labels_all[:, start:end]
        labels = labels_all.reshape(-1)  # Shape: (T * n_elements,)

        return features, labels

    # Create dataset with custom feature extractor
    dataset = Dataset([str(file1)], feature_extractor=extract_sigma)

    # Draw samples with custom feature extractor
    N = 3
    X, y = dataset.draw(N)

    # Check shapes - X should be (N, n_features), y should be (N,)
    assert len(X.shape) == 2, f"Expected X to be 2D, got shape {X.shape}"
    assert X.shape[0] == N, f"Expected X.shape[0] == N, got {X.shape[0]}"
    assert y.shape == (N,), f"Expected y shape (N,), got {y.shape}"

    # With sigma: shape is (T, 3, n_elements), so flattened features per time step
    # should be 3*n_elements = 3*5 = 15
    expected_n_features = 3
    assert X.shape[1] == expected_n_features, (
        f"Expected n_features={expected_n_features} for sigma, got {X.shape[1]}"
    )

    # Check types
    assert X.dtype == np.float64
    assert y.dtype == np.bool_


def test_batch_method(tmpdir, mock_simulation_data, mock_simulation_data_T8):
    """Test: `Dataset` should allow batch process as the following: .batch(batch_size, num_epochs, rng) is used in the loop that (lazily) load and iterate num_epochs amount of time. Loading can be adopted from `Dataset.draw` method."""
    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Test batch method
    batch_size = 3
    num_epochs = 2
    rng = np.random.default_rng(seed=42)

    # Get total samples to verify we iterate correctly
    total_samples = (
        dataset.count_data()
    )  # T1 * n_elements + T2 * n_elements = 10*5 + 8*5 = 90

    # Collect all batches
    all_batches_X = []
    all_batches_y = []
    batch_count = 0

    for X_batch, y_batch in dataset.batch(batch_size, num_epochs, rng):
        # Check batch shapes
        assert X_batch.shape[0] == batch_size or X_batch.shape[0] <= batch_size, (
            f"Expected batch size <= {batch_size}, got {X_batch.shape[0]}"
        )
        assert len(X_batch.shape) == 2, (
            f"Expected X_batch to be 2D, got shape {X_batch.shape}"
        )
        assert y_batch.shape == (X_batch.shape[0],), (
            f"Expected y_batch shape ({X_batch.shape[0]},), got {y_batch.shape}"
        )
        assert X_batch.shape[1] == 3, f"Expected n_features=3, got {X_batch.shape[1]}"

        # Check types
        assert X_batch.dtype == np.float64
        assert y_batch.dtype == np.bool_

        all_batches_X.append(X_batch)
        all_batches_y.append(y_batch)
        batch_count += 1

    # Verify we got batches (at least some batches should be generated)
    assert batch_count > 0, "Expected at least one batch"

    # Verify total samples processed is approximately num_epochs * total_samples
    # (allowing for last incomplete batch)
    total_samples_processed = sum(batch.shape[0] for batch in all_batches_X)
    expected_min = (
        num_epochs * total_samples - batch_size
    )  # Allow for incomplete last batch
    expected_max = num_epochs * total_samples
    assert expected_min <= total_samples_processed <= expected_max, (
        f"Expected {expected_min} <= total_samples_processed <= {expected_max}, "
        f"got {total_samples_processed}"
    )


def test_draw_works_without_buffering_backward_compatibility(
    tmpdir, mock_simulation_data, mock_simulation_data_T8
):
    """Test: `Dataset.draw()` works without buffering (backward compatibility). When called outside of any buffered context, it should work exactly as before, loading data synchronously."""
    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Call draw() outside of any buffered context - should work synchronously
    N = 5
    X, y = dataset.draw(N)

    # Verify it returns immediately with correct data (synchronous loading)
    assert X.shape == (N, 3), f"Expected X shape ({N}, 3), got {X.shape}"
    assert y.shape == (N,), f"Expected y shape ({N},), got {y.shape}"
    assert X.dtype == np.float64
    assert y.dtype == np.bool_

    # Verify multiple calls work correctly (each call loads synchronously)
    X2, y2 = dataset.draw(N)
    assert X2.shape == (N, 3)
    assert y2.shape == (N,)
    assert X2.dtype == np.float64
    assert y2.dtype == np.bool_


def test_buffered_draw_returns_context_manager(tmpdir, mock_simulation_data):
    """Test: `Dataset.buffered_draw()` returns a context manager. The context manager should have a `__enter__` and `__exit__` method."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    dataset = Dataset([str(file1)])

    # buffered_draw() should return a context manager
    ctx = dataset.buffered_draw()

    # Verify it has __enter__ method
    assert hasattr(ctx, "__enter__"), "Context manager should have __enter__ method"
    assert callable(getattr(ctx, "__enter__", None)), "__enter__ should be callable"

    # Verify it has __exit__ method
    assert hasattr(ctx, "__exit__"), "Context manager should have __exit__ method"
    assert callable(getattr(ctx, "__exit__", None)), "__exit__ should be callable"

    # Verify it can be used with 'with' statement (basic context manager protocol)
    # This will call __enter__ and __exit__
    with dataset.buffered_draw() as ctx2:
        assert ctx2 is not None, "Context manager __enter__ should return something"


def test_buffered_draw_context_has_draw_method(tmpdir, mock_simulation_data):
    """Test: `Dataset.buffered_draw()` context manager has a `.draw(N)` method that returns the same tuple `(X, y)` as the original `draw()` method."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    dataset = Dataset([str(file1)])

    # Verify context manager has draw method
    with dataset.buffered_draw() as ctx:
        assert hasattr(ctx, "draw"), "Context manager should have draw method"
        assert callable(getattr(ctx, "draw", None)), "draw should be callable"

        # Verify draw returns the same tuple as original draw()
        N = 5
        X_buffered, y_buffered = ctx.draw(N)

        # Compare with original draw()
        X_original, y_original = dataset.draw(N)

        # Verify same shapes
        assert X_buffered.shape == X_original.shape, (
            f"Buffered X shape {X_buffered.shape} should match original {X_original.shape}"
        )
        assert y_buffered.shape == y_original.shape, (
            f"Buffered y shape {y_buffered.shape} should match original {y_original.shape}"
        )

        # Verify same dtypes
        assert X_buffered.dtype == X_original.dtype, (
            f"Buffered X dtype {X_buffered.dtype} should match original {X_original.dtype}"
        )
        assert y_buffered.dtype == y_original.dtype, (
            f"Buffered y dtype {y_buffered.dtype} should match original {y_original.dtype}"
        )


def test_buffered_draw_produces_equivalent_results(
    tmpdir, mock_simulation_data, mock_simulation_data_T8
):
    """Test: Basic buffered drawing works. Using `with dataset.buffered_draw() as ctx: X, y = ctx.draw(N)`, verify that results are equivalent to `dataset.draw(N)` (same shapes, dtypes, and values when using same random seed)."""
    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Draw using buffered context
    N = 5
    with dataset.buffered_draw() as ctx:
        X_buffered, y_buffered = ctx.draw(N)

    # Draw using original method (with same seed - currently hardcoded to 42)
    X_original, y_original = dataset.draw(N)

    # Verify same shapes
    assert X_buffered.shape == X_original.shape, (
        f"Buffered X shape {X_buffered.shape} should match original {X_original.shape}"
    )
    assert y_buffered.shape == y_original.shape, (
        f"Buffered y shape {y_buffered.shape} should match original {y_original.shape}"
    )

    # Verify same dtypes
    assert X_buffered.dtype == X_original.dtype, (
        f"Buffered X dtype {X_buffered.dtype} should match original {X_original.dtype}"
    )
    assert y_buffered.dtype == y_original.dtype, (
        f"Buffered y dtype {y_buffered.dtype} should match original {y_original.dtype}"
    )

    # Verify same values (when using same random seed)
    np.testing.assert_array_equal(
        X_buffered, X_original, "Buffered X values should match original X values"
    )
    np.testing.assert_array_equal(
        y_buffered, y_original, "Buffered y values should match original y values"
    )


def test_buffered_draw_accepts_buffer_size_parameter(tmpdir, mock_simulation_data):
    """Test: `buffered_draw()` accepts `buffer_size` parameter (default value should be reasonable, e.g., 1000). The buffer should hold at most `buffer_size` samples."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    dataset = Dataset([str(file1)])

    # Test default buffer_size (should be reasonable, e.g., 128)
    with dataset.buffered_draw() as ctx:
        assert len(ctx.buffer) == 128, f"Default buffer_size should be 128, got {len(ctx.buffer)}"

    # Test custom buffer_size
    custom_buffer_size = 256
    with dataset.buffered_draw(buffer_size=custom_buffer_size) as ctx:
        buffer = getattr(ctx, "buffer", None)
        assert len(buffer) <= custom_buffer_size, (
            f"Buffer holds {len(buffer)}, should be at most buffer_size({custom_buffer_size})"
        )


def test_buffered_draw_accepts_num_workers_parameter(tmpdir, mock_simulation_data):
    """Test: `buffered_draw()` accepts `num_workers` parameter (default should be 1 or 2). Background workers should preprocess data in parallel."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    dataset = Dataset([str(file1)])

    # Test default num_workers (should be reasonable, e.g., 1)
    with dataset.buffered_draw() as ctx:
        assert ctx.num_workers == 1, f"Default num_workers should be 1, got {ctx.num_workers}"

    # Test custom num_workers
    custom_num_workers = 4
    with dataset.buffered_draw(num_workers=custom_num_workers) as ctx:
        assert ctx.num_workers == custom_num_workers, (
            f"num_workers should be {custom_num_workers}, got {ctx.num_workers}"
        )


def test_buffered_draw_accepts_prefetch_factor_parameter(tmpdir, mock_simulation_data):
    """Test: `buffered_draw()` accepts `prefetch_factor` parameter (optional, default 2). This controls how many batches to prefetch ahead."""
    # Create a file with mock data
    file1 = tmpdir.join("data1.pkl")
    with open(file1, "wb") as f:
        pickle.dump(mock_simulation_data, f)

    dataset = Dataset([str(file1)])

    # Test default prefetch_factor (should be 2)
    with dataset.buffered_draw() as ctx:
        assert ctx.prefetch_factor == 2, f"Default prefetch_factor should be 2, got {ctx.prefetch_factor}"

    # Test custom prefetch_factor
    custom_prefetch_factor = 4
    with dataset.buffered_draw(prefetch_factor=custom_prefetch_factor) as ctx:
        assert ctx.prefetch_factor == custom_prefetch_factor, (
            f"prefetch_factor should be {custom_prefetch_factor}, got {ctx.prefetch_factor}"
        )


def test_multiple_calls_to_ctx_draw_within_same_context(
    tmpdir, mock_simulation_data, mock_simulation_data_T8
):
    """Test: Multiple calls to `ctx.draw(N)` within the same buffered context should work correctly, drawing from the buffer each time. Check if drawn buffers are correctly removed."""
    # Use fixtures for mock data
    mock_data1 = mock_simulation_data
    mock_data2 = mock_simulation_data_T8

    file1 = tmpdir.join("data1.pkl")
    file2 = tmpdir.join("data2.pkl")

    with open(file1, "wb") as f:
        pickle.dump(mock_data1, f)
    with open(file2, "wb") as f:
        pickle.dump(mock_data2, f)

    dataset = Dataset([str(file1), str(file2)])

    # Create mock data samples that will be returned from buffer
    sample_data = []
    for i in range(20):  # Create 20 samples
        X_sample = np.array([float(i*3+j) for j in range(3)], dtype=np.float64)
        y_sample = np.array(i % 2 == 0, dtype=np.bool_)
        sample_data.append((X_sample, y_sample))

    # Mock multiprocessing.Queue to simulate buffer
    mock_queue = MagicMock()
    call_count = [0]
    
    def mock_get(block=True, timeout=None):
        if call_count[0] < len(sample_data):
            result = sample_data[call_count[0]]
            call_count[0] += 1
            return result
        raise Exception("No more data in buffer")
    
    def mock_qsize():
        # Simulate buffer with remaining samples
        remaining = len(sample_data) - call_count[0]
        return max(0, remaining)
    
    mock_queue.get.side_effect = mock_get
    mock_queue.qsize.side_effect = mock_qsize
    mock_queue.put = MagicMock()  # Workers will call put to add samples

    with patch('multiprocessing.Queue', return_value=mock_queue), \
         patch('multiprocessing.Process') as mock_process_class:
        # Mock process to avoid actual process creation
        mock_process = MagicMock()
        mock_process_class.return_value = mock_process
        
        N = 5
        with dataset.buffered_draw(buffer_size=100, num_workers=1) as ctx:
            # Verify buffer exists
            assert hasattr(ctx, "buffer"), "Context should have a buffer attribute"
            
            # First call - should draw from buffer
            X1, y1 = ctx.draw(N)
            assert X1.shape == (N, 3), f"First draw: Expected X shape ({N}, 3), got {X1.shape}"
            assert y1.shape == (N,), f"First draw: Expected y shape ({N},), got {y1.shape}"
            assert X1.dtype == np.float64
            assert y1.dtype == np.bool_
            
            # Second call - should draw from buffer
            X2, y2 = ctx.draw(N)
            assert X2.shape == (N, 3), f"Second draw: Expected X shape ({N}, 3), got {X2.shape}"
            assert y2.shape == (N,), f"Second draw: Expected y shape ({N},), got {y2.shape}"
            assert X2.dtype == np.float64
            assert y2.dtype == np.bool_
            
            # Third call - should draw from buffer
            X3, y3 = ctx.draw(N)
            assert X3.shape == (N, 3), f"Third draw: Expected X shape ({N}, 3), got {X3.shape}"
            assert y3.shape == (N,), f"Third draw: Expected y shape ({N},), got {y3.shape}"
            assert X3.dtype == np.float64
            assert y3.dtype == np.bool_
            
            # Verify that buffer.get() was called to remove samples
            # Each draw(N) should call get() N times (or get batches)
            assert mock_queue.get.call_count >= 3, (
                f"Expected at least 3 calls to buffer.get(), got {mock_queue.get.call_count}"
            )