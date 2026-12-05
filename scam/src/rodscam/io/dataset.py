from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
from numpy.typing import NDArray
from typing import List, Callable, Optional, Tuple
from rodscam.data_structure import SimulationData, peek_time_frames


def default_feature_extractor_local_contact(
    data: SimulationData, rod_range: Optional[List[int]] = None
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """
    Default feature extractor that extracts kappa features.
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
    features = elem_kappa.transpose(0, 2, 1).reshape(T * n_elements, 3)

    # Extract labels
    labels_all = data.contact_labels  # Shape: (T, n_elements)
    if rod_range is not None:
        start, end = rod_range[0], rod_range[1]
        labels_all = labels_all[:, start:end]
    labels = labels_all.reshape(-1)  # Shape: (T * n_elements,)
    return features, labels


class BufferedDrawContext:
    """Context manager for buffered drawing from Dataset."""

    def __init__(self, dataset: "Dataset", buffer_size: int = 1000, num_workers: int = 1, prefetch_factor: int = 2) -> None:
        """Initialize the buffered draw context."""
        if min(buffer_size, num_workers, prefetch_factor) < 1:
            raise ValueError("Buffer size, workers and prefetch factor must be positive")
        self.buffer = deque()
        self.executor = None
        self.batch_size = None
        self.dataset = dataset
        self.buffer_size = buffer_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor

    def __enter__(self) -> "BufferedDrawContext":
        """Enter the context manager."""
        self.executor = ThreadPoolExecutor(max_workers=self.num_workers)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context manager."""
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.executor = None
        self.buffer.clear()

    def draw(self, N: int) -> Tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """
        Draw N samples from the dataset.

        Parameters:
        -----------
        N : int
            Number of samples to draw.

        Returns:
        --------
        Tuple[NDArray[np.float64], NDArray[np.bool_]]
            Tuple of (X, y) where:
            - X: numpy array of shape (N, n_features)
            - y: numpy array of shape (N,) with boolean labels
        """
        if self.executor is None or N <= 0:
            return self.dataset.draw(N)
        if N != self.batch_size:
            # Discard speculative batches of the old shape before reserving more space.
            while self.buffer:
                future = self.buffer.popleft()
                if not future.cancel():
                    future.exception()
            self.batch_size = N
        capacity = min(self.prefetch_factor, self.buffer_size // N)
        if capacity == 0:
            return self.dataset.draw(N)
        if not self.buffer:
            self.buffer.append(self.executor.submit(self.dataset.draw, N))
        batch = self.buffer.popleft().result()
        while len(self.buffer) < capacity:
            self.buffer.append(self.executor.submit(self.dataset.draw, N))
        return batch


class Dataset:
    """
    Dataset class that lazy-loads data from multiple files upon request.
    It provides additional methods to pre-process the data.
    """

    def __init__(
        self,
        file_paths: List[str],
        rod_range: Optional[Tuple[int, int]] = None,
        feature_extractor: Callable[
            [SimulationData], tuple[NDArray[np.float64], NDArray[np.bool_]]
        ]
        | None = None,
    ) -> None:
        """
        Initialize Dataset with a list of file paths.

        Parameters:
        -----------
        file_paths : List[str]
            List of file paths to load data from. All files must exist.
            Each file should contain data that can be loaded as SimulationData.
        rod_range : Optional[Tuple[int, int]]
            If given, a tuple (start, end) (inclusive) specifying which rod segments
            to include. For kappa, filters segments along the last dimension.
            For contact_labels, filters segments along the last dimension.
        feature_extractor : Callable[
            [SimulationData], tuple[NDArray[np.float64], NDArray[np.bool_]]
        ] | None
            Callable that takes a SimulationData object and returns a tuple of (features, labels)
            where features is a numpy array of shape (T * n_elements, n_features)
            and labels is a numpy array of shape (T * n_elements,) with boolean labels.
            Default is default_feature_extractor_local_contact.
        Raises:
        -------
        FileNotFoundError
            If any of the provided file paths do not exist.
        """
        # Check that all files exist
        for file_path in file_paths:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

        self.file_paths = file_paths
        self._samples_per_file: Optional[List[int]] = None  # Cached samples per file
        self._rod_range = rod_range
        if feature_extractor is None:
            self._feature_extractor = default_feature_extractor_local_contact
        else:
            self._feature_extractor = feature_extractor

    def _get_samples_per_file(self) -> List[int]:
        """
        Get samples per file, computing and caching if not already computed.

        Returns:
        --------
        List[int]
            List of number of samples (time frames) in each file.
        """
        if self._samples_per_file is None:
            self._samples_per_file = []
            for file_path in self.file_paths:
                # Use peek function to efficiently check time frames without loading full data
                T, n_elems = peek_time_frames(file_path)
                if self._rod_range is not None:
                    start, end = self._rod_range[0], self._rod_range[1]
                    n_elems = end - start
                self._samples_per_file.append(T * n_elems)
        return self._samples_per_file

    def count_data(self) -> int:
        """
        Returns total number of samples (time frames) in the dataset.

        Returns:
        --------
        int
            Total number of time frames across all files.
        """
        samples_per_file = self._get_samples_per_file()
        return sum(samples_per_file)

    def count_files(self) -> Tuple[int, List[int]]:
        """
        Returns total number of files and number of samples in each file as a list.

        Returns:
        --------
        Tuple[int, List[int]]
            Tuple of (num_files, samples_per_file) where:
            - num_files: total number of files
            - samples_per_file: list of number of samples (time frames) in each file
        """
        samples_per_file = self._get_samples_per_file()
        num_files = len(self.file_paths)
        return num_files, samples_per_file

    def draw(self, N: int) -> Tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """
        Draw N samples randomly without replacement from the list of files.

        Efficiently loads only the needed samples using the index parameter.

        Parameters:
        -----------
        N : int
            Number of samples to draw.

        Returns:
        --------
        Tuple[NDArray[np.float64], NDArray[np.bool_]]
            Tuple of (X, y) where:
            - X: numpy array of shape (N, n_features)
            - y: numpy array of shape (N,) with boolean labels
        """
        # First check how many files and data are in each file (uses cached value)
        rng = np.random.default_rng(seed=42)
        samples_per_file = self._get_samples_per_file()
        total_samples = sum(samples_per_file)

        if N > total_samples:
            raise ValueError(
                f"Cannot draw {N} samples from {total_samples} available samples"
            )

        # Determine how many samples to draw from each file (proportionally)
        # Create a list of cumulative indices for sampling
        all_indices = []
        for file_idx, num_samples in enumerate(samples_per_file):
            for sample_idx in range(num_samples):
                all_indices.append((file_idx, sample_idx))

        selected = rng.choice(len(all_indices), size=N, replace=False)
        selected_indices = [all_indices[i] for i in selected]

        # Group selected indices by file
        file_indices = {}
        for file_idx, sample_idx in selected_indices:
            if file_idx not in file_indices:
                file_indices[file_idx] = []
            file_indices[file_idx].append(sample_idx)

        all_features = []
        all_labels = []

        for file_idx, sample_indices in file_indices.items():
            file_path = self.file_paths[file_idx]
            indices_array = np.array(sample_indices, dtype=np.int_)

            data = SimulationData.from_file(file_path)

            # Extract features and labels for all samples (T * n_elements, n_features)
            features_all, labels_all = self._feature_extractor(
                data, rod_range=self._rod_range
            )

            # Select only the requested samples using indices_array
            features = features_all[indices_array, :]
            labels = labels_all[indices_array]

            all_features.append(features)
            all_labels.append(labels)

        # Concatenate all samples
        X = np.concatenate(all_features, axis=0)  # Shape: (N, n_features)
        y = np.concatenate(all_labels, axis=0)  # Shape: (N,)

        return X, y

    def buffered_draw(self, buffer_size: int = 1000, num_workers: int = 1, prefetch_factor: int = 2) -> BufferedDrawContext:
        """
        Return a context manager for buffered drawing.

        The buffered draw context allows for background preprocessing of data
        to improve training performance when drawing multiple batches.

        Parameters:
        -----------
        buffer_size : int, default=1000
            Maximum number of samples the buffer should hold.
        num_workers : int, default=1
            Number of background workers to preprocess data in parallel.
        prefetch_factor : int, default=2
            Number of batches to prefetch ahead. This controls how many batches
            to prefetch ahead of consumption.

        How to use:
        -----------
        .. code-block:: python

            dataset = Dataset(file_paths)
            with dataset.buffered_draw() as ctx:
                X, y = ctx.draw(N)  # Draw samples from buffer
                # ... use X, y for training ...

        Returns:
        --------
        BufferedDrawContext
            A context manager that provides a `.draw(N)` method for drawing
            samples from a buffered queue.
        """
        return BufferedDrawContext(self, buffer_size=buffer_size, num_workers=num_workers, prefetch_factor=prefetch_factor)

    def batch(
        self,
        batch_size: int,
        num_epochs: int,
        rng: np.random.Generator,
    ):
        """
        Lazily load and iterate through batches for num_epochs.

        This method creates a generator that yields batches of data. For each epoch,
        it shuffles all available samples and yields them in batches of batch_size.
        Uses lazy loading similar to the draw method to avoid loading all data into memory.

        Parameters:
        -----------
        batch_size : int
            Size of each batch.
        num_epochs : int
            Number of epochs to iterate through.
        rng : np.random.Generator
            Random number generator for shuffling samples.

        Yields:
        -------
        Tuple[NDArray[np.float64], NDArray[np.bool_]]
            Tuple of (X_batch, y_batch) where:
            - X_batch: numpy array of shape (batch_size, n_features) or smaller for last batch
            - y_batch: numpy array of shape (batch_size,) or smaller for last batch
        """
        samples_per_file = self._get_samples_per_file()
        total_samples = sum(samples_per_file)

        # Create list of all indices (file_idx, sample_idx)
        all_indices = []
        for file_idx, num_samples in enumerate(samples_per_file):
            for sample_idx in range(num_samples):
                all_indices.append((file_idx, sample_idx))

        # Iterate through epochs
        for epoch in range(num_epochs):
            # Shuffle indices for this epoch
            shuffled_indices = all_indices.copy()
            rng.shuffle(shuffled_indices)

            # Yield batches
            for batch_start in range(0, len(shuffled_indices), batch_size):
                batch_end = min(batch_start + batch_size, len(shuffled_indices))
                batch_indices = shuffled_indices[batch_start:batch_end]

                # Group indices by file for efficient loading
                file_indices = {}
                for file_idx, sample_idx in batch_indices:
                    if file_idx not in file_indices:
                        file_indices[file_idx] = []
                    file_indices[file_idx].append(sample_idx)

                all_features = []
                all_labels = []

                # Load data for each file in this batch
                for file_idx, sample_indices in file_indices.items():
                    file_path = self.file_paths[file_idx]
                    indices_array = np.array(sample_indices, dtype=np.int_)

                    data = SimulationData.from_file(file_path)

                    # Extract features and labels for all samples (T * n_elements, n_features)
                    features_all, labels_all = self._feature_extractor(
                        data, rod_range=self._rod_range
                    )

                    # Select only the requested samples using indices_array
                    features = features_all[indices_array, :]
                    labels = labels_all[indices_array]

                    all_features.append(features)
                    all_labels.append(labels)

                # Concatenate all samples in this batch
                X_batch = np.concatenate(
                    all_features, axis=0
                )  # Shape: (batch_size, n_features)
                y_batch = np.concatenate(all_labels, axis=0)  # Shape: (batch_size,)

                yield X_batch, y_batch
