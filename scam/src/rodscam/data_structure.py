import numpy as np
from numpy.typing import NDArray
import pickle as pkl
from dataclasses import dataclass
from typing import Tuple


def peek_time_frames(filepath: str) -> Tuple[int, int]:
    """
    Briefly load data to check the number of time frames without creating a full SimulationData object.

    Parameters:
    -----------
    filepath : str
        Path to the pickle file containing simulation data.

    Returns:
    --------
    Tuple[int, int]
        Number of time frames (T) in the file.
        Number of elements (n_elements) in the file.
    """
    with open(filepath, "rb") as f:
        raw = pkl.load(f)

    rod = raw[0]
    # Check the shape of kappa to get T (first dimension)
    kappa = np.asarray(rod["kappa"])  # shape: (T, 3, n_elements-1)
    T, _, n_voronoi = kappa.shape
    n_elements = n_voronoi + 1
    return T, n_elements


@dataclass
class SimulationData:
    position_collection: NDArray[np.float64]  # shape: (T, 3, n_elements+1)
    # director_collection: NDArray[np.float64]  # shape: (T, 3, 3, n_elements)
    # normal: director[0]
    # binormal: director[1]
    # tangent: director[2] (in the direction of the rod)

    kappa: NDArray[np.float64]  # shape: (T, 3, n_elements-1,)
    sigma: NDArray[np.float64]  # shape: (T, 3, n_elements,)
    rest_kappa: NDArray[np.float64]  # shape: (T, 3, n_elements-1,)
    rest_sigma: NDArray[np.float64]  # shape: (T, 3, n_elements,)

    contact_labels: NDArray[np.bool_]  # shape: (T, n_elements,)

    velocity_collection: NDArray[np.float64] = None  # shape: (T, 3, n_elements+1)
    omega_collection: NDArray[np.float64] = None  # shape: (T, 3, n_elements)

    def __len__(self) -> int:
        """
        Number of elements
        """
        return self.position_collection.shape[-1] - 1

    @property
    def shape(self) -> Tuple[int, int]:
        T = self.position_collection.shape[0]
        return T, self.__len__()

    def __post_init__(self):
        # Given position and director, estimate velocity and omega (angular velocity)
        self.velocity_collection = np.diff(self.position_collection, axis=0)
        # T, _, _, n_elements = np.asarray(self.director_collection).shape
        # self.omega_collection = np.zeros((T-1, 3, n_elements))

        # for n in range(self.director_collection.shape[-1]):
        #     self.omega_collection[:, :, n] = _inv_rotate(self.director_collection[:, :, :, n].transpose(1,2,0)).transpose(2,0,1)

    def roi(self) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute the region of interest (bounding box) from position data.

        Returns the minimum and maximum coordinates that encompass all positions
        across all time frames.

        Returns:
        --------
        Tuple[NDArray[np.float64], NDArray[np.float64]]
            A tuple of (min_bound, max_bound) where each is a 3D array [x, y, z]
            representing the minimum and maximum coordinates of the bounding box.
        """
        # Reshape position_collection to (T * n_nodes, 3) to get all points
        T, _, n_nodes = self.position_collection.shape
        all_positions = self.position_collection.transpose(0, 2, 1).reshape(-1, 3)

        # Compute min and max bounds
        min_bound = np.min(all_positions, axis=0)
        max_bound = np.max(all_positions, axis=0)

        return min_bound, max_bound

    def element_positions_at(self, time_frame: int) -> NDArray[np.float64]:
        """
        Return the positions of the elements at the given time frame.
        Element positions are the midpoints of the nodes.

        Parameters:
        -----------
        time_frame : int
            The time frame index.

        Returns:
        --------
        NDArray[np.float64]
            Array of shape (3, n_elements) containing the positions of each element.
            Each element position is the midpoint between consecutive nodes.
        """
        positions = self.position_collection[time_frame]  # (3, n_elements+1)
        element_positions = (
            positions[:, :-1] + positions[:, 1:]
        ) / 2.0  # (3, n_elements)

        return element_positions

    def rotate(self, angle: float, axis: NDArray[np.float64]) -> None:
        """
        Rotate entire data by the given angle and axis.

        Parameters:
        -----------
        angle : float
            Rotation angle in radians.
        axis : NDArray[np.float64]
            Rotation axis vector, shape (3,).
        """
        axis = np.asarray(axis, dtype=np.float64)
        if axis.shape != (3,):
            raise ValueError(f"axis must have shape (3,), got {axis.shape}")

        # Normalize axis
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-10:
            raise ValueError("axis cannot be a zero vector")
        axis = axis / axis_norm

        # Rodrigues' rotation formula to create rotation matrix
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
        R = (
            np.eye(3) * cos_a
            + sin_a * K
            + (1 - cos_a) * np.outer(axis, axis)
        )

        # Rotate position_collection: shape (T, 3, n_elements+1)
        # For each time frame, rotate all position vectors
        T = self.position_collection.shape[0]
        for t in range(T):
            # position_collection[t] has shape (3, n_elements+1)
            # Apply rotation matrix to each column (position vector)
            self.position_collection[t] = R @ self.position_collection[t]

        # Rotate vector quantities: kappa, sigma, rest_kappa, rest_sigma
        # These all have shape (T, 3, ...) where the second dimension is the vector
        for t in range(T):
            # kappa: (T, 3, n_elements-1)
            self.kappa[t] = R @ self.kappa[t]
            # sigma: (T, 3, n_elements)
            self.sigma[t] = R @ self.sigma[t]
            # rest_kappa: (T, 3, n_elements-1)
            self.rest_kappa[t] = R @ self.rest_kappa[t]
            # rest_sigma: (T, 3, n_elements)
            self.rest_sigma[t] = R @ self.rest_sigma[t]

        # Rotate velocity_collection if present: shape (T-1, 3, n_elements+1)
        if self.velocity_collection is not None:
            T_vel = self.velocity_collection.shape[0]
            for t in range(T_vel):
                self.velocity_collection[t] = R @ self.velocity_collection[t]

        # Rotate omega_collection if present: shape (T, 3, n_elements) or (T-1, 3, n_elements)
        if self.omega_collection is not None:
            T_omega = self.omega_collection.shape[0]
            for t in range(T_omega):
                self.omega_collection[t] = R @ self.omega_collection[t]

    @classmethod
    def from_file(cls, filepath: str) -> "SimulationData":
        """
        Load simulation data from file.

        The file is a pickle containing a list with two elements:
        - The first element is a dict with keys:
          - 'position': (T, 3, n_elements+1)
          - 'director': (T, 3, 3, n_elements)
          - 'kappa': (T, 3, n_elements-1,)
          - 'sigma': (T, 3, n_elements,)
          - 'rest_kappa': (T, 3, n_elements-1,)
          - 'rest_sigma': (T, 3, n_elements,)
        - The second element is a dict with keys:
          - 'contact_positions': (T, 3, n_elements,)

        Parameters:
        -----------
        filepath : str
            Path to the pickle file containing simulation data.

        Returns:
        --------
        SimulationData
            Loaded simulation data.
        """
        with open(filepath, "rb") as f:
            raw = pkl.load(f)

        rod = raw[0]
        contact = raw[1]

        # Extract data and convert to numpy arrays if they are lists (handles different data formats)
        position = np.asarray(rod["position"])  # (T, 3, n_elements+1)
        _director = np.asarray(
            rod["director"]
        )  # Not currently used, but available for future use
        kappa = np.asarray(rod["kappa"])
        sigma = np.asarray(rod["sigma"])
        rest_kappa = np.asarray(rod["rest_kappa"])
        rest_sigma = np.asarray(rod["rest_sigma"])
        contact_positions = np.asarray(contact["contact_positions"])

        contact_labels = np.linalg.norm(contact_positions, axis=1) > 1e-8

        return cls(
            position_collection=position,
            # director_collection=director,
            kappa=kappa,
            sigma=sigma,
            rest_kappa=rest_kappa,
            rest_sigma=rest_sigma,
            contact_labels=contact_labels,
        )
