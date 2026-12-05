"""
This file contains the protocol for the Cosserat rod.
It is temporary.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class _CosseratRodEnergy(Protocol):
    def compute_bending_energy(self) -> NDArray[np.float64]: ...

    def compute_shear_energy(self) -> NDArray[np.float64]: ...

    def compute_translational_energy(self) -> NDArray[np.float64]: ...

    def compute_rotational_energy(self) -> NDArray[np.float64]: ...


class CosseratRodProtocol(_CosseratRodEnergy, Protocol):
    @property
    def n_nodes(self) -> int: ...

    @property
    def n_elems(self) -> int: ...

    position_collection: NDArray[np.float64]
    velocity_collection: NDArray[np.float64]
    acceleration_collection: NDArray[np.float64]

    omega_collection: NDArray[np.float64]
    alpha_collection: NDArray[np.float64]
    director_collection: NDArray[np.float64]

    external_forces: NDArray[np.float64]
    external_torques: NDArray[np.float64]

    internal_forces: NDArray[np.float64]
    internal_torques: NDArray[np.float64]

    mass: NDArray[np.float64]
    volume: NDArray[np.float64]
    radius: NDArray[np.float64]
    tangents: NDArray[np.float64]
    lengths: NDArray[np.float64]
    rest_lengths: NDArray[np.float64]
    rest_voronoi_lengths: NDArray[np.float64]
    kappa: NDArray[np.float64]
    sigma: NDArray[np.float64]
    rest_kappa: NDArray[np.float64]
    rest_sigma: NDArray[np.float64]

    internal_stress: NDArray[np.float64]
    internal_couple: NDArray[np.float64]
    dilatation: NDArray[np.float64]
    dilatation_rate: NDArray[np.float64]
    voronoi_dilatation: NDArray[np.float64]

    bend_matrix: NDArray[np.float64]
    shear_matrix: NDArray[np.float64]

    mass_second_moment_of_inertia: NDArray[np.float64]
    inv_mass_second_moment_of_inertia: NDArray[np.float64]
