"""Calculus utilities for discrete derivatives."""

import numpy as np
from numba import njit


@njit
def _compute_derivative_1d(array_1d, step):
    """Compute first derivative of a 1D array using finite differences."""
    n = array_1d.shape[0]
    result = np.empty_like(array_1d)

    # Interior points: central difference
    if n > 2:
        for i in range(1, n - 1):
            result[i] = (array_1d[i + 1] - array_1d[i - 1]) / (2 * step)

    # Endpoints: forward/backward difference
    if n > 1:
        result[0] = (array_1d[1] - array_1d[0]) / step  # Forward
        result[-1] = (array_1d[-1] - array_1d[-2]) / step  # Backward
    elif n == 1:
        result[0] = 0.0

    return result


def discrete_derivative(array, order=2, axis=0, step=None):
    """
    Compute discrete derivative of an array along a given axis.

    Uses central differences for interior points and forward/backward
    differences for endpoints. Iterates for the specified order.

    Parameters
    ----------
    array : numpy.ndarray
        Input array
    order : int, optional
        Order of derivative (default: 2)
    axis : int, optional
        Axis along which to compute derivative (default: 0)
    step : float, optional
        Step size for finite differences. If None, uses default step of 1.

    Returns
    -------
    numpy.ndarray
        Derivative array with same shape as input
    """
    if step is None:
        step = 1.0

    result = array.copy()

    # Iterate for the specified order
    for _ in range(order):
        result = _compute_derivative_along_axis(result, axis, step)

    return result


def _compute_derivative_along_axis(array, axis, step):
    """Compute first derivative along specified axis using finite differences."""
    result = np.zeros_like(array)

    # Move axis to the front for easier indexing
    array_moved = np.moveaxis(array, axis, 0)
    result_moved = np.moveaxis(result, axis, 0)

    # Apply numba-jitted 1D derivative along the first axis
    # Flatten all dimensions except the first (axis we're differentiating along)
    original_shape = array_moved.shape
    n = original_shape[0]
    other_dims = original_shape[1:]
    total_other = np.prod(other_dims) if other_dims else 1

    # Reshape to 2D: (n, total_other)
    array_2d = array_moved.reshape(n, total_other)
    result_2d = result_moved.reshape(n, total_other)

    # Apply derivative to each column
    for i in range(total_other):
        result_2d[:, i] = _compute_derivative_1d(array_2d[:, i], step)

    # Reshape back and move axis back
    result_moved = result_2d.reshape(original_shape)
    return np.moveaxis(result_moved, 0, axis)
