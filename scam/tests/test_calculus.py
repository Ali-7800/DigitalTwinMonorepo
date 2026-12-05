import numpy as np
from rodscam.utility.calculus import discrete_derivative


def test_discrete_derivative_computes_second_derivative_along_axis_with_same_shape():
    """Test: Discrete derivative: Implement utility function in utility module. This operation can be in utility/calculus.py. Given numpy array and axis, it computes the second derivative along the given axis. It is collocation: output array should have same shape as the input array."""
    # Create a simple 1D array: x = [0, 1, 4, 9, 16] (x = t^2)
    # Second derivative should be approximately 2 (constant)
    arr = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
    axis = 0

    result = discrete_derivative(arr, order=2, axis=axis)

    # Check output shape matches input shape
    assert result.shape == arr.shape
    # Check that second derivative is approximately constant (around 2)
    # When computing iteratively, interior points should be close to 2
    # The middle point should be exactly 2, others may vary due to boundary effects
    assert np.isclose(result[2], 2.0, atol=0.1)
    assert np.all(result[1:-1] > 0)  # Should be positive for this quadratic
