"""Tests for LineSet geometry factory functions."""

import numpy as np
import pytest
import open3d as o3d

from rodscam.visualization.geometry import create_rod_lineset


@pytest.mark.parametrize(
    "positions,n_elements,expected_num_lines",
    [
        (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
            2,
            2,
        ),
        (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
            3,
            3,
        ),
    ],
)
def test_create_rod_lineset_creates_expected_number_of_segments(
    positions: np.ndarray, n_elements: int, expected_num_lines: int
) -> None:
    """`create_rod_lineset` produces a LineSet with one line per element."""
    ls = create_rod_lineset(positions, n_elements)
    assert isinstance(ls, o3d.geometry.LineSet)
    assert len(ls.lines) == expected_num_lines


def test_create_rod_lineset_sets_points_in_order() -> None:
    """Points in the LineSet preserve the input order and shape."""
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ],
        dtype=np.float64,
    )
    n_elements = 3

    ls = create_rod_lineset(positions, n_elements)
    pts = np.asarray(ls.points)
    assert pts.shape == positions.shape
    np.testing.assert_array_almost_equal(pts, positions)


def test_create_rod_lineset_respects_color_array_shape() -> None:
    """Optional `colors` array is applied with shape (n_elements, 3)."""
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    n_elements = 3
    colors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    ls = create_rod_lineset(positions, n_elements, colors=colors)
    assert isinstance(ls, o3d.geometry.LineSet)
    assert ls.has_colors()
    color_array = np.asarray(ls.colors)
    assert color_array.shape == (n_elements, 3)
    np.testing.assert_array_almost_equal(color_array, colors)

