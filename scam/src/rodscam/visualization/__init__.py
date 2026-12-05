"""Visualization module for rod and contact visualization."""

from typing import TYPE_CHECKING
from rodscam.support_import import assert_with_package
from ..lazy_import import getter_upon_call

assert_with_package(
    ["open3d", "imageio"],
    "open3d and imageio are required for visualization. "
    "Install them with: pip install .[visualize]",
)

if TYPE_CHECKING:
    from .geometry import create_rod_lineset

_submodule_paths_for_alias = {
    "geometry": ["create_rod_lineset"],
    "open3d": ["create_lineset"],
}
__getattr__ = getter_upon_call(__name__, _submodule_paths_for_alias)
