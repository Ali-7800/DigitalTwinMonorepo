import pytest
from unittest.mock import patch
import sys
import importlib.util


def test_visualization_module_raises_helpful_error_when_open3d_not_installed():
    """Test: Expected to behave that if user desire to load rodscam/visualization module without open3d, it should raise error that notice to run `install .[visualize]` to install necessary dependencies."""
    # Save original modules
    original_open3d = sys.modules.get("open3d")
    original_visualization_module = sys.modules.get("rodscam.visualization")

    # Remove modules from cache (including parent module)
    modules_to_remove = [
        "open3d",
        "rodscam.visualization",
    ]
    for module_name in modules_to_remove:
        if module_name in sys.modules:
            del sys.modules[module_name]

    # Mock find_spec to return None for open3d (simulating missing package)
    # assert_with_package uses importlib.util.find_spec() to check package availability
    def mock_find_spec(name, package=None):
        if name == "open3d":
            return None  # Package not found
        # For other packages, use the real find_spec
        return importlib.util.find_spec(name, package)

    # Patch find_spec at the module level
    with patch("importlib.util.find_spec", side_effect=mock_find_spec):
        # Try to import visualization module - it should raise ImportError with helpful message
        with pytest.raises(ImportError) as exc_info:
            import rodscam.visualization

        # Check that the error message mentions the installation command
        error_message = str(exc_info.value)
        assert "install" in error_message.lower(), (
            f"Error message should mention 'install'. Got: {error_message}"
        )
        assert "[visualize]" in error_message or "visualize" in error_message.lower(), (
            f"Error message should mention '[visualize]' or 'visualize'. Got: {error_message}"
        )

    # Restore original modules if they existed
    if original_open3d is not None:
        sys.modules["open3d"] = original_open3d
    if original_visualization_module is not None:
        sys.modules["rodscam.visualization"] = original_visualization_module
