"""Tests for support_import module."""

import pytest

from rodscam.support_import import assert_with_package


class TestAssertWithPackage:
    """Tests for assert_with_package function."""

    def test_raises_import_error_with_message_when_package_not_installed(self):
        """Test that ImportError is raised with the provided message when a package is not installed."""
        error_message = "Please install the required package"

        with pytest.raises(ImportError) as exc_info:
            assert_with_package(["nonexistent_fake_package_12345"], error_message)

        assert str(exc_info.value) == error_message

    def test_does_not_raise_when_all_packages_installed(self):
        """Test that no error is raised when all packages in the list are installed."""
        # numpy is a core dependency that should always be installed
        assert_with_package(["numpy"], "This should not be raised")

    def test_raises_import_error_if_at_least_one_package_not_installed(self):
        """Test that ImportError is raised if at least one package is not installed, even if others are."""
        error_message = "Missing required package"

        # numpy is installed, but fake_package is not
        with pytest.raises(ImportError) as exc_info:
            assert_with_package(
                ["numpy", "nonexistent_fake_package_12345"], error_message
            )

        assert str(exc_info.value) == error_message

    def test_empty_list_does_not_raise(self):
        """Test that an empty package list does not raise any error."""
        assert_with_package([], "This should not be raised")

    def test_error_message_matches_exactly_the_provided_string(self):
        """Test that the error message matches exactly the provided string argument."""
        # Test with special characters and formatting
        exact_message = "Run `pip install .[extra]` to install required dependencies!"

        with pytest.raises(ImportError) as exc_info:
            assert_with_package(["nonexistent_package_xyz"], exact_message)

        assert str(exc_info.value) == exact_message

    def test_can_be_used_at_module_level_to_guard_optional_imports(self, tmp_path):
        """Test that assert_with_package can be used at module-level to guard optional imports."""
        # Create a temporary module that uses assert_with_package at module level
        module_code = """
from rodscam.support_import import assert_with_package

assert_with_package(
    ["nonexistent_optional_dep_xyz"],
    "This module requires optional_dep. Run `pip install .[optional]`"
)

# This code should never be reached if the dependency is missing
FEATURE_AVAILABLE = True
"""
        module_file = tmp_path / "guarded_module.py"
        module_file.write_text(module_code)

        import sys

        sys.path.insert(0, str(tmp_path))

        try:
            with pytest.raises(ImportError) as exc_info:
                import guarded_module  # noqa: F401

            assert "This module requires optional_dep" in str(exc_info.value)
        finally:
            sys.path.remove(str(tmp_path))
            # Clean up sys.modules if partially loaded
            sys.modules.pop("guarded_module", None)
