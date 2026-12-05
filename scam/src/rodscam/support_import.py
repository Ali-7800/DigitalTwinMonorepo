"""
Support import module.

Utilities for checking optional package dependencies at module import time.
"""

import importlib.util


def assert_with_package(packages: list[str], message: str) -> None:
    """
    Assert that all packages in the list are installed.

    This function is intended to be called at the top of modules that require
    optional dependencies, to provide a clear error message when dependencies
    are missing.

    Parameters
    ----------
    packages : list[str]
        List of package names to check for availability.
    message : str
        Error message to display if any package is not installed.

    Raises
    ------
    ImportError
        If any package in the list is not installed.
    """
    for package in packages:
        if importlib.util.find_spec(package) is None:
            raise ImportError(message)
