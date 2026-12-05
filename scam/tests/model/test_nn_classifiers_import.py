import pytest
from unittest.mock import patch
import sys
import importlib.util


def _clean_modules():
    modules_to_remove = [
        "torch",
        "rodscam.model.nn_classifiers.base",
        "rodscam.model.nn_classifiers.dconv",
        "rodscam.model.nn_classifiers.conv_transformer",
        "rodscam.model.nn_classifiers",
    ]
    for module_name in modules_to_remove:
        if module_name in sys.modules:
            del sys.modules[module_name]


def _mock_find_spec(name, package=None):
    if name == "torch":
        return None
    return importlib.util.find_spec(name, package)


def test_nn_classifiers_module_raises_error_when_pytorch_not_installed():
    _clean_modules()

    with patch("importlib.util.find_spec", side_effect=_mock_find_spec):
        with pytest.raises(ImportError) as exc_info:
            from rodscam.model.nn_classifiers.base import NNDetectorBase

        error_message = str(exc_info.value)
        assert "install" in error_message.lower()
        assert "torch" in error_message.lower() or "pytorch" in error_message.lower()


def test_nn_classifiers_dconv_raises_error_when_pytorch_not_installed():
    _clean_modules()

    with patch("importlib.util.find_spec", side_effect=_mock_find_spec):
        with pytest.raises(ImportError) as exc_info:
            from rodscam.model.nn_classifiers.dconv import DConvDetector

        error_message = str(exc_info.value)
        assert "install" in error_message.lower()
        assert "torch" in error_message.lower() or "pytorch" in error_message.lower()


def test_nn_classifiers_conv_transformer_raises_error_when_pytorch_not_installed():
    _clean_modules()

    with patch("importlib.util.find_spec", side_effect=_mock_find_spec):
        with pytest.raises(ImportError) as exc_info:
            from rodscam.model.nn_classifiers.conv_transformer import (
                ConvTransformerDetector,
            )

        error_message = str(exc_info.value)
        assert "install" in error_message.lower()
        assert "torch" in error_message.lower() or "pytorch" in error_message.lower()
