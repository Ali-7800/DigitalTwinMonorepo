from typing import TYPE_CHECKING
from .lazy_import import getter_upon_call

if TYPE_CHECKING:
    from .io.dataset import Dataset
    from .data_structure import SimulationData
    from .model.simple_threshold import Threshold
    from .model.ml_classifiers import RegressorDetector
    from .model.nn_classifiers.dconv import DConvDetector
    from .model.nn_classifiers.conv_transformer import ConvTransformerDetector


_submodule_paths_for_alias = {
    "io.dataset": ["Dataset"],
    "data_structure": ["SimulationData"],
    "model.simple_threshold": ["Threshold"],
    "model.ml_classifiers": ["RegressorDetector"],
    "model.nn_classifiers.dconv": ["DConvDetector"],
    "model.nn_classifiers.conv_transformer": ["ConvTransformerDetector"],
}
__getattr__ = getter_upon_call(__name__, _submodule_paths_for_alias)
