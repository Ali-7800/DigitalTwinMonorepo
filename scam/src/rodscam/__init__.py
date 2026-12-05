from .lazy_import import getter_upon_call

_submodule_paths_for_alias = {
    "io.dataset": ["Dataset"],
    "data_structure": ["SimulationData"],
    "model.simple_threshold": ["Threshold"],
    "model.ml_classifiers": ["RegressorDetector"],
    "model.nn_classifiers.dconv": ["DConvDetector"],
    "model.nn_classifiers.conv_transformer": ["ConvTransformerDetector"],
}
__getattr__ = getter_upon_call(__name__, _submodule_paths_for_alias)
