from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sklearn.base import BaseEstimator, RegressorMixin

# NOTE: Might be useful later... Lets classify into these four.
DETECTOR_TYPE = Literal["threshold", "model-based", "ML", "Filter"]


class BaseContactDetector(RegressorMixin, BaseEstimator):
    """
    Base class for global contact detectors.
    The output is typically an array of indicator at elements of the rod.
    """

    detector_type: DETECTOR_TYPE

    def __init__(self, *, detector_type: DETECTOR_TYPE) -> None:
        self.detector_type = detector_type

    def fit(self, X: NDArray[np.float64], y: NDArray[np.bool_]) -> None: ...

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.bool_]: ...
