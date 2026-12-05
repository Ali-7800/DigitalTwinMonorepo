"""Independent linear and log coordinates for an optimizer parameter vector."""

import numpy as np


class ParameterSpace:
    def __init__(self, logarithmic):
        self.logarithmic = np.asarray(logarithmic, dtype=bool)

    def encode(self, physical):
        values = np.array(physical, dtype=float)
        if values.shape != self.logarithmic.shape or not np.all(np.isfinite(values)):
            raise ValueError("Expected one finite value per fitted coordinate")
        if np.any(values[self.logarithmic] <= 0):
            raise ValueError("Logarithmic coordinates require positive physical values")
        values[self.logarithmic] = np.log(values[self.logarithmic])
        return values

    def decode(self, candidate):
        values = np.array(candidate, dtype=float)
        values[self.logarithmic] = np.exp(values[self.logarithmic])
        return values
