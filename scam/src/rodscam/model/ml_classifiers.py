import numpy as np
from numpy.typing import NDArray
from sklearn.multioutput import MultiOutputRegressor, RegressorChain
from sklearn.svm import SVR

from ..detector_protocol import BaseContactDetector


class RegressorDetector(BaseContactDetector):
    """
    Regressor-based detector for contact detection.

    Uses RegressorChain or MultiOutputRegressor to predict contact for all elements.
    Similar to global threshold detector.
    """

    def __init__(
        self,
        *,
        regressor=None,
        use_regressor_chain: bool = True,
    ) -> None:
        super().__init__(detector_type="ML")
        self.n_features = None
        self.n_elements = None
        self.use_regressor_chain = use_regressor_chain
        if regressor is None:
            regressor = SVR()
        self._base_regressor = regressor
        self._wrapped_regressor = self._update_regressor(use_regressor_chain)

    def _update_regressor(self, use_regressor_chain: bool):
        """Update the wrapped regressor based on current settings."""
        if use_regressor_chain:
            return RegressorChain(estimator=self._base_regressor)
        else:
            return MultiOutputRegressor(estimator=self._base_regressor)

    @property
    def regressor(self):
        """Get the wrapped regressor."""
        return self._wrapped_regressor

    def _preprocess_X(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Preprocess the input features."""
        return X.reshape(X.shape[0], -1)

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        params = super().get_params(deep=deep)
        params["regressor"] = self._base_regressor
        params["use_regressor_chain"] = self.use_regressor_chain
        return params

    def set_params(self, **params):
        """Set parameters for this estimator."""
        regressor_param = params.pop("regressor", None)
        if regressor_param is not None:
            self._base_regressor = regressor_param
        use_regressor_chain_param = params.pop("use_regressor_chain", None)
        if use_regressor_chain_param is not None:
            self.use_regressor_chain = use_regressor_chain_param
        result = super().set_params(**params)
        needs_update = (
            regressor_param is not None or use_regressor_chain_param is not None
        )
        if needs_update:
            self._wrapped_regressor = self._update_regressor(self.use_regressor_chain)
        return result

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """
        Fit the global regressor detector.

        Parameters
        ----------
        X : NDArray[np.float64]
            Training data of shape (n_samples, n_elements, n_features)
        y : NDArray[np.float64]
            Training labels of shape (n_samples, n_elements) with continuous values from 0 to 1
        """
        if len(X.shape) != 3:
            raise ValueError(f"X must be 3-dimensional, got shape {X.shape}")
        N, n_elements_X, n_features_X = X.shape
        assert y.shape[0] == N and y.shape[1] == n_elements_X, (
            f"{y.shape=} != {(N, n_elements_X)}"
        )

        self.n_features = n_features_X
        self.n_elements = n_elements_X

        X = self._preprocess_X(X)
        self.regressor.fit(X, y)

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Predict contact for all elements of the rod.

        Parameters
        ----------
        X : NDArray[np.float64]
            Input features of shape (batch_size, n_elements, n_features)

        Returns
        -------
        NDArray[np.float64]
            Contact predictions of shape (batch_size, n_elements) as continuous values
        """
        if len(X.shape) != 3:
            raise ValueError(f"X must be 3-dimensional, got shape {X.shape}")
        N, n_elements_X, n_features_X = X.shape
        assert self.n_features is not None and self.n_elements is not None, (
            "Model must be fitted before calling predict()"
        )
        assert n_features_X == self.n_features, (
            f"X must have {self.n_features} features, got {n_features_X}"
        )
        assert n_elements_X == self.n_elements, (
            f"X must have {self.n_elements} elements, got {n_elements_X}"
        )

        X = self._preprocess_X(X)
        predictions = self.regressor.predict(X)
        return predictions.astype(np.float64)

    def importance_scores(self, X=None, y=None) -> NDArray[np.float64]:
        """
        Get importance scores for each feature for each element.

        Returns
        -------
        NDArray[np.float64]
            Importance scores of shape (n_features, n_elements).
            Each element [i, j] represents the importance score of feature i for element j.
        """
        raise NotImplementedError("importance_scores method is disabled for now")
