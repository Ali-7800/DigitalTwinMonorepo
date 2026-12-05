import numpy as np
import pytest
from rodscam.model.ml_classifiers import RegressorDetector
from sklearn.multioutput import MultiOutputRegressor, RegressorChain
from sklearn.svm import LinearSVR, NuSVR, SVR
from sklearn.linear_model import Ridge, Lasso


@pytest.fixture
def n_features():
    return 3


@pytest.fixture
def n_elements():
    return 5


@pytest.fixture
def global_training_data(n_features, n_elements):
    """Training data for global detector tests."""
    np.random.seed(42)
    n_samples = 20
    X = np.random.rand(n_samples, n_elements, n_features).astype(np.float64)
    y = np.random.rand(n_samples, n_elements).astype(np.float64)
    return X, y


@pytest.fixture
def global_test_data(n_features, n_elements):
    """Test data for global detector predictions."""
    np.random.seed(43)
    batch_size = 5
    return np.random.rand(batch_size, n_elements, n_features).astype(np.float64)


def test_regressor_detector_infers_dimensions_during_fit(
    n_features, n_elements, global_training_data
):
    """Test: RegressorDetector can be created without n_features and n_elements, and they are inferred during fit()."""
    X, y = global_training_data
    detector = RegressorDetector()

    detector.fit(X, y)

    assert detector.n_features == n_features
    assert detector.n_elements == n_elements


@pytest.mark.parametrize(
    "use_regressor_chain,expected_type",
    [
        (True, RegressorChain),
        (False, MultiOutputRegressor),
    ],
    ids=["RegressorChain", "MultiOutputRegressor"],
)
def test_regressor_detector_switches_between_regressorchain_and_multioutputregressor(
    use_regressor_chain, expected_type, n_features, n_elements, global_training_data
):
    """Test: With a flag, it switches to use RegressorChain or MultiOutputRegressor. By default, it uses RegressorChain."""
    X, y = global_training_data
    detector = RegressorDetector(
        use_regressor_chain=use_regressor_chain,
    )
    detector.fit(X, y)
    assert isinstance(detector.regressor, expected_type)


@pytest.mark.parametrize(
    "use_regressor_chain",
    [True, False],
    ids=["RegressorChain", "MultiOutputRegressor"],
)
def test_regressor_detector_can_set_dimensions_and_initialize_with_default_regressor(
    use_regressor_chain, n_features, n_elements, global_training_data
):
    """Test: Dimensions are inferred during fit. Based on these numbers, initialize RegressorChain/MultiOutputRegressor with base regressor (default: SVR)."""
    X, y = global_training_data
    detector = RegressorDetector(
        use_regressor_chain=use_regressor_chain,
    )
    detector.fit(X, y)
    assert detector.n_features == n_features
    assert detector.n_elements == n_elements
    assert isinstance(detector.regressor.estimator, SVR)


@pytest.mark.parametrize(
    "use_regressor_chain",
    [True, False],
    ids=["RegressorChain", "MultiOutputRegressor"],
)
def test_regressor_detector_fit_method(
    use_regressor_chain, n_features, n_elements, global_training_data
):
    """Test: fit method: Implement fitting. Input X is of shape (n_samples, n_features) and y is of shape (n_samples, n_elements) where each y is a continuous value from 0 to 1. If shape does not match, it should raise error."""
    X, y = global_training_data
    detector = RegressorDetector(
        use_regressor_chain=use_regressor_chain,
    )

    detector.fit(X, y)
    assert hasattr(detector.regressor, "estimators_")


def test_regressor_detector_fit_method_raises_errors(
    n_features, n_elements, global_training_data
):
    """Test error cases for fit method."""
    X, y = global_training_data
    detector = RegressorDetector()

    detector.fit(X, y)

    # Test error when y shape doesn't match n_elements
    y_wrong_elements = np.random.rand(X.shape[0], n_elements + 1).astype(np.float64)
    with pytest.raises(AssertionError):
        detector.fit(X, y_wrong_elements)

    # Test error when X and y have different number of samples
    X_wrong_samples = np.random.rand(X.shape[0] + 1, n_elements, n_features).astype(
        np.float64
    )
    with pytest.raises(AssertionError):
        detector.fit(X_wrong_samples, y)


@pytest.mark.parametrize(
    "use_regressor_chain",
    [True, False],
    ids=["RegressorChain", "MultiOutputRegressor"],
)
def test_regressor_detector_predict_method(
    use_regressor_chain,
    n_features,
    n_elements,
    global_training_data,
    global_test_data,
):
    """Test: predict method: For input X (shape: (batch_size, n_elements, n_features)), return continuous value array of shape (batch_size, n_elements). If shape does not match, it should raise error."""
    X_train, y_train = global_training_data
    X = global_test_data

    detector = RegressorDetector(
        use_regressor_chain=use_regressor_chain,
    )
    detector.fit(X_train, y_train)

    predictions = detector.predict(X)

    assert predictions.shape == (X.shape[0], n_elements)
    assert predictions.dtype == np.float64


def test_regressor_detector_predict_method_raises_error(
    n_features, n_elements, global_test_data
):
    """Test error case for predict method."""
    X = global_test_data

    detector = RegressorDetector()

    with pytest.raises(AssertionError, match=".*fitted.*"):
        detector.predict(X)


def test_regressor_detector_get_params_and_set_params_work(
    n_features, n_elements, global_training_data
):
    """Test: Check if get_params and set_params are working properly. With these methods, the model should be fully saved and loaded."""
    import pickle

    X, y = global_training_data
    detector = RegressorDetector()
    detector.fit(X, y)

    params = detector.get_params()
    assert "regressor" in params
    assert "use_regressor_chain" in params
    assert params["use_regressor_chain"] == detector.use_regressor_chain

    new_regressor = Ridge()
    new_use_regressor_chain = False

    detector.set_params(
        regressor=new_regressor,
        use_regressor_chain=new_use_regressor_chain,
    )

    assert detector.use_regressor_chain == new_use_regressor_chain

    updated_params = detector.get_params()
    assert updated_params["use_regressor_chain"] == new_use_regressor_chain


def test_regressor_detector_save_and_load(
    n_features, n_elements, global_training_data, global_test_data
):
    """Test save and load functionality."""
    import pickle

    X_train, y_train = global_training_data
    X_test = global_test_data

    detector_fitted = RegressorDetector()
    detector_fitted.fit(X_train, y_train)

    saved = pickle.dumps(detector_fitted)
    detector_loaded = pickle.loads(saved)

    assert detector_loaded.n_features == detector_fitted.n_features
    assert detector_loaded.n_elements == detector_fitted.n_elements
    assert detector_loaded.use_regressor_chain == detector_fitted.use_regressor_chain

    predictions_original = detector_fitted.predict(X_test)
    predictions_loaded = detector_loaded.predict(X_test)

    np.testing.assert_array_almost_equal(
        predictions_original, predictions_loaded, decimal=5
    )


@pytest.mark.parametrize(
    "regressor",
    [
        Ridge(random_state=42),
        Lasso(max_iter=100, random_state=42),
    ],
    ids=["Ridge", "Lasso"],
)
def test_regressor_detector_integration_with_different_regressors(
    regressor, n_features, n_elements, global_training_data, global_test_data
):
    """Test: Integration test with different base regressors: Ridge, and Lasso. Try to keep the test minimal and deterministic, such that it does not take too much resource to run."""
    X_train, y_train = global_training_data
    X_test = global_test_data

    detector = RegressorDetector(regressor=regressor)
    detector.fit(X_train, y_train)

    predictions = detector.predict(X_test)

    assert predictions.shape == (X_test.shape[0], n_elements)
    assert predictions.dtype == np.float64
    assert np.all(np.isfinite(predictions))


@pytest.fixture
def simple_pipeline_data():
    """Simple arbitrary test data for pipeline verification."""
    n_features = 2
    n_elements = 3
    n_samples = 10
    X_train_flat = np.array(
        [
            [0.1, 0.2],
            [0.3, 0.4],
            [0.5, 0.6],
            [0.7, 0.8],
            [0.9, 1.0],
            [1.1, 1.2],
            [1.3, 1.4],
            [1.5, 1.6],
            [1.7, 1.8],
            [1.9, 2.0],
        ],
        dtype=np.float64,
    )
    X_train = X_train_flat.reshape(n_samples, 1, n_features).repeat(n_elements, axis=1)
    y_train = np.array(
        [
            [0.0, 0.1, 0.2],
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
            [0.3, 0.4, 0.5],
            [0.4, 0.5, 0.6],
            [0.5, 0.6, 0.7],
            [0.6, 0.7, 0.8],
            [0.7, 0.8, 0.9],
            [0.8, 0.9, 1.0],
            [0.9, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    X_test_flat = np.array([[0.5, 0.5], [1.0, 1.0], [1.5, 1.5]], dtype=np.float64)
    X_test = X_test_flat.reshape(3, 1, n_features).repeat(n_elements, axis=1)
    return n_features, n_elements, X_train, y_train, X_test


@pytest.mark.parametrize(
    "use_regressor_chain",
    [True, False],
    ids=["RegressorChain", "MultiOutputRegressor"],
)
def test_regressor_detector_pipeline_with_simple_test_data(
    use_regressor_chain, simple_pipeline_data
):
    """Test: Prepare simple arbitrary test data to verify the pipeline."""
    n_features, n_elements, X_train, y_train, X_test = simple_pipeline_data

    detector = RegressorDetector(
        use_regressor_chain=use_regressor_chain,
    )

    detector.fit(X_train, y_train)
    predictions = detector.predict(X_test)

    assert predictions.shape == (X_test.shape[0], n_elements)
    assert predictions.dtype == np.float64
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= -1.0) and np.all(predictions <= 2.0)
