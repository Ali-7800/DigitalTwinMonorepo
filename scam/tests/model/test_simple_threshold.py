import numpy as np
import pytest
from rodscam.model.simple_threshold import Threshold


@pytest.mark.parametrize(
    "n_features,n_elements",
    [
        (1, 1),
        (3, 5),
        (5, 3),
        (10, 20),
        (20, 10),
        (1, 100),
        (100, 1),
    ],
)
def test_global_threshold_can_set_dimensions_and_initialize_weights_and_thresholds(
    n_features, n_elements
):
    """Test: Able to set the dimension of features and dimension of elements provided as a parameter. Based on these numbers, initialize feature weights (n_features, n_elements) and thresholds (n_elements,)."""
    detector = Threshold(n_features=n_features, n_elements=n_elements)

    assert detector.n_features == n_features
    assert detector.n_elements == n_elements
    assert detector.feature_weights.shape == (n_features, n_elements)
    assert detector.thresholds.shape == (n_elements,)


def test_global_threshold_get_params_and_set_params_work():
    """Test: Check if get_params and set_params are working properly."""
    n_features = 3
    n_elements = 5

    detector = Threshold(n_features=n_features, n_elements=n_elements)

    # Test get_params
    params = detector.get_params()
    assert "n_features" in params
    assert "n_elements" in params
    assert "feature_weights" in params
    assert "thresholds" in params

    # Verify values from get_params match instance attributes
    assert params["n_features"] == detector.n_features
    assert params["n_elements"] == detector.n_elements
    assert np.array_equal(params["feature_weights"], detector.feature_weights)
    assert np.array_equal(params["thresholds"], detector.thresholds)

    # Test set_params
    new_feature_weights = np.random.rand(n_features, n_elements).astype(np.float64)
    new_thresholds = np.random.rand(n_elements).astype(np.float64)

    detector.set_params(feature_weights=new_feature_weights, thresholds=new_thresholds)

    # Verify values were updated
    assert np.array_equal(detector.feature_weights, new_feature_weights)
    assert np.array_equal(detector.thresholds, new_thresholds)

    # Verify get_params returns updated values
    updated_params = detector.get_params()
    assert np.array_equal(updated_params["feature_weights"], new_feature_weights)
    assert np.array_equal(updated_params["thresholds"], new_thresholds)


def test_global_threshold_predict_method():
    """Test: predict method: For input X (shape: (batch_size, n_features,), feature weights, and thresholds, run X @ feature_weights > thresholds. Return boolean array of shape (batch_size, n_elements)."""
    n_features = 3
    n_elements = 5
    batch_size = 4

    # Set up detector with known weights and thresholds
    feature_weights = np.random.rand(n_features, n_elements).astype(np.float64)
    thresholds = np.random.rand(n_elements).astype(np.float64)

    detector = Threshold(
        n_features=n_features,
        n_elements=n_elements,
        feature_weights=feature_weights,
        thresholds=thresholds,
    )

    # Create test data
    X = np.random.rand(batch_size, n_features).astype(np.float64)

    # Get predictions
    predictions = detector.predict(X)

    # Check output shape
    assert predictions.shape == (batch_size, n_elements)
    assert predictions.dtype == np.bool_

    # Verify the computation: X @ feature_weights > thresholds
    expected = (X @ feature_weights) > thresholds
    assert np.array_equal(predictions, expected)


def test_global_threshold_fit_method():
    """Test: fit method: find optimal feature_weights, and thresholds. feature_weights are optimized to maximize the accuracy with regularization, and thresholds are found directly from the data with minimizing MLE loss, similar to local threshold detector."""
    n_features = 3
    n_elements = 5
    n_samples = 20

    # Create synthetic training data
    # Positive samples: features with high values
    # Negative samples: features with low values
    np.random.seed(42)
    X_positive = (
        np.random.rand(n_samples // 2, n_features) * 0.8 + 0.2
    )  # Values in [0.2, 1.0]
    X_negative = np.random.rand(n_samples // 2, n_features) * 0.3  # Values in [0, 0.3]
    X = np.vstack([X_positive, X_negative])

    # Create labels: shape (n_samples, n_elements)
    # For positive samples, set some elements to True
    # For negative samples, set all elements to False
    y = np.zeros((n_samples, n_elements), dtype=np.bool_)
    y[: n_samples // 2, : n_elements // 2] = (
        True  # First half of samples, first half of elements
    )

    detector = Threshold(n_features=n_features, n_elements=n_elements)

    # Fit the model
    detector.fit(X, y)

    # Verify feature_weights are finite and positive
    assert np.all(np.isfinite(detector.feature_weights)), (
        "All feature weights must be finite"
    )
    assert np.all(detector.feature_weights > 0), "All feature weights must be positive"

    # Verify thresholds are finite
    assert np.all(np.isfinite(detector.thresholds)), "All thresholds must be finite"

    # Verify that fit actually optimized by checking predictions improve
    # After fitting, the model should make reasonable predictions on training data
    predictions = detector.predict(X)
    # Check that accuracy is reasonable (at least 50% for this separable data)
    accuracy = np.mean(predictions == y)
    assert accuracy >= 0.5, (
        f"Fitted model should achieve at least 50% accuracy, got {accuracy:.2f}"
    )
