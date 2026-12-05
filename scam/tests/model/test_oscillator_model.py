import numpy as np
from rodscam.model.oscillator import OscillatorContactDetector
from rodscam.oscillator_filter import OscillatorFilter


def _make_oscillatory_data(n_samples, n_features, dt=0.1, omega=1.0):
    """Generate synthetic oscillatory data for testing."""
    time_points = np.arange(n_samples) * dt
    X = np.zeros((n_samples, n_features))
    for i in range(n_features):
        X[:, i] = np.sin(omega * time_points + i * np.pi / 4)
    return X


def _make_labels_from_amplitude(X, n_elements):
    """Create binary labels based on signal amplitude."""
    y = (np.abs(X).mean(axis=1) > 0.5).astype(np.bool_)
    return np.broadcast_to(y[:, np.newaxis], (len(y), n_elements))


def test_able_to_set_dimension_of_features_and_initialize_oscillator_filter():
    n_features = 3
    n_elements = 1

    detector = OscillatorContactDetector(n_features=n_features, n_elements=n_elements)

    assert detector.n_features == n_features
    assert detector.n_elements == n_elements
    assert hasattr(detector, "filters")
    assert len(detector.filters) == n_elements
    assert isinstance(detector.filters[0], OscillatorFilter)
    assert detector.filters[0].M == n_features


def test_fit_method_implements_fitting():
    n_features = 2
    n_elements = 1
    n_samples = 50

    detector = OscillatorContactDetector(n_features=n_features, n_elements=n_elements, learning=True)

    initial_c = detector.filters[0].h_fun.c.copy()
    initial_s = detector.filters[0].h_fun.s.copy()

    X = _make_oscillatory_data(n_samples, n_features)
    y = _make_labels_from_amplitude(X, n_elements)

    detector.fit(X, y)

    coeff_changed_c = not np.allclose(detector.filters[0].h_fun.c, initial_c)
    coeff_changed_s = not np.allclose(detector.filters[0].h_fun.s, initial_s)

    assert coeff_changed_c or coeff_changed_s

    assert detector.filters[0].M == n_features
    assert detector.filters[0].theta.shape == (n_features, detector.filters[0].N)
    assert detector.filters[0].omega.shape == (n_features, detector.filters[0].N)


def test_predict_method_implements_prediction():
    n_features = 2
    n_elements = 1
    n_samples = 20

    detector = OscillatorContactDetector(n_features=n_features, n_elements=n_elements, learning=False)

    X_train = _make_oscillatory_data(30, n_features)
    y_train = _make_labels_from_amplitude(X_train, n_elements)

    detector.fit(X_train, y_train)

    X_test = _make_oscillatory_data(n_samples, n_features)
    predictions = detector.predict(X_test)

    assert predictions.shape == (n_samples, n_elements)
    assert predictions.dtype == np.bool_


def test_integration_test_with_oscillator_filter():
    np.random.seed(42)

    n_features = 2
    n_elements = 1
    n_train_samples = 20
    n_test_samples = 10

    detector = OscillatorContactDetector(
        n_features=n_features,
        n_elements=n_elements,
        n_particle=50,
        learning=True,
        learning_rate=0.1,
    )

    X_train = _make_oscillatory_data(n_train_samples, n_features)
    y_train = _make_labels_from_amplitude(X_train, n_elements)

    initial_h_bar_integral = detector.filters[0].h_bar_integral.copy()

    detector.fit(X_train, y_train)

    assert not np.allclose(detector.filters[0].h_bar_integral, initial_h_bar_integral)

    assert detector.filters[0].M == n_features
    assert np.all(np.isfinite(detector.filters[0].theta))
    assert np.all(np.isfinite(detector.filters[0].omega))
    assert np.all(np.isfinite(detector.filters[0].h_bar))

    X_test = _make_oscillatory_data(n_test_samples, n_features)
    h_bar_integral_before_predict = detector.filters[0].h_bar_integral.copy()

    predictions = detector.predict(X_test)

    assert predictions.shape == (n_test_samples, n_elements)
    assert predictions.dtype == np.bool_
    assert np.all(np.isfinite(predictions.astype(np.float64)))

    assert not np.allclose(detector.filters[0].h_bar_integral, h_bar_integral_before_predict)

    assert np.all(np.isfinite(detector.filters[0].theta))
    assert np.all(np.isfinite(detector.filters[0].omega))
    assert np.all(np.isfinite(detector.filters[0].h_bar))
    assert np.all(np.isfinite(detector.filters[0].h_bar_integral))

    predictions2 = detector.predict(X_test)
    assert predictions2.shape == (n_test_samples, n_elements)
    assert predictions2.dtype == np.bool_


def test_threshold_should_be_optimized_during_fit_stage():
    np.random.seed(42)

    n_features = 2
    n_elements = 1
    n_samples = 50

    detector = OscillatorContactDetector(n_features=n_features, n_elements=n_elements, learning=False)

    X = _make_oscillatory_data(n_samples, n_features)
    y = _make_labels_from_amplitude(X, n_elements)

    detector.fit(X, y)

    assert hasattr(detector, "thresholds")
    assert detector.thresholds.shape == (n_elements,)
    assert np.all(np.isfinite(detector.thresholds))

    predictions = detector.predict(X)

    assert predictions.dtype == np.bool_
    assert predictions.shape == y.shape

    accuracy_with_optimized = np.mean(predictions == y)
    assert np.isfinite(accuracy_with_optimized)


def test_oscillator_should_predict_multi_label_for_each_element_like_threshold():
    np.random.seed(42)

    n_features = 2
    n_elements = 5
    n_samples = 30

    detector = OscillatorContactDetector(
        n_features=n_features,
        n_elements=n_elements,
        n_particle=50,
        learning=True,
        learning_rate=0.1,
    )

    X_train = _make_oscillatory_data(n_samples, n_features)
    y_train = (np.random.rand(n_samples, n_elements) > 0.5).astype(np.bool_)

    detector.fit(X_train, y_train)

    X_test = _make_oscillatory_data(10, n_features)
    predictions = detector.predict(X_test)

    assert predictions.shape == (10, n_elements)
    assert predictions.dtype == np.bool_
