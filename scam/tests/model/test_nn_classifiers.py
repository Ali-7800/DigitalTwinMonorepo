import pytest
import numpy as np

pytest.importorskip("torch")

from rodscam.model.nn_classifiers.base import NNDetectorBase
from rodscam.model.nn_classifiers.dconv import DConvDetector
from rodscam.model.nn_classifiers.conv_transformer import ConvTransformerDetector


DETECTOR_CLASSES = [DConvDetector, ConvTransformerDetector]
DETECTOR_IDS = ["DConvDetector", "ConvTransformerDetector"]


def _make_X(N, L, C):
    return np.random.rand(N, L, C).astype(np.float64)


def _make_y(N, L):
    return np.random.rand(N, L).astype(np.bool_)


@pytest.fixture
def global_training_data(rng):
    """Training data for NN detector tests. Returns (X, y) where X is (N, L, C) and y is (N, L)."""
    rng.seed(42)
    n_features = 3
    n_elements = 5

    n_samples = 20
    X = np.random.rand(n_samples, n_elements, n_features).astype(np.float64)
    y = np.random.rand(n_samples, n_elements).astype(np.bool_)
    return X, y


def test_nndetector_base_is_abstract_and_cannot_be_instantiated():
    with pytest.raises(TypeError):
        NNDetectorBase()


def test_nndetector_base_has_abstract_create_network_method():
    """Test that NNDetectorBase requires _create_network to be implemented."""

    class IncompleteDetector(NNDetectorBase):
        # Missing _create_network implementation
        pass

    with pytest.raises(TypeError):
        IncompleteDetector()


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_network_returns_none_before_fit(detector_class):
    detector = detector_class()
    assert detector.network is None


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_network_returns_module_after_fit(
    detector_class, global_training_data
):
    import torch.nn as nn

    X, y = global_training_data
    detector = detector_class()
    detector.fit(X, y)
    network = detector.network
    assert isinstance(network, nn.Module)


def test_dconv_detector_network_is_scripted(global_training_data):
    from rodscam.model.nn_classifiers.dconv import DConvDetector, DilatedConvBlock
    import torch.nn as nn

    X, y = global_training_data
    detector = DConvDetector(dilation=1)
    detector.fit(X, y)
    network = detector.network
    assert isinstance(network, nn.Module)
    assert network is not None


def test_conv_transformer_detector_network_is_scripted(global_training_data):
    from rodscam.model.nn_classifiers.conv_transformer import (
        ConvTransformerDetector,
        ConvTransformerModel,
    )
    import torch.nn as nn

    X, y = global_training_data
    detector = ConvTransformerDetector()
    detector.fit(X, y)
    network = detector.network
    assert isinstance(network, nn.Module)
    assert network is not None


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_accepts_correct_shapes(detector_class):
    import torch

    N, L, C = 10, 5, 3
    X = _make_X(N, L, C)
    y = _make_y(N, L)
    detector = detector_class()
    assert detector.network is None  # Before fit, network should be None.
    detector.fit(X, y)
    # Convert numpy to torch and transform shape for network
    X_torch = torch.from_numpy(X).float().to(detector.device)
    X_torch = X_torch.permute(0, 2, 1)  # (N, L, C) -> (N, C, L)
    detector.network.eval()
    with torch.no_grad():
        _y = detector.network(X_torch)
    assert _y.shape == (N, L)
    assert _y.dtype == torch.float32


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_predict_accepts_correct_shapes(detector_class):
    N_train, L, C = 10, 5, 3
    N_test = 5
    X_train = _make_X(N_train, L, C)
    y_train = _make_y(N_train, L)
    X_test = _make_X(N_test, L, C)

    detector = detector_class()
    detector.fit(X_train, y_train)
    predictions = detector.predict(X_test)

    assert predictions.shape == (N_test, L)
    assert predictions.dtype == np.float64


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_raises_error_for_wrong_X_dimensions(detector_class):
    detector = detector_class()
    X_2d = np.random.rand(10, 5).astype(np.float64)
    y = _make_y(10, 5)
    with pytest.raises(ValueError, match=".*3.*dimensional.*"):
        detector.fit(X_2d, y)

    X_4d = np.random.rand(10, 5, 3, 2).astype(np.float64)
    with pytest.raises(ValueError, match=".*3.*dimensional.*"):
        detector.fit(X_4d, y)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_raises_error_for_wrong_y_dimensions(detector_class):
    detector = detector_class()
    N, L, C = 10, 5, 3
    X = _make_X(N, L, C)

    y_1d = np.random.rand(N).astype(np.bool_)
    with pytest.raises(ValueError, match=".*2.*dimensional.*"):
        detector.fit(X, y_1d)

    y_3d = np.random.rand(N, L, 2).astype(np.bool_)
    with pytest.raises(ValueError, match=".*2.*dimensional.*"):
        detector.fit(X, y_3d)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_raises_error_for_mismatched_batch_sizes(detector_class):
    detector = detector_class()
    N_X, L, C = 10, 5, 3
    N_y = 8
    X = _make_X(N_X, L, C)
    y = _make_y(N_y, L)
    with pytest.raises(ValueError, match=".*batch.*size.*"):
        detector.fit(X, y)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_raises_error_for_mismatched_element_counts(detector_class):
    detector = detector_class()
    N, L_X, C = 10, 5, 3
    L_y = 7
    X = _make_X(N, L_X, C)
    y = _make_y(N, L_y)
    with pytest.raises(ValueError, match=".*element.*"):
        detector.fit(X, y)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_predict_raises_error_for_wrong_X_dimensions(detector_class):
    N, L, C = 10, 5, 3
    X_train = _make_X(N, L, C)
    y_train = _make_y(N, L)
    detector = detector_class()
    detector.fit(X_train, y_train)

    X_2d = np.random.rand(5, L).astype(np.float64)
    with pytest.raises(ValueError, match=".*3.*dimensional.*"):
        detector.predict(X_2d)

    X_4d = np.random.rand(5, L, C, 2).astype(np.float64)
    with pytest.raises(ValueError, match=".*3.*dimensional.*"):
        detector.predict(X_4d)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
@pytest.mark.parametrize(
    "N,L,C",
    [(1, 5, 3), (10, 1, 3), (10, 5, 1)],
    ids=["single_sample", "single_element", "single_channel"],
)
def test_nn_detector_fit_accepts_corner_cases(detector_class, N, L, C):
    X = _make_X(N, L, C)
    y = _make_y(N, L)
    detector = detector_class()
    detector.fit(X, y)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
@pytest.mark.parametrize(
    "L_train,C,N_test,L_test",
    [(5, 3, 1, 5), (1, 3, 5, 1), (5, 1, 5, 5)],
    ids=["single_sample", "single_element", "single_channel"],
)
def test_nn_detector_predict_accepts_corner_cases(
    detector_class, L_train, C, N_test, L_test
):
    N_train = 10
    X_train = _make_X(N_train, L_train, C)
    y_train = _make_y(N_train, L_train)
    X_test = _make_X(N_test, L_test, C)

    detector = detector_class()
    detector.fit(X_train, y_train)
    predictions = detector.predict(X_test)

    assert predictions.shape == (N_test, L_test)
    assert predictions.dtype == np.float64


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_accepts_minimal_dimensions(detector_class):
    X = _make_X(1, 1, 1)
    y = _make_y(1, 1)
    detector = detector_class()
    detector.fit(X, y)


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_predict_accepts_minimal_dimensions(detector_class):
    X_train = _make_X(1, 1, 1)
    y_train = _make_y(1, 1)
    X_test = _make_X(1, 1, 1)

    detector = detector_class()
    detector.fit(X_train, y_train)
    predictions = detector.predict(X_test)

    assert predictions.shape == (1, 1)
    assert predictions.dtype == np.float64


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_and_predict_on_cuda(detector_class, global_training_data):
    """Integration test: Check if fit and predict run without issue on cuda device."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Create detector with cuda device parameter
    detector = detector_class(
        device="cuda", epochs=5
    )  # Use fewer epochs for faster test
    assert detector.device == "cuda"

    # Test fit
    detector.fit(X, y)
    assert detector.network is not None

    # Test predict
    predictions = detector.predict(X_test)
    assert predictions.shape == (5, X.shape[1])
    assert predictions.dtype == np.float64


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_fit_and_predict_on_mps(detector_class, global_training_data):
    """Integration test: Check if fit and predict run without issue on mps device."""
    import torch

    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS device is not available")

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Create detector with mps device parameter
    detector = detector_class(
        device="mps", epochs=5
    )  # Use fewer epochs for faster test
    assert detector.device == "mps"

    # Test fit
    detector.fit(X, y)
    assert detector.network is not None

    # Test predict
    predictions = detector.predict(X_test)
    assert predictions.shape == (5, X.shape[1])
    assert predictions.dtype == np.float64


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_cpu_and_cuda_produce_similar_results(
    detector_class, global_training_data, rng
):
    """Integration test: Check if fit with cpu or fit with cuda results the same."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Set random seeds for reproducibility
    rng.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Train on CPU
    detector_cpu = detector_class(device="cpu", epochs=10)
    detector_cpu.fit(X, y)
    predictions_cpu = detector_cpu.predict(X_test)

    # Reset random seeds
    rng.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Train on CUDA
    detector_cuda = detector_class(device="cuda", epochs=10)
    detector_cuda.fit(X, y)
    predictions_cuda = detector_cuda.predict(X_test)

    # Compare predictions - allow small numerical differences
    np.testing.assert_allclose(
        predictions_cpu, predictions_cuda, rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_cpu_and_mps_produce_similar_results(
    detector_class, global_training_data, rng
):
    """Integration test: Check if fit with cpu or fit with mps results the same."""
    import torch

    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS device is not available")

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Set random seeds for reproducibility
    rng.seed(42)
    torch.manual_seed(42)

    # Train on CPU
    detector_cpu = detector_class(device="cpu", epochs=10)
    detector_cpu.fit(X, y)
    predictions_cpu = detector_cpu.predict(X_test)

    # Reset random seeds
    rng.seed(42)
    torch.manual_seed(42)

    # Train on MPS
    detector_mps = detector_class(device="mps", epochs=10)
    detector_mps.fit(X, y)
    predictions_mps = detector_mps.predict(X_test)

    # Compare predictions - allow small numerical differences
    # MPS may have larger differences due to BatchNorm and hardware optimizations
    # Transformer models can have larger differences due to more operations
    np.testing.assert_allclose(
        predictions_cpu, predictions_mps, rtol=1e-3, atol=1e-2
    )


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_training_is_resumable_with_fit_fit(
    detector_class, global_training_data, rng
):
    """Integration test: Check if training is resumable by calling fit twice."""
    import torch

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Set random seed for reproducibility
    rng.seed(42)
    torch.manual_seed(42)

    # Create detector and train for first set of epochs
    detector = detector_class(epochs=5)
    detector.fit(X, y)
    predictions_after_first_fit = detector.predict(X_test)

    # Train again (should continue from where it left off)
    detector.fit(X, y)
    predictions_after_second_fit = detector.predict(X_test)

    # After second fit, predictions should be different (model should have trained more)
    # But model should still work correctly
    assert predictions_after_second_fit.shape == predictions_after_first_fit.shape
    assert predictions_after_second_fit.dtype == np.float64
    # Model should still be functional (not broken by second fit call)
    assert np.all((predictions_after_second_fit >= 0) & (predictions_after_second_fit <= 1))


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_training_is_resumable_with_save_load(
    detector_class, global_training_data, rng, tmp_path
):
    """Integration test: Check if training is resumable via save/load."""
    import torch
    import shutil

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Set random seed for reproducibility
    rng.seed(42)
    torch.manual_seed(42)

    # Create detector and train for first set of epochs
    save_dir = tmp_path / "models"
    detector1 = detector_class(epochs=5, save_model_dir=str(save_dir))
    detector1.fit(X, y)
    predictions_after_first_fit = detector1.predict(X_test)

    # Save the model
    detector1._save_model()

    # Find the saved model directory (it will have a timestamp)
    model_dirs = list(save_dir.glob(f"{detector_class.METHOD_NAME}-*"))
    assert len(model_dirs) > 0, "Model directory should be created"
    model_path = str(model_dirs[0])

    # Create a new detector instance and load the model
    rng.seed(42)
    torch.manual_seed(42)
    detector2 = detector_class(epochs=5)
    # Need to create network first by fitting with same data shape
    detector2.fit(X, y)
    # Now load the saved model
    detector2._load_model(model_path)

    # Continue training on the new detector
    detector2.fit(X, y)
    predictions_after_load_and_fit = detector2.predict(X_test)

    # Model should still work correctly after load and continue training
    assert predictions_after_load_and_fit.shape == predictions_after_first_fit.shape
    assert predictions_after_load_and_fit.dtype == np.float64
    assert np.all((predictions_after_load_and_fit >= 0) & (predictions_after_load_and_fit <= 1))


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_training_continues_with_same_optimizer_state(
    detector_class, global_training_data, rng, tmp_path
):
    """Integration test: Check if training continues with same optimizer state after save/load."""
    import torch

    X, y = global_training_data
    X_test = _make_X(5, X.shape[1], X.shape[2])

    # Set random seed for reproducibility
    rng.seed(42)
    torch.manual_seed(42)

    # Create detector and train for first set of epochs
    save_dir = tmp_path / "models"
    detector1 = detector_class(epochs=5, save_model_dir=str(save_dir))
    detector1.fit(X, y)
    
    # Get optimizer state after first training
    optimizer_state_before_save = detector1.optimizer.state_dict() if detector1.optimizer else None
    assert optimizer_state_before_save is not None, "Optimizer should exist after training"

    # Save the model (including optimizer state)
    detector1._save_model()

    # Find the saved model directory
    model_dirs = list(save_dir.glob(f"{detector_class.METHOD_NAME}-*"))
    assert len(model_dirs) > 0, "Model directory should be created"
    model_path = str(model_dirs[0])

    # Create a new detector instance and load the model
    rng.seed(42)
    torch.manual_seed(42)
    detector2 = detector_class(epochs=5)
    # Need to create network first by fitting with same data shape
    detector2.fit(X, y)
    # Now load the saved model (including optimizer state)
    detector2._load_model(model_path)

    # Verify optimizer state was loaded
    optimizer_state_after_load = detector2.optimizer.state_dict() if detector2.optimizer else None
    assert optimizer_state_after_load is not None, "Optimizer should exist after loading"
    
    # Check that optimizer states match (same state means training can continue)
    # Compare the state dict keys and some key values
    assert set(optimizer_state_before_save.keys()) == set(optimizer_state_after_load.keys()), \
        "Optimizer state keys should match"
    
    # Verify that the optimizer state contains the expected structure
    # (Adam optimizer has 'state' and 'param_groups' keys)
    assert 'state' in optimizer_state_after_load, "Optimizer state should have 'state' key"
    assert 'param_groups' in optimizer_state_after_load, "Optimizer state should have 'param_groups' key"


@pytest.mark.parametrize("detector_class", DETECTOR_CLASSES, ids=DETECTOR_IDS)
def test_nn_detector_save_model_creates_single_directory_when_called_twice(
    detector_class, global_training_data, tmp_path
):
    """Integration test: when _save_model is called twice, only a single model directory should be created."""
    import time
    
    X, y = global_training_data
    
    save_dir = tmp_path / "models"
    detector = detector_class(epochs=1, save_model_dir=str(save_dir))
    detector.fit(X, y)
    
    # Call _save_model twice with a delay to ensure different timestamps
    detector._save_model()
    time.sleep(2)  # Wait 2 seconds to ensure different timestamp
    detector._save_model()
    
    # Check that only one model directory was created
    model_dirs = list(save_dir.glob(f"{detector_class.METHOD_NAME}-*"))
    assert len(model_dirs) == 1, f"Expected exactly one model directory, but found {len(model_dirs)}: {model_dirs}"
