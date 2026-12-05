import pytest
import numpy as np
import inspect

pytest.importorskip("torch")

import torch
from rodscam.model.nn_classifiers import loss
from rodscam.model.nn_classifiers.loss import (
    BCEWithLogitsLoss,
    SpatialSmoothness,
    L1PenaltyOnProbability,
    ConsistencyLossForGlobalContext,
)


def test_bce_with_logits_loss_accepts_correct_shapes():
    """Test that BCEWithLogitsLoss accepts logits and targets with shape (N, L)."""
    N, L = 10, 5
    logits = torch.randn(N, L)
    targets = torch.randint(0, 2, (N, L)).float()

    loss = BCEWithLogitsLoss(logits, targets)

    # Loss should be a scalar (0-dimensional tensor or Python float)
    assert isinstance(loss, (torch.Tensor, float))
    if isinstance(loss, torch.Tensor):
        assert loss.dim() == 0  # Scalar tensor
    assert loss.item() >= 0  # Loss should be non-negative


def test_spatial_smoothness_accepts_correct_shapes():
    """Test that SpatialSmoothness accepts logits with shape (N, L)."""
    N, L = 10, 5
    logits = torch.randn(N, L)

    loss = SpatialSmoothness(logits)

    # Loss should be a scalar (0-dimensional tensor or Python float)
    assert isinstance(loss, (torch.Tensor, float))
    if isinstance(loss, torch.Tensor):
        assert loss.dim() == 0  # Scalar tensor
    assert loss.item() >= 0  # Loss should be non-negative


def test_l1_penalty_on_probability_accepts_correct_shapes():
    """Test that L1PenaltyOnProbability accepts logits with shape (N, L)."""
    N, L = 10, 5
    logits = torch.randn(N, L)

    loss = L1PenaltyOnProbability(logits)

    # Loss should be a scalar (0-dimensional tensor or Python float)
    assert isinstance(loss, (torch.Tensor, float))
    if isinstance(loss, torch.Tensor):
        assert loss.dim() == 0  # Scalar tensor
    assert loss.item() >= 0  # Loss should be non-negative


def test_consistency_loss_for_global_context_accepts_correct_shapes():
    """Test that ConsistencyLossForGlobalContext accepts logits and targets with shape (N, L)."""
    N, L = 10, 5
    logits = torch.randn(N, L)
    targets = torch.randint(0, 2, (N, L)).float()

    loss = ConsistencyLossForGlobalContext(logits, targets)

    # Loss should be a scalar (0-dimensional tensor or Python float)
    assert isinstance(loss, (torch.Tensor, float))
    if isinstance(loss, torch.Tensor):
        assert loss.dim() == 0  # Scalar tensor
    assert loss.item() >= 0  # Loss should be non-negative


def test_all_loss_functions_are_addable():
    """Test that all loss functions return scalar values that can be added together."""
    N, L = 10, 5
    logits = torch.randn(N, L)
    targets = torch.randint(0, 2, (N, L)).float()

    # Get all loss functions from the module
    loss_functions = []
    for name, obj in inspect.getmembers(loss):
        if inspect.isfunction(obj) and not name.startswith("_"):
            loss_functions.append((name, obj))

    # Collect all loss values
    loss_values = []
    for name, loss_func in loss_functions:
        # Try to call with appropriate arguments
        try:
            if name == "BCEWithLogitsLoss" or name == "ConsistencyLossForGlobalContext":
                loss_val = loss_func(logits, targets)
            else:
                # Other loss functions only take logits
                loss_val = loss_func(logits)
            loss_values.append(loss_val)
        except Exception as e:
            pytest.fail(f"Failed to call {name}: {e}")

    # Verify all losses are scalars
    for i, (name, _) in enumerate(loss_functions):
        loss_val = loss_values[i]
        assert isinstance(loss_val, torch.Tensor), f"{name} should return torch.Tensor"
        assert loss_val.dim() == 0, (
            f"{name} should return scalar (0-dimensional tensor)"
        )

    # Test that losses can be added together
    total_loss = sum(loss_values)
    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.dim() == 0, "Sum of losses should be scalar"
