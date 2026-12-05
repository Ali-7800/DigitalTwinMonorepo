"""Loss functions for neural network classifiers."""

import torch
import torch.nn as nn


def BCEWithLogitsLoss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Binary Cross Entropy with Logits loss.

    Automatically computes pos_weight for imbalanced datasets to balance the loss contribution.
    pos_weight = num_negative / num_positive to give equal weight to both classes.

    Parameters:
    -----------
    logits : torch.Tensor
        Logits tensor of shape (N, L) where N is batch size and L is number of elements.
    targets : torch.Tensor
        Target tensor of shape (N, L) with values in [0, 1] or bool.

    Returns:
    --------
    torch.Tensor
        Scalar loss value.
    """
    # Compute pos_weight for imbalanced datasets
    targets_flat = targets.flatten()
    num_positive = targets_flat.sum().float()
    num_negative = (targets_flat.numel() - num_positive).float()
    
    if num_positive == 0 or num_negative == 0:
        # Balanced or edge case, use equal weights
        pos_weight = None
    else:
        # pos_weight = num_negative / num_positive
        # This makes the loss contribution from positive samples equal to negative samples
        pos_weight = (num_negative / num_positive).to(targets.device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return criterion(logits, targets)


def SpatialSmoothness(logits: torch.Tensor) -> torch.Tensor:
    """
    Spatial smoothness loss that penalizes differences between neighboring elements.

    Parameters:
    -----------
    logits : torch.Tensor
        Logits tensor of shape (N, L) where N is batch size and L is number of elements.

    Returns:
    --------
    torch.Tensor
        Scalar loss value.
    """
    # Compute differences between adjacent elements along the spatial dimension (L)
    # logits[:, 1:] - logits[:, :-1] gives differences between consecutive elements
    diff = logits[:, 1:] - logits[:, :-1]
    # Return mean squared difference
    return torch.mean(diff**2)


def L1PenaltyOnProbability(logits: torch.Tensor) -> torch.Tensor:
    """
    L1 penalty on probability that encourages sparsity.

    Parameters:
    -----------
    logits : torch.Tensor
        Logits tensor of shape (N, L) where N is batch size and L is number of elements.

    Returns:
    --------
    torch.Tensor
        Scalar loss value (mean absolute value of probabilities).
    """
    # Convert logits to probabilities using sigmoid
    probabilities = torch.sigmoid(logits)
    # Return mean absolute value (L1 norm) of probabilities
    return torch.mean(torch.abs(probabilities))


def ConsistencyLossForGlobalContext(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """
    Consistency loss for global context that encourages prediction of global contact.

    Computes the local max (max over spatial dimension) of the output probabilities
    and compares it to the max of targets using MSE loss. This encourages the model
    to also predict global contact (whether there's any contact at all).

    Parameters:
    -----------
    logits : torch.Tensor
        Logits tensor of shape (N, L) where N is batch size and L is number of elements.
    targets : torch.Tensor
        Target tensor of shape (N, L) with values in [0, 1] or bool.

    Returns:
    --------
    torch.Tensor
        Scalar loss value (MSE between global predictions and global targets).
    """
    # Convert logits to probabilities
    probabilities = torch.sigmoid(logits)
    
    # Compute local max over spatial dimension (L) to get global contact prediction
    # Shape: (N, L) -> (N,)
    global_predictions = torch.max(probabilities, dim=1)[0]
    global_targets = torch.max(targets, dim=1)[0]
    
    # Compute MSE loss between global predictions and global targets
    mse_loss = torch.mean((global_predictions - global_targets) ** 2)
    return mse_loss
