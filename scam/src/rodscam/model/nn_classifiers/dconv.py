import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
from .base import NNDetectorBase


class DConvDetector(NNDetectorBase):
    """Dilated convolution-based contact detector."""

    METHOD_NAME: str = "DilatedConv"

    def __init__(
        self, dilation=1, *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dilation = dilation

    def _get_subclass_hyperparameters(self) -> dict:
        """Get subclass-specific hyperparameters for logging."""
        return {"dilation": self.dilation}

    def _create_network(self, X: NDArray[np.float64]) -> torch.nn.Module:
        """Create the dilated convolution network."""
        N, L, C = X.shape
        return DilatedConvBlock(number_of_length=L, channels=C, dilation=self.dilation)


class DilatedConvBlock(nn.Module):
    def __init__(self, number_of_length, channels, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                channels, channels*4, kernel_size=3, padding=dilation, dilation=dilation
            ),
            nn.ReLU(),
            nn.BatchNorm1d(channels*4),
            nn.Conv1d(
                channels*4, channels, kernel_size=3, padding=dilation, dilation=dilation
            ),
            nn.ReLU(),
            nn.BatchNorm1d(channels),
        )
        self.classifier = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        logits = x + self.block(x)
        logits = self.classifier(logits)
        logits = logits.squeeze(1)
        return logits
