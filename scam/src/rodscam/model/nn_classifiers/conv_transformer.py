import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
from .base import NNDetectorBase


class ConvTransformerDetector(NNDetectorBase):
    """Convolution transformer-based contact detector."""

    METHOD_NAME: str = "ConvTransformer"

    def __init__(
        self, hidden_dim=128, num_heads=4, num_layers=3, *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

    def _get_subclass_hyperparameters(self) -> dict:
        """Get subclass-specific hyperparameters for logging."""
        return {
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
        }

    def _create_network(self, X: NDArray[np.float64]) -> torch.nn.Module:
        """Create the convolution transformer network."""
        N, L, C = X.shape
        return ConvTransformerModel(
            in_channels=C, hidden_dim=self.hidden_dim, num_heads=self.num_heads, num_layers=self.num_layers
        )


class ConvTransformerModel(nn.Module):
    def __init__(self, in_channels, hidden_dim, num_heads, num_layers):
        super().__init__()

        # Local convolutional frontend
        self.conv_in = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
        )

        # Transformer encoder (global context)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. Per-index classifier
        self.classifier = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, x):
        # x: (B, C, L)
        x = self.conv_in(x)  # (B, hidden, L)

        # Transformer expects (B, L, hidden)
        x = x.permute(0, 2, 1)
        x = self.transformer(x)

        # back to (B, hidden, L)
        x = x.permute(0, 2, 1)

        logits = self.classifier(x)  # (B, 1, L)
        logits = logits.squeeze(1)  # (B, L)

        return logits
