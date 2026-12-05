from abc import ABC, abstractmethod
from datetime import datetime
from numpy.typing import NDArray
import os
import numpy as np
import torch
import torch.nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from ...detector_protocol import BaseContactDetector
from .loss import BCEWithLogitsLoss, SpatialSmoothness, L1PenaltyOnProbability


class NNDetectorBase(BaseContactDetector, ABC):
    """
    Abstract base class for neural network-based contact detectors.

    This class should not be instantiated directly. Subclasses must implement
    the required methods.
    """

    METHOD_NAME: str

    def __init__(
        self,
        *,
        detector_type: str = "model-based",
        epochs: int = 100,
        lr: float = 0.001,
        device: str = "cpu",
        tensorboard_log_dir: str | None = None,
        save_model_dir: str | None = None,
    ) -> None:
        super().__init__(detector_type=detector_type)
        self.epochs = epochs
        self.lr = lr
        self.optimizer = None
        self.device = device
        self._network = None
        self.tensorboard_log_dir = tensorboard_log_dir
        self.save_model_dir = save_model_dir
        self._writer = None
        self._hparams = None
        self._model_dir = None

    def _check_fit_shapes(self, X: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        """Check shape integrity for fit method."""
        if len(X.shape) != 3:
            raise ValueError(f"X must be 3-dimensional (N, L, C), got shape {X.shape}")
        if len(y.shape) != 2:
            raise ValueError(f"y must be 2-dimensional (N, L), got shape {y.shape}")

        N_X, L_X, C_X = X.shape
        N_y, L_y = y.shape

        if N_X != N_y:
            raise ValueError(
                f"X and y must have the same batch size, got {N_X} and {N_y}"
            )
        if L_X != L_y:
            raise ValueError(
                f"X and y must have the same number of elements, got {L_X} and {L_y}"
            )

    def _check_predict_shapes(self, X: NDArray[np.float64]) -> None:
        """Check shape integrity for predict method."""
        if len(X.shape) != 3:
            raise ValueError(f"X must be 3-dimensional (N, L, C), got shape {X.shape}")

    def _setup_optimizer(self) -> None:
        """Set up the optimizer for training. Should be called after network is initialized."""
        if self.network is None:
            raise ValueError("Network must be initialized before setting up optimizer")
        if self.optimizer is None:
            self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)

    def _get_subclass_hyperparameters(self) -> dict:
        """
        Get subclass-specific hyperparameters for logging.
        
        Subclasses can override this method to add their own hyperparameters.
        
        Returns:
        --------
        dict
            Dictionary of hyperparameter names and values.
        """
        return {}

    def _setup_tensorboard(self) -> None:
        """Set up TensorBoard writer if logging is enabled."""
        if self.tensorboard_log_dir is None:
            return
        if self._writer is None:
            # Create timestamped folder: MM-DD_HH-mm-ss
            timestamp = datetime.now().strftime("%y-%m-%d_%H-%M-%S")
            log_dir = f"{self.tensorboard_log_dir}/{self.METHOD_NAME}-{timestamp}"
            self._writer = SummaryWriter(log_dir=log_dir)
            
            # Store hyperparameters for later logging (after training completes)
            self._hparams = {
                "epochs": self.epochs,
                "lr": self.lr,
                "device": self.device,
                "detector_type": self.detector_type,
            }
            # Get subclass-specific hyperparameters
            subclass_hparams = self._get_subclass_hyperparameters()
            self._hparams.update(subclass_hparams)
            # self._writer.add_hparams(self._hparams, {}, run_name=".")

    def _save_model(self) -> None:
        """Save the trained model if save_model_dir is provided."""
        if self.save_model_dir is None:
            return
        if self._network is None:
            return

        # Use existing model directory if already created, otherwise create a new one
        if self._model_dir is None:
            # Create timestamped folder matching TensorBoard format
            timestamp = datetime.now().strftime("%y-%m-%d_%H-%M-%S")
            self._model_dir = f"{self.save_model_dir}/{self.METHOD_NAME}-{timestamp}"
        
        os.makedirs(self._model_dir, exist_ok=True)
        model_dir = self._model_dir

        # Save model state dict
        model_path = os.path.join(model_dir, "model.pt")
        torch.save(self._network.state_dict(), model_path)

        # Save optimizer state dict if available
        if self.optimizer is not None:
            optimizer_path = os.path.join(model_dir, "optimizer.pt")
            torch.save(self.optimizer.state_dict(), optimizer_path)

        # Save additional metadata
        metadata = {
            "epochs": self.epochs,
            "lr": self.lr,
            "device": self.device,
            "detector_type": self.detector_type,
        }
        metadata_path = os.path.join(model_dir, "metadata.pt")
        torch.save(metadata, metadata_path)

    def _load_model(self, path: str) -> None:
        """
        Load a saved model from the specified path.

        The path should point to a directory containing:
        - model.pt: Model state dict
        - optimizer.pt (optional): Optimizer state dict
        - metadata.pt (optional): Training metadata

        Parameters:
        -----------
        path : str
            Path to the directory containing saved model files.
        """
        model_path = os.path.join(path, "model.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Load metadata if available
        metadata_path = os.path.join(path, "metadata.pt")
        if os.path.exists(metadata_path):
            metadata = torch.load(metadata_path, map_location=self.device)
            # Update instance attributes from metadata
            self.epochs = metadata.get("epochs", self.epochs)
            self.lr = metadata.get("lr", self.lr)
            self.device = metadata.get("device", self.device)
            self.detector_type = metadata.get("detector_type", self.detector_type)

        # Load model state dict
        # Note: Network must be created first (via fit or manually)
        if self._network is None:
            raise ValueError(
                "Network must be initialized before loading. "
                "Call fit() first or create the network manually."
            )

        state_dict = torch.load(model_path, map_location=self.device)
        self._network.load_state_dict(state_dict)
        self._network.to(self.device)

        # Load optimizer state dict if available
        optimizer_path = os.path.join(path, "optimizer.pt")
        if os.path.exists(optimizer_path) and self.optimizer is not None:
            optimizer_state = torch.load(optimizer_path, map_location=self.device)
            self.optimizer.load_state_dict(optimizer_state)

    def fit(self, X: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        """Fit the model to training data using gradient descent."""
        self._check_fit_shapes(X, y)
        if self._network is None:
            self._network = self._create_network(X)
            self._network.to(self.device)
            self._setup_optimizer()
            self._setup_tensorboard()

        # Convert numpy arrays to torch tensors
        X_torch = torch.from_numpy(X).float().to(self.device)
        y_torch = torch.from_numpy(y).float().to(self.device)

        # Transform X from (N, L, C) to (B, C, L) for Conv1d
        X_torch = X_torch.permute(0, 2, 1)

        # Training loop
        self._network.train()
        # For batch size 1, BatchNorm needs eval mode
        if X.shape[0] == 1:
            self._network.eval()

        try:
            for epoch in tqdm(range(self.epochs), desc="Training"):
                self.optimizer.zero_grad()

                # Forward pass
                logits = self._network(X_torch)

                # Compute losses directly
                losses = self.loss_functions(logits, X_torch, y_torch)
                total_loss = sum(losses.values())

                total_loss.backward()
                self.optimizer.step()

                # Log losses to TensorBoard
                if self._writer is not None:
                    self._writer.add_scalar("Loss/Total", total_loss.item(), epoch)
                    for loss_name, loss_value in losses.items():
                        self._writer.add_scalar(f"Loss/{loss_name}", loss_value.item(), epoch)
                    # Flush periodically (every 10 epochs) or at the end to reduce I/O overhead
                    if (epoch + 1) % 10 == 0 or epoch == self.epochs - 1:
                        with torch.no_grad():
                            evaluation_results = self.evaluate_label(logits, X_torch, y_torch)
                        for key, value in evaluation_results.items():
                            self._writer.add_scalar(f"Evaluation/{key}", value.item(), epoch)

                        self._writer.flush()
                        self._save_model()

        finally:
            # Close TensorBoard writer to prevent resource leaks
            if self._writer is not None:
                self._writer.close()
                self._writer = None

            # Save model after training completes
            self._save_model()

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict contact for input data."""
        self._check_predict_shapes(X)
        if self._network is None:
            raise ValueError("Model must be fitted before calling predict()")

        # Convert numpy to torch tensor
        X_torch = torch.from_numpy(X).float().to(self.device)

        # Transform from (N, L, C) to (B, C, L) for Conv1d
        # X_torch: (N, L, C) -> permute to (N, C, L)
        X_torch = X_torch.permute(0, 2, 1)
        self._network.eval()
        with torch.no_grad():
            # Forward pass: network expects (B, C, L) and returns (B, L) logits
            logits = self._network(X_torch)
            probabilities = torch.sigmoid(logits)

        return probabilities.cpu().numpy().astype(np.float64)

    def loss_functions(
        self, logits: torch.Tensor, X: torch.Tensor, y: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return loss functions for training."""
        if self.network is None:
            raise ValueError("Model must be fitted before calling loss_functions()")

        # Compute various loss terms
        losses = {}
        losses["bce"] = BCEWithLogitsLoss(logits, y)
        losses["spatial_smoothness"] = SpatialSmoothness(logits)
        losses["l1_penalty"] = L1PenaltyOnProbability(logits)

        return losses

    def evaluate_label(
        self, logits: torch.Tensor, X: torch.Tensor, y: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Evaluate classification metrics using probability-based scores.

        Computes continuous scores based on probabilities:
        - TP-score: Sum of sigmoid(logits) for true labels (y=1). Higher is better.
        - FP-score: Sum of (1 - sigmoid(logits)) for false labels (y=0). Lower is better.
        - FN-score: Sum of sigmoid(logits) for true labels (y=1). Lower is better (complement of TP).

        Parameters:
        -----------
        logits : torch.Tensor
            Logits tensor of shape (N, L) where N is batch size and L is number of elements.
        X : torch.Tensor
            Input tensor (not used, kept for interface consistency).
        y : torch.Tensor
            Target tensor of shape (N, L) with values in [0, 1] or bool.

        Returns:
        --------
        dict[str, torch.Tensor]
            Dictionary containing:
            - "TP": TP-score (scalar) - sum of probabilities for true labels
            - "FP": FP-score (scalar) - sum of (1-probabilities) for false labels
            - "FN": FN-score (scalar) - same as TP-score (sum of probabilities for true labels)
        """
        # Convert logits to probabilities
        probabilities = torch.sigmoid(logits)
        targets = y.float()

        # Create masks for true and false labels
        false_mask = targets < 1e-4
        true_mask = ~false_mask

        p_score = probabilities[true_mask].mean()
        n_score = probabilities[false_mask].mean()

        return {
            "P-score": p_score,
            "N-score": n_score,
        }

    @property
    def network(self):
        """Return the neural network module (nn.Module)."""
        return self._network

    @abstractmethod
    def _create_network(self, X: NDArray[np.float64]) -> torch.nn.Module:
        """Create and return the neural network module based on input shape.

        Parameters:
        -----------
        X : NDArray[np.float64]
            Input data of shape (N, L, C) where N is batch size, L is number of elements, C is number of channels.

        Returns:
        --------
        torch.nn.Module
            The neural network module to use for training and prediction.
        """
        pass
