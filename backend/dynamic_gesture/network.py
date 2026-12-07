"""
PyTorch Recurrent Neural Network Architectures for Dynamic Gesture Recognition in Samvaad.

Implements GRU and LSTM sequence networks for temporal sign language classification.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicSignGRU(nn.Module):
    """
    Multi-layer Gated Recurrent Unit (GRU) for temporal gesture classification.
    """

    def __init__(
        self,
        input_size: int = 126,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GRU and classifier head.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size).

        Returns:
            torch.Tensor: Unnormalized class logits of shape (batch_size, num_classes).
        """
        gru_out, _ = self.gru(x)  # Shape (B, T, hidden_size)
        # Take the final temporal state
        last_step = gru_out[:, -1, :]  # Shape (B, hidden_size)
        logits = self.classifier(last_step)
        return logits


class DynamicSignLSTM(nn.Module):
    """
    Multi-layer Long Short-Term Memory (LSTM) for temporal gesture classification.
    """

    def __init__(
        self,
        input_size: int = 126,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through LSTM."""
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        logits = self.classifier(last_step)
        return logits


def create_dynamic_model(
    architecture: str = "gru",
    input_size: int = 126,
    hidden_size: int = 128,
    num_layers: int = 2,
    num_classes: int = 5,
    dropout: float = 0.2,
) -> nn.Module:
    """
    Factory to instantiate dynamic sequence models.

    Args:
        architecture: "gru" or "lstm".
    """
    arch = architecture.lower()
    if arch == "gru":
        return DynamicSignGRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
        )
    elif arch == "lstm":
        return DynamicSignLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown architecture '{architecture}'. Choose 'gru' or 'lstm'.")
