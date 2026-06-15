"""
Modality-Specific Emotion Prediction Heads

Simple MLPs that map frozen feature vectors to emotion probability distributions.
Intentionally lightweight — the novelty is in the density matrix layer, not here.
"""

import torch
import torch.nn as nn


class ModalityHead(nn.Module):
    """Two-layer MLP: feature_dim -> hidden1 -> hidden2 -> num_classes."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        hidden_dim2: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, input_dim] — frozen feature vector

        Returns:
            probs: [batch, num_classes] — softmax probabilities
        """
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)
