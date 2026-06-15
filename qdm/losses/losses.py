"""
Loss Functions for QDM-Emotion

L_total = lambda_1 * L_class + lambda_2 * L_agree + lambda_3 * L_reg

Every term corresponds to a specific equation in the paper:
- L_class: eq. (24) — cross-entropy on density matrix diagonal
- L_agree: eq. (25) — agreement regularization for learned phases
- L_reg:   eq. (26) — spurious coherence penalty
"""

import torch
import torch.nn as nn
from typing import Dict


class QDMLoss(nn.Module):
    """Combined loss for QDM-Emotion training."""

    def __init__(
        self,
        lambda_class: float = 1.0,
        lambda_agree: float = 0.1,
        lambda_reg: float = 0.01,
        coherence_max: float = 2.0,
    ):
        super().__init__()
        self.lambda_class = lambda_class
        self.lambda_agree = lambda_agree
        self.lambda_reg = lambda_reg
        self.coherence_max = coherence_max
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            model_output: dict from QDMEmotionModel.forward()
            targets: [batch] — integer class labels

        Returns dict with:
            'total': scalar — combined loss
            'class': scalar — classification loss
            'agree': scalar — agreement regularization
            'reg':   scalar — coherence regularization
        """
        predictions = model_output["predictions"]  # [batch, d]
        coherence = model_output["coherence"]  # [batch]
        agree_loss = model_output["agreement_loss"]  # scalar

        # L_class: cross-entropy on diagonal probabilities
        # predictions are already probabilities (from rho diagonal)
        # CE expects logits, so we use log + nll, or just use
        # negative log-likelihood directly
        log_probs = torch.log(predictions.clamp(min=1e-8))
        l_class = nn.functional.nll_loss(log_probs, targets)

        # L_agree: from density matrix layer (eq. 25)
        l_agree = agree_loss

        # L_reg: penalize excessive coherence (eq. 26)
        # max(0, C - C_max)^2, averaged over batch
        excess = torch.relu(coherence - self.coherence_max)
        l_reg = (excess**2).mean()

        # Combined
        total = (
            self.lambda_class * l_class
            + self.lambda_agree * l_agree
            + self.lambda_reg * l_reg
        )

        return {
            "total": total,
            "class": l_class.detach(),
            "agree": l_agree.detach(),
            "reg": l_reg.detach(),
        }
