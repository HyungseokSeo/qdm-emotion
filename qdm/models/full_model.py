"""
Full QDM-Emotion Model

Combines modality-specific heads with the density matrix construction layer.
Input: pre-extracted features (audio, visual, text).
Output: class predictions (diagonal of rho), coherence, full density matrix.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple

from .heads import ModalityHead
from .density_matrix import DensityMatrixLayer


class QDMEmotionModel(nn.Module):
    """
    End-to-end model:
        features -> MLP heads -> probability vectors -> density matrix -> predictions
    """

    def __init__(
        self,
        audio_dim: int = 1024,
        visual_dim: int = 512,
        text_dim: int = 384,
        num_classes: int = 4,
        hidden_dim: int = 256,
        hidden_dim2: int = 128,
        dropout: float = 0.3,
        use_learned_phases: bool = True,
        phase_init: str = "uniform",
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_modalities = 3

        # Modality-specific heads
        self.audio_head = ModalityHead(audio_dim, num_classes, hidden_dim, hidden_dim2, dropout)
        self.visual_head = ModalityHead(visual_dim, num_classes, hidden_dim, hidden_dim2, dropout)
        self.text_head = ModalityHead(text_dim, num_classes, hidden_dim, hidden_dim2, dropout)

        # Density matrix construction
        self.dm_layer = DensityMatrixLayer(
            num_emotions=num_classes,
            num_modalities=3,
            use_learned_phases=use_learned_phases,
            phase_init=phase_init,
        )

    def forward(
        self,
        audio_feat: torch.Tensor,
        visual_feat: torch.Tensor,
        text_feat: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            audio_feat:  [batch, audio_dim]
            visual_feat: [batch, visual_dim]
            text_feat:   [batch, text_dim]

        Returns dict with:
            'predictions': [batch, num_classes] — class probabilities (rho diagonal)
            'rho_real':    [batch, d, d] — real part of density matrix
            'rho_imag':    [batch, d, d] — imaginary part of density matrix
            'coherence':   [batch] — l1-norm of coherence
            'prob_audio':  [batch, d] — audio head output
            'prob_visual': [batch, d] — visual head output
            'prob_text':   [batch, d] — text head output
            'agreement_loss': scalar — L_agree from density matrix layer
        """
        # Step 1: modality-specific probabilities
        p_audio = self.audio_head(audio_feat)
        p_visual = self.visual_head(visual_feat)
        p_text = self.text_head(text_feat)

        prob_vectors = [p_audio, p_visual, p_text]

        # Step 2: density matrix construction
        rho_real, rho_imag, coherence = self.dm_layer(prob_vectors)

        # Step 3: classification = diagonal of rho
        # Tr(rho * Pi_i) = rho_ii
        predictions = torch.diagonal(rho_real, dim1=-2, dim2=-1)  # [batch, d]

        # Agreement loss (for training)
        agree_loss = self.dm_layer.agreement_loss()

        return {
            "predictions": predictions,
            "rho_real": rho_real,
            "rho_imag": rho_imag,
            "coherence": coherence,
            "prob_audio": p_audio,
            "prob_visual": p_visual,
            "prob_text": p_text,
            "agreement_loss": agree_loss,
        }

    def get_test_statistics(
        self,
        audio_feat: torch.Tensor,
        visual_feat: torch.Tensor,
        text_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Compute T_{ij} test statistics for ambivalence detection."""
        p_audio = self.audio_head(audio_feat)
        p_visual = self.visual_head(visual_feat)
        p_text = self.text_head(text_feat)

        prob_vectors = [p_audio, p_visual, p_text]
        rho_real, rho_imag, _ = self.dm_layer(prob_vectors)

        return self.dm_layer.test_statistic(rho_real, rho_imag, prob_vectors)
