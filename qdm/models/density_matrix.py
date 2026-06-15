"""
Density Matrix Construction Layer

The core novel component: constructs valid density matrices from
multimodal emotion probability vectors, where off-diagonal coherence
captures cross-modal disagreement (emotional ambivalence).

Implements:
- Analytical phases (d <= M): exact decoherence under agreement (Theorem 3.1)
- Learned phases (d > M): with L_agree regularization (Proposition 3.4)
"""

import torch
import torch.nn as nn
import math
from typing import Tuple, Optional


class DensityMatrixLayer(nn.Module):
    """
    Constructs a valid density matrix rho from M modality probability vectors.

    Input:  list of M probability vectors, each [batch, d]
    Output: density matrix [batch, d, d] (complex), coherence scalar [batch]

    The construction follows eq. (2) in the paper:
        rho = (1/M) sum_m |psi_m><psi_m|
    where |psi_m> = sum_i sqrt(p_m^(i)) * exp(i * phi_m^(i)) |e_i>

    This is ALWAYS a valid density matrix (PSD, trace 1, Hermitian)
    by construction — no projection or clipping needed.
    """

    def __init__(
        self,
        num_emotions: int,
        num_modalities: int,
        use_learned_phases: bool = True,
        phase_init: str = "uniform",
    ):
        super().__init__()
        self.d = num_emotions
        self.M = num_modalities
        self.use_learned_phases = use_learned_phases

        if use_learned_phases:
            # Learned phase parameters: [M, d]
            # Initialized in [0, 2*pi) and unconstrained during training
            # We use raw parameters and apply sigmoid * 2pi
            self.phase_raw = nn.Parameter(torch.empty(num_modalities, num_emotions))
            self._init_phases(phase_init)
        else:
            # Analytical phases: phi_m^(i) = 2*pi*m*i / M
            # Precompute and register as buffer (not trainable)
            m_idx = torch.arange(num_modalities).float()  # [M]
            i_idx = torch.arange(num_emotions).float()  # [d]
            # phases[m, i] = 2*pi*m*i / M
            phases = 2 * math.pi * m_idx.unsqueeze(1) * i_idx.unsqueeze(0) / num_modalities
            self.register_buffer("phases", phases)

    def _init_phases(self, method: str):
        if method == "uniform":
            # Random init in [0, 2*pi) via inverse sigmoid
            nn.init.uniform_(self.phase_raw, -2.0, 2.0)
        elif method == "analytical":
            # Initialize to analytical values, then allow learning
            m_idx = torch.arange(self.M).float()
            i_idx = torch.arange(self.d).float()
            target = 2 * math.pi * m_idx.unsqueeze(1) * i_idx.unsqueeze(0) / self.M
            # Inverse sigmoid: raw = log(target/(2pi) / (1 - target/(2pi)))
            normed = (target / (2 * math.pi)).clamp(1e-6, 1 - 1e-6)
            self.phase_raw.data = torch.logit(normed)
        else:
            nn.init.zeros_(self.phase_raw)

    def get_phases(self) -> torch.Tensor:
        """Returns phases [M, d] in [0, 2*pi)."""
        if self.use_learned_phases:
            return torch.sigmoid(self.phase_raw) * 2 * math.pi
        else:
            return self.phases

    def forward(
        self, prob_vectors: list[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            prob_vectors: list of M tensors, each [batch, d] (softmax probabilities)

        Returns:
            rho_real: [batch, d, d] — real part of density matrix
            rho_imag: [batch, d, d] — imaginary part of density matrix
            coherence: [batch] — l1-norm of coherence
        """
        assert len(prob_vectors) == self.M
        batch_size = prob_vectors[0].shape[0]
        device = prob_vectors[0].device

        phases = self.get_phases().to(device)  # [M, d]

        # Accumulate rho = (1/M) sum_m |psi_m><psi_m|
        rho_real = torch.zeros(batch_size, self.d, self.d, device=device)
        rho_imag = torch.zeros(batch_size, self.d, self.d, device=device)

        for m in range(self.M):
            p_m = prob_vectors[m]  # [batch, d]
            phi_m = phases[m]  # [d]

            # |psi_m> = sum_i sqrt(p_m^i) * exp(i*phi_m^i) |e_i>
            amplitudes = torch.sqrt(p_m.clamp(min=1e-8))  # [batch, d]
            cos_phi = torch.cos(phi_m).unsqueeze(0)  # [1, d]
            sin_phi = torch.sin(phi_m).unsqueeze(0)  # [1, d]

            # psi_real[b, i] = sqrt(p_m^i) * cos(phi_m^i)
            # psi_imag[b, i] = sqrt(p_m^i) * sin(phi_m^i)
            psi_real = amplitudes * cos_phi  # [batch, d]
            psi_imag = amplitudes * sin_phi  # [batch, d]

            # |psi><psi| outer product (complex)
            # (a + bi)(c - di) = (ac + bd) + (bc - ad)i
            # rho_m = |psi><psi|, so rho_m[i,j] = psi[i] * conj(psi[j])
            rho_real += (
                torch.bmm(psi_real.unsqueeze(2), psi_real.unsqueeze(1))
                + torch.bmm(psi_imag.unsqueeze(2), psi_imag.unsqueeze(1))
            )
            rho_imag += (
                torch.bmm(psi_imag.unsqueeze(2), psi_real.unsqueeze(1))
                - torch.bmm(psi_real.unsqueeze(2), psi_imag.unsqueeze(1))
            )

        rho_real = rho_real / self.M
        rho_imag = rho_imag / self.M

        # Compute l1-coherence: sum_{i!=j} |rho_ij|
        magnitudes = torch.sqrt(rho_real**2 + rho_imag**2)  # [batch, d, d]
        # Zero out diagonal for coherence computation
        mask = 1.0 - torch.eye(self.d, device=device).unsqueeze(0)
        coherence = (magnitudes * mask).sum(dim=(1, 2))  # [batch]

        return rho_real, rho_imag, coherence

    def agreement_loss(self) -> torch.Tensor:
        """
        L_agree = sum_{i!=j} | (1/M) sum_m exp(i * Delta_phi_m^{ij}) |^2

        Encourages phases to cancel under agreement (Proposition 3.4).
        For analytical phases with d <= M, this is exactly zero.
        """
        phases = self.get_phases()  # [M, d]

        loss = torch.tensor(0.0, device=phases.device)
        for i in range(self.d):
            for j in range(i + 1, self.d):
                delta_phi = phases[:, i] - phases[:, j]  # [M]
                # (1/M) sum_m exp(i * delta_phi_m)
                cos_sum = torch.cos(delta_phi).mean()
                sin_sum = torch.sin(delta_phi).mean()
                # |...|^2
                loss = loss + cos_sum**2 + sin_sum**2

        return loss

    def get_deviations(
        self, prob_vectors: list[torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute inter-modal deviations delta_m^{ij} for analysis.

        Returns: [batch, M, d, d] tensor of deviations
        """
        batch_size = prob_vectors[0].shape[0]
        device = prob_vectors[0].device

        # Compute geometric means: a_m^{ij} = sqrt(p_m^i * p_m^j)
        geo_means = torch.zeros(batch_size, self.M, self.d, self.d, device=device)
        for m in range(self.M):
            p_m = prob_vectors[m].clamp(min=1e-8)  # [batch, d]
            # outer product of sqrt(p)
            sqrt_p = torch.sqrt(p_m)  # [batch, d]
            geo_means[:, m] = torch.bmm(
                sqrt_p.unsqueeze(2), sqrt_p.unsqueeze(1)
            )  # [batch, d, d]

        # Cross-modal mean
        a_bar = geo_means.mean(dim=1, keepdim=True)  # [batch, 1, d, d]

        # Deviations
        deviations = geo_means - a_bar  # [batch, M, d, d]

        return deviations

    def test_statistic(
        self,
        rho_real: torch.Tensor,
        rho_imag: torch.Tensor,
        prob_vectors: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute T_{ij} test statistic for ambivalence detection (eq. 20 in paper).

        T_{ij} = |rho_{ij}|^2 / ( (1/M^2) sum_m sigma_m_ij^2 )

        Returns: [batch, d, d] tensor of test statistics
        """
        deviations = self.get_deviations(prob_vectors)  # [batch, M, d, d]

        # Empirical variance per modality: sigma_m_ij^2 = delta_m^{ij}^2
        # (single sample estimate)
        sigma_sq = deviations**2  # [batch, M, d, d]
        null_expectation = sigma_sq.sum(dim=1) / (self.M**2)  # [batch, d, d]

        # |rho_ij|^2
        rho_mag_sq = rho_real**2 + rho_imag**2  # [batch, d, d]

        # T_ij (avoid division by zero)
        T = rho_mag_sq / null_expectation.clamp(min=1e-10)

        # Zero out diagonal (test statistic only meaningful for off-diag)
        mask = 1.0 - torch.eye(self.d, device=T.device).unsqueeze(0)
        T = T * mask

        return T
