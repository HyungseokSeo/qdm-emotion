"""
Coherence Measures and Analysis Utilities

Implements resource-theoretic coherence measures (Baumgratz et al., 2014)
and the T_{ij} test statistic for ambivalence detection.
"""

import torch
import numpy as np
from typing import Tuple


def l1_coherence(rho_real: torch.Tensor, rho_imag: torch.Tensor) -> torch.Tensor:
    """
    C_{l1}(rho) = sum_{i!=j} |rho_{ij}|

    Args:
        rho_real: [batch, d, d]
        rho_imag: [batch, d, d]

    Returns: [batch] coherence values
    """
    d = rho_real.shape[-1]
    magnitudes = torch.sqrt(rho_real**2 + rho_imag**2)
    mask = 1.0 - torch.eye(d, device=rho_real.device).unsqueeze(0)
    return (magnitudes * mask).sum(dim=(1, 2))


def relative_entropy_coherence(rho_real: torch.Tensor) -> torch.Tensor:
    """
    C_RE(rho) = S(rho_diag) - S(rho)

    For our construction where rho is typically low-rank, we compute
    eigenvalues numerically.

    Args:
        rho_real: [batch, d, d] — uses real part only (imaginary part
                  contributes to eigenvalues via the full complex matrix,
                  but for a first approximation we use the real diagonal)

    Returns: [batch] relative entropy of coherence
    """
    # Diagonal entropy: S(rho_diag) = -sum_i rho_ii * log(rho_ii)
    diag = torch.diagonal(rho_real, dim1=-2, dim2=-1)  # [batch, d]
    diag_clamped = diag.clamp(min=1e-10)
    s_diag = -(diag_clamped * torch.log(diag_clamped)).sum(dim=-1)  # [batch]

    # Full entropy via eigenvalues: S(rho) = -sum_k lambda_k * log(lambda_k)
    # For the real approximation, use eigenvalues of real part
    eigenvalues = torch.linalg.eigvalsh(rho_real)  # [batch, d]
    eigenvalues_clamped = eigenvalues.clamp(min=1e-10)
    s_full = -(eigenvalues_clamped * torch.log(eigenvalues_clamped)).sum(dim=-1)

    return s_diag - s_full


def purity(rho_real: torch.Tensor, rho_imag: torch.Tensor) -> torch.Tensor:
    """
    P(rho) = Tr(rho^2)

    Args:
        rho_real, rho_imag: [batch, d, d]

    Returns: [batch] purity values in [1/d, 1]
    """
    # Tr(rho^2) = sum_{ij} |rho_{ij}|^2
    return (rho_real**2 + rho_imag**2).sum(dim=(1, 2))


def pairwise_coherence(
    rho_real: torch.Tensor, rho_imag: torch.Tensor
) -> torch.Tensor:
    """
    Extract |rho_{ij}| for all off-diagonal pairs.

    Returns: [batch, d, d] — magnitude of each element (diagonal zeroed)
    """
    d = rho_real.shape[-1]
    magnitudes = torch.sqrt(rho_real**2 + rho_imag**2)
    mask = 1.0 - torch.eye(d, device=rho_real.device).unsqueeze(0)
    return magnitudes * mask


def phase_damp(
    rho_real: torch.Tensor, rho_imag: torch.Tensor, gamma: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply phase-damping channel: Lambda_gamma(rho)_{ij} = (1-gamma)^{1-delta_ij} * rho_{ij}

    Args:
        rho_real, rho_imag: [batch, d, d]
        gamma: damping parameter in [0, 1]

    Returns: damped (rho_real, rho_imag)
    """
    d = rho_real.shape[-1]
    # Diagonal stays, off-diagonal scaled by (1-gamma)
    eye = torch.eye(d, device=rho_real.device).unsqueeze(0)
    scale = eye + (1.0 - gamma) * (1.0 - eye)

    return rho_real * scale, rho_imag * scale
