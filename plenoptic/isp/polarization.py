"""Stokes parameter computation from polarized images."""

import torch
import numpy as np


def polarizer_matrix(angles_deg: list = None) -> torch.Tensor:
    """Build the measurement matrix A for Stokes parameter estimation.

    For polarizer angles theta_1, ..., theta_n:
        I_i = 0.5 * (S0 + S1*cos(2*theta_i) + S2*sin(2*theta_i))

    So A[i] = [0.5, 0.5*cos(2*theta_i), 0.5*sin(2*theta_i)]

    Args:
        angles_deg: list of polarizer angles in degrees. Default: [0, 60, 120].
    Returns:
        (N, 3) measurement matrix
    """
    if angles_deg is None:
        angles_deg = [0.0, 60.0, 120.0]
    angles = torch.tensor(angles_deg, dtype=torch.float64) * (np.pi / 180.0)
    A = torch.stack([
        0.5 * torch.ones_like(angles),
        0.5 * torch.cos(2 * angles),
        0.5 * torch.sin(2 * angles),
    ], dim=1)  # (N, 3)
    return A


def compute_stokes(
    images: torch.Tensor,
    angles_deg: list = None,
) -> torch.Tensor:
    """Compute Stokes parameters (S0, S1, S2) from polarized images via least-squares.

    Args:
        images: (B, N, H, W) — N polarized images at different angles
        angles_deg: list of N angles in degrees
    Returns:
        (B, 3, H, W) Stokes parameters [S0, S1, S2]
    """
    A = polarizer_matrix(angles_deg).to(device=images.device, dtype=images.dtype)  # (N, 3)
    # Solve A @ S = I  ->  S = pinv(A) @ I
    A_pinv = torch.linalg.pinv(A)  # (3, N)

    B, N, H, W = images.shape
    imgs_flat = images.reshape(B, N, -1)  # (B, N, H*W)
    stokes_flat = torch.matmul(A_pinv.unsqueeze(0), imgs_flat)  # (B, 3, H*W)
    return stokes_flat.reshape(B, 3, H, W)


def compute_aolp(stokes: torch.Tensor) -> torch.Tensor:
    """Compute Angle of Linear Polarization from Stokes parameters.

    AOLP = 0.5 * atan2(S2, S1)

    Args:
        stokes: (B, 3, H, W) [S0, S1, S2]
    Returns:
        (B, 1, H, W) AOLP in radians [-pi/2, pi/2]
    """
    S1 = stokes[:, 1:2]
    S2 = stokes[:, 2:3]
    return 0.5 * torch.atan2(S2, S1)


def compute_dolp(stokes: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute Degree of Linear Polarization from Stokes parameters.

    DOLP = sqrt(S1^2 + S2^2) / S0

    Args:
        stokes: (B, 3, H, W) [S0, S1, S2]
        eps: small value to avoid division by zero
    Returns:
        (B, 1, H, W) DOLP in [0, 1]
    """
    S0 = stokes[:, 0:1]
    S1 = stokes[:, 1:2]
    S2 = stokes[:, 2:3]
    return torch.sqrt(S1 ** 2 + S2 ** 2) / (S0.abs() + eps)
