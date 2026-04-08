"""Multi-exposure HDR merge using the Debevec method."""

import torch
import torch.nn.functional as F
import numpy as np


def debevec_weight(z: torch.Tensor, z_min: float = 0.0, z_max: float = 1.0) -> torch.Tensor:
    """Hat-shaped weighting function for HDR merge.

    w(z) = z - z_min  if z <= (z_min+z_max)/2
           z_max - z  otherwise
    """
    mid = (z_min + z_max) / 2.0
    w = torch.where(z <= mid, z - z_min, z_max - z)
    return w.clamp(min=1e-6)


def debevec_hdr_merge(
    images: torch.Tensor,
    exposure_times: torch.Tensor,
    gamma: float = 2.2,
) -> torch.Tensor:
    """Merge multiple exposures into an HDR image using Debevec's method.

    Assumes a simple inverse-gamma CRF: irradiance = (pixel_value)^gamma / exposure_time.

    Args:
        images: (B, N, C, H, W) — N exposures, pixel values in [0, 1]
        exposure_times: (N,) exposure times in seconds
        gamma: assumed gamma for inverse CRF
    Returns:
        (B, C, H, W) HDR radiance map (linear, unbounded)
    """
    B, N, C, H, W = images.shape
    device = images.device
    dt = exposure_times.to(device).reshape(1, N, 1, 1, 1)

    # Linearize
    linear = images.clamp(1e-4, 1.0) ** gamma

    # Weights
    weights = debevec_weight(images)

    # Weighted merge
    radiance = (weights * linear / dt).sum(dim=1) / (weights.sum(dim=1) + 1e-8)
    return radiance
