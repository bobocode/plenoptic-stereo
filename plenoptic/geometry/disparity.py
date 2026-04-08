"""Disparity <-> depth conversion utilities."""

import torch


def disparity_to_depth(
    disparity: torch.Tensor,
    focal_length: float,
    baseline: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Convert disparity map to depth map.

    depth = focal_length * baseline / disparity

    Args:
        disparity: (B, 1, H, W) disparity in pixels
        focal_length: focal length in pixels
        baseline: stereo baseline in metres
        eps: small value to avoid division by zero
    Returns:
        (B, 1, H, W) depth in metres
    """
    return focal_length * baseline / (disparity.abs() + eps)


def depth_to_disparity(
    depth: torch.Tensor,
    focal_length: float,
    baseline: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Convert depth map to disparity map.

    disparity = focal_length * baseline / depth

    Args:
        depth: (B, 1, H, W) depth in metres
        focal_length: focal length in pixels
        baseline: stereo baseline in metres
        eps: small value to avoid division by zero
    Returns:
        (B, 1, H, W) disparity in pixels
    """
    return focal_length * baseline / (depth.abs() + eps)
