"""Standard stereo metrics: EPE, D1, Chamfer distance."""

import torch


def epe(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor = None) -> torch.Tensor:
    """End-Point Error: mean absolute disparity error.

    Args:
        pred: (B, 1, H, W) predicted disparity
        gt: (B, 1, H, W) ground truth disparity
        valid: (B, 1, H, W) optional validity mask
    Returns:
        scalar EPE
    """
    err = (pred - gt).abs()
    if valid is not None:
        return (err * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
    return err.mean()


def d1_metric(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor = None,
    threshold: float = 3.0,
    relative_threshold: float = 0.05,
) -> torch.Tensor:
    """D1 metric: percentage of pixels with error > max(threshold, relative_threshold * gt).

    Args:
        pred, gt: (B, 1, H, W)
        valid: optional mask
        threshold: absolute error threshold (pixels)
        relative_threshold: relative error threshold (fraction of GT)
    Returns:
        scalar D1 percentage in [0, 1]
    """
    err = (pred - gt).abs()
    thresh = torch.max(
        torch.full_like(gt, threshold),
        gt.abs() * relative_threshold,
    )
    bad = (err > thresh).float()
    if valid is not None:
        return (bad * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
    return bad.mean()


def chamfer_distance(
    pc1: torch.Tensor,
    pc2: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Chamfer distance between two point clouds.

    Args:
        pc1: (B, N, 3)
        pc2: (B, M, 3)
    Returns:
        scalar Chamfer distance (mean of both directions)
    """
    # (B, N, M)
    diff = pc1.unsqueeze(2) - pc2.unsqueeze(1)
    dist = (diff ** 2).sum(dim=-1)

    # For each point in pc1, min distance to pc2
    min_1to2 = dist.min(dim=2).values.mean()
    # For each point in pc2, min distance to pc1
    min_2to1 = dist.min(dim=1).values.mean()

    return (min_1to2 + min_2to1) / 2.0
