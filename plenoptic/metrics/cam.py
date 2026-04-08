"""Collision Avoidance Metric (CAM): FNR and FPR with robot trajectory simulation."""

import torch


def collision_avoidance_metric(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    safety_margin: float = 0.05,
    valid_mask: torch.Tensor = None,
) -> dict:
    """Compute Collision Avoidance Metric.

    A collision (false negative) occurs when the predicted depth says "safe"
    (depth > threshold) but the actual depth is "unsafe" (depth < threshold).

    A false positive occurs when predicted depth says "unsafe" but actual is "safe".

    Args:
        pred_depth: (B, 1, H, W) predicted depth map (metres)
        gt_depth: (B, 1, H, W) ground truth depth map
        safety_margin: safety distance threshold (metres)
        valid_mask: (B, 1, H, W) optional validity mask
    Returns:
        dict with "fnr" (False Negative Rate) and "fpr" (False Positive Rate)
    """
    if valid_mask is None:
        valid_mask = gt_depth > 0

    valid = valid_mask.float()

    # "Close" = within safety margin (dangerous)
    gt_close = (gt_depth < safety_margin).float() * valid
    gt_far = (gt_depth >= safety_margin).float() * valid
    pred_close = (pred_depth < safety_margin).float() * valid
    pred_far = (pred_depth >= safety_margin).float() * valid

    # False Negative: GT says close (danger) but pred says far (safe) — missed collision
    fn = (gt_close * pred_far).sum()
    # True Positive: GT says close and pred agrees
    tp = (gt_close * pred_close).sum()

    # False Positive: GT says far (safe) but pred says close (unnecessary stop)
    fp = (gt_far * pred_close).sum()
    # True Negative: GT says far and pred agrees
    tn = (gt_far * pred_far).sum()

    fnr = fn / (fn + tp).clamp(min=1.0)
    fpr = fp / (fp + tn).clamp(min=1.0)

    return {
        "fnr": fnr.item(),
        "fpr": fpr.item(),
        "fn": fn.item(),
        "fp": fp.item(),
        "tp": tp.item(),
        "tn": tn.item(),
    }
