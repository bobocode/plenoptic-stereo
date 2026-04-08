"""Exponentially weighted multi-iteration loss."""

import torch
import torch.nn.functional as F


def sequence_loss(
    disp_predictions: list,
    disp_gt: torch.Tensor,
    valid_mask: torch.Tensor = None,
    gamma: float = 0.9,
    max_disp: float = 512.0,
) -> tuple:
    """Compute exponentially weighted loss over GRU iteration predictions.

    L = sum_{i=0}^{N-1} gamma^{N-1-i} * smooth_l1(pred_i - gt)

    Args:
        disp_predictions: list of (B, 1, H, W) disparity predictions from each GRU step
        disp_gt: (B, 1, H, W) ground truth disparity
        valid_mask: (B, 1, H, W) optional boolean mask for valid GT pixels
        gamma: exponential weight decay (higher = more weight on later iterations)
        max_disp: maximum valid disparity for auto-masking
    Returns:
        (loss, metrics_dict) where metrics_dict contains EPE of final prediction
    """
    N = len(disp_predictions)

    if valid_mask is None:
        valid_mask = (disp_gt.abs() < max_disp) & (disp_gt > 0)
    valid_mask = valid_mask.float()

    total_loss = torch.tensor(0.0, device=disp_gt.device)

    for i, pred in enumerate(disp_predictions):
        # Resize prediction to match GT if needed
        if pred.shape[-2:] != disp_gt.shape[-2:]:
            scale_h = disp_gt.shape[-2] / pred.shape[-2]
            scale_w = disp_gt.shape[-1] / pred.shape[-1]
            pred = F.interpolate(pred, size=disp_gt.shape[-2:],
                                 mode="bilinear", align_corners=True)
            pred = pred * scale_w  # scale disparity values

        weight = gamma ** (N - 1 - i)
        loss_i = F.smooth_l1_loss(pred * valid_mask, disp_gt * valid_mask, reduction="sum")
        loss_i = loss_i / valid_mask.sum().clamp(min=1.0)
        total_loss = total_loss + weight * loss_i

    # Compute EPE for the final prediction
    final_pred = disp_predictions[-1]
    if final_pred.shape[-2:] != disp_gt.shape[-2:]:
        scale_w = disp_gt.shape[-1] / final_pred.shape[-1]
        final_pred = F.interpolate(final_pred, size=disp_gt.shape[-2:],
                                   mode="bilinear", align_corners=True)
        final_pred = final_pred * scale_w

    epe = ((final_pred - disp_gt).abs() * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

    metrics = {
        "loss": total_loss.item(),
        "epe": epe.item(),
    }

    return total_loss, metrics
