"""Cost volume warping and fusion across stereo pairs.

Key novelty: warp auxiliary cost volumes to the reference frame using
geometric reprojection (unproject reference (u,v,d) -> 3D -> reproject to aux),
then fuse by summation.
"""

import torch
import torch.nn as nn
from ..geometry.warp import warp_cost_volume
from .corr import CorrBlock1D


def compute_corr_volume(fmap1: torch.Tensor, fmap2: torch.Tensor) -> torch.Tensor:
    """Compute full 1D correlation volume.

    Args:
        fmap1: (B, C, H, W) reference features
        fmap2: (B, C, H, W) target features
    Returns:
        (B, W, H, W) correlation volume (disparity dim = W_right)
    """
    fmap1 = fmap1 / (fmap1.norm(dim=1, keepdim=True) + 1e-6)
    fmap2 = fmap2 / (fmap2.norm(dim=1, keepdim=True) + 1e-6)
    # (B, H, W_left, W_right)
    corr = torch.einsum("bchw,bchd->bhwd", fmap1, fmap2)
    # Rearrange to (B, W_right, H, W_left) = (B, D, H, W)
    corr = corr.permute(0, 3, 1, 2)
    return corr


class CorrFusion(nn.Module):
    """Fuse cost volumes from multiple stereo pairs.

    For each auxiliary pair, warp its cost volume to the reference frame
    using known calibration, then sum all volumes.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        ref_corr: torch.Tensor,
        aux_corrs: list,
        K_ref: torch.Tensor,
        K_auxs: list,
        R_ref2auxs: list,
        t_ref2auxs: list,
        d_scale: int = 1,
    ) -> torch.Tensor:
        """Fuse reference and auxiliary cost volumes.

        Args:
            ref_corr: (B, D, H, W) reference cost volume
            aux_corrs: list of (B, D, H, W) auxiliary cost volumes
            K_ref: (B, 3, 3) reference intrinsics
            K_auxs: list of (B, 3, 3) auxiliary intrinsics
            R_ref2auxs: list of (B, 3, 3) rotations ref->aux
            t_ref2auxs: list of (B, 3) translations ref->aux
            d_scale: disparity scale at this resolution level
        Returns:
            (B, D, H, W) fused cost volume
        """
        fused = ref_corr.clone()

        for aux_corr, K_aux, R, t_vec in zip(aux_corrs, K_auxs, R_ref2auxs, t_ref2auxs):
            warped = warp_cost_volume(aux_corr, K_ref, K_aux, R, t_vec, d_scale=d_scale)
            fused = fused + warped

        return fused
