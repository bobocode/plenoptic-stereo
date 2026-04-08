"""P-Stereo: top-level nn.Module for the plenoptic stereo network.

Architecture overview:
- SharedBackbone for RGB + polarization (AOLP, DOLP) — features summed
- Separate SharedBackbone for IR
- Multi-scale cost volumes with cross-pair fusion
- Coarse-to-fine GRU iterations at 1/16, 1/8, 1/4
- Convex upsampling to full resolution
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.system import PStereoConfig
from .extractor import SharedBackbone, ContextEncoder
from .corr import CorrBlock1D
from .corr_fusion import CorrFusion, compute_corr_volume
from .update import MultiScaleUpdateBlock
from .submodules import ConvexUpsample


class PStereo(nn.Module):
    """Plenoptic Stereo Network."""

    def __init__(self, cfg: PStereoConfig = None):
        super().__init__()
        if cfg is None:
            cfg = PStereoConfig()
        self.cfg = cfg

        # Feature extractors
        # RGB+polarization share a backbone (3 RGB + 2 polar = 5 channels input)
        self.rgb_polar_backbone = SharedBackbone(
            in_channels=cfg.rgb_channels + cfg.polar_channels,
            feature_dim=cfg.feature_dims,
        )
        # IR has separate backbone
        self.ir_backbone = SharedBackbone(
            in_channels=cfg.ir_channels,
            feature_dim=cfg.feature_dims,
        )

        # Context encoder (operates on reference RGB+polar)
        self.context_encoder = ContextEncoder(
            in_channels=cfg.rgb_channels + cfg.polar_channels,
            hidden_dim=cfg.hidden_dim,
            context_dim=cfg.context_dim,
        )

        # Cost volume fusion
        self.corr_fusion = CorrFusion()

        # Correlation lookup parameters
        corr_dim = cfg.corr_levels * (2 * cfg.corr_radius + 1)

        # Multi-scale update blocks
        self.update_blocks = nn.ModuleDict()
        scale_names = ["1/16", "1/8", "1/4"]
        for name, d_scale in zip(scale_names, cfg.disparity_scales):
            self.update_blocks[name.replace("/", "_")] = MultiScaleUpdateBlock(
                hidden_dim=cfg.hidden_dim,
                context_dim=cfg.context_dim,
                corr_dim=corr_dim,
                d_scale=d_scale,
            )

        # Convex upsampling from 1/4 to full res
        self.convex_upsample = ConvexUpsample(
            hidden_dim=cfg.hidden_dim,
            up_factor=4,
        )

        # Upsampling between GRU scales
        self.up_hidden_16_to_8 = nn.Conv2d(cfg.hidden_dim, cfg.hidden_dim, 3, padding=1)
        self.up_hidden_8_to_4 = nn.Conv2d(cfg.hidden_dim, cfg.hidden_dim, 3, padding=1)

    def extract_features(
        self,
        rgb_polar: torch.Tensor,
        ir: torch.Tensor = None,
    ) -> dict:
        """Extract and fuse multi-modal features.

        Args:
            rgb_polar: (B, 5, H, W) concatenated RGB + AOLP + DOLP
            ir: (B, 1, H, W) infrared image, optional
        Returns:
            dict of multi-scale features at 1/4, 1/8, 1/16
        """
        feats = self.rgb_polar_backbone(rgb_polar)

        if ir is not None:
            ir_feats = self.ir_backbone(ir)
            # Sum aligned modality features
            for key in feats:
                feats[key] = feats[key] + ir_feats[key]

        return feats

    def forward(
        self,
        left_rgb_polar: torch.Tensor,
        right_rgb_polar: torch.Tensor,
        left_ir: torch.Tensor = None,
        right_ir: torch.Tensor = None,
        aux_left_rgb_polars: list = None,
        aux_right_rgb_polars: list = None,
        aux_left_irs: list = None,
        aux_right_irs: list = None,
        K_ref: torch.Tensor = None,
        K_auxs: list = None,
        R_ref2auxs: list = None,
        t_ref2auxs: list = None,
        iters_override: tuple = None,
    ) -> dict:
        """Full forward pass.

        Args:
            left_rgb_polar: (B, 5, H, W) reference left image (RGB+AOLP+DOLP)
            right_rgb_polar: (B, 5, H, W) reference right image
            left_ir, right_ir: optional IR images
            aux_left/right_*: lists of auxiliary pair images
            K_ref, K_auxs, R_ref2auxs, t_ref2auxs: calibration for cost volume warping
            iters_override: override GRU iteration counts
        Returns:
            dict with "disparity" (B, 1, H, W) and "disparity_sequence" list
        """
        B, _, H, W = left_rgb_polar.shape
        cfg = self.cfg
        n_iters = iters_override or cfg.n_gru_iters

        # 1. Extract features for reference pair
        left_feats = self.extract_features(left_rgb_polar, left_ir)
        right_feats = self.extract_features(right_rgb_polar, right_ir)

        # 2. Context extraction from reference left
        context_feats = self.context_encoder(left_rgb_polar)

        # 3. Compute cost volumes at each scale
        scale_names = ["1/16", "1/8", "1/4"]
        corr_blocks = {}

        for scale in scale_names:
            lf = left_feats[scale]
            rf = right_feats[scale]

            # Reference correlation
            ref_corr_block = CorrBlock1D(lf, rf, num_levels=cfg.corr_levels, radius=cfg.corr_radius)
            corr_blocks[scale] = ref_corr_block

        # 4. Multi-scale GRU iterations (coarse to fine)
        disp_predictions = []
        hidden = None
        prev_Ws = None

        for scale_idx, (scale, n_iter, d_scale) in enumerate(
            zip(scale_names, n_iters, cfg.disparity_scales)
        ):
            block_key = scale.replace("/", "_")
            update_block = self.update_blocks[block_key]
            h_init, ctx = context_feats[scale]
            _, _, Hs, Ws = h_init.shape

            if hidden is None:
                hidden = h_init
                disparity = torch.zeros(B, 1, Hs, Ws, device=left_rgb_polar.device)
            else:
                # Upsample hidden and disparity from coarser scale
                if scale_idx == 1:
                    hidden = F.interpolate(hidden, size=(Hs, Ws), mode="bilinear", align_corners=True)
                    hidden = self.up_hidden_16_to_8(hidden)
                elif scale_idx == 2:
                    hidden = F.interpolate(hidden, size=(Hs, Ws), mode="bilinear", align_corners=True)
                    hidden = self.up_hidden_8_to_4(hidden)
                disparity = F.interpolate(
                    disparity, size=(Hs, Ws), mode="bilinear", align_corners=True
                )
                # Scale disparity for resolution change
                disparity = disparity * (Ws / prev_Ws)

            prev_Ws = Ws
            corr_block = corr_blocks[scale]

            for _ in range(n_iter):
                # Correlation lookup at current disparity
                corr_feats = corr_block(disparity)

                # GRU update
                hidden, delta_disp = update_block(hidden, ctx, corr_feats, disparity)
                disparity = disparity + delta_disp

                disp_predictions.append(disparity)

        # 5. Convex upsample from 1/4 to full resolution
        disp_up = self.convex_upsample(disparity, hidden)

        return {
            "disparity": disp_up,
            "disparity_sequence": disp_predictions,
        }
