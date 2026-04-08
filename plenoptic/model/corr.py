"""1D stereo correlation volume with pyramid lookup."""

import torch
import torch.nn.functional as F


class CorrBlock1D:
    """1D correlation volume for stereo matching.

    Computes full dot-product correlation along the horizontal (disparity) axis,
    builds a correlation pyramid via average pooling, and supports lookup at
    a given disparity with bilinear interpolation.
    """

    def __init__(self, fmap1: torch.Tensor, fmap2: torch.Tensor,
                 num_levels: int = 4, radius: int = 4):
        """
        Args:
            fmap1: (B, C, H, W) left/reference features
            fmap2: (B, C, H, W) right features
            num_levels: number of pyramid levels
            radius: lookup radius around current disparity
        """
        self.num_levels = num_levels
        self.radius = radius

        # Compute full 1D correlation: for each (u_left, u_right) pair along W
        B, C, H, W = fmap1.shape
        # Normalize features
        fmap1 = fmap1 / (fmap1.norm(dim=1, keepdim=True) + 1e-6)
        fmap2 = fmap2 / (fmap2.norm(dim=1, keepdim=True) + 1e-6)

        # Correlation: (B, H, W, W) — corr[b, h, u_l, u_r] = dot(f1[b,:,h,u_l], f2[b,:,h,u_r])
        corr = torch.einsum("bchw,bchd->bhwd", fmap1, fmap2)  # (B, H, W_left, W_right)

        # Build correlation pyramid
        self.corr_pyramid = [corr]
        for _ in range(num_levels - 1):
            # Pool along the disparity (last) dimension
            corr = corr.reshape(corr.shape[0], corr.shape[1], corr.shape[2], -1)
            corr = F.avg_pool1d(
                corr.reshape(-1, 1, corr.shape[-1]),
                kernel_size=2, stride=2
            ).reshape(corr.shape[0], corr.shape[1], corr.shape[2], -1)
            self.corr_pyramid.append(corr)

    def __call__(self, disparity: torch.Tensor) -> torch.Tensor:
        """Look up correlation values at the given disparity.

        Args:
            disparity: (B, 1, H, W) current disparity estimate
        Returns:
            (B, num_levels * (2*radius+1), H, W) correlation features
        """
        B, _, H, W = disparity.shape
        r = self.radius
        out = []

        for i, corr in enumerate(self.corr_pyramid):
            # disparity index at this pyramid level
            disp = disparity.squeeze(1) / (2 ** i)  # (B, H, W)

            # Create lookup coordinates: disparity +/- radius
            dx = torch.arange(-r, r + 1, device=disparity.device, dtype=disparity.dtype)
            lookup = disp.unsqueeze(-1) + dx  # (B, H, W, 2r+1)

            # Normalize to [-1, 1] for grid_sample
            W_corr = corr.shape[-1]
            lookup_norm = 2.0 * lookup / (W_corr - 1) - 1.0

            # x-coord grid (disparity dim), y-coord is the same u_left position
            u_left = torch.arange(W, device=disparity.device, dtype=disparity.dtype)
            u_left = 2.0 * u_left / (W - 1) - 1.0
            u_left = u_left[None, None, :, None].expand(B, H, -1, 2 * r + 1)

            # grid: (B*H, W, 2r+1, 2) with (x=lookup_norm, y=u_left)
            # Actually corr is (B, H, W_left, W_right), treat as images (B*H, 1, W_left, W_right)
            corr_2d = corr.reshape(B * H, 1, W, W_corr)
            grid = torch.stack([lookup_norm, u_left], dim=-1).reshape(B * H, W, 2 * r + 1, 2)

            sampled = F.grid_sample(corr_2d, grid, mode="bilinear",
                                    padding_mode="zeros", align_corners=True)
            # sampled: (B*H, 1, W, 2r+1)
            sampled = sampled.reshape(B, H, W, 2 * r + 1).permute(0, 3, 1, 2)  # (B, 2r+1, H, W)
            out.append(sampled)

        return torch.cat(out, dim=1)  # (B, num_levels*(2r+1), H, W)

    @property
    def output_dim(self) -> int:
        return self.num_levels * (2 * self.radius + 1)
