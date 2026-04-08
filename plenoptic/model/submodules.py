"""Shared sub-modules: ResidualBlock, FlowHead, convex upsampling."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Pre-activation residual block with GroupNorm."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class FlowHead(nn.Module):
    """Predict disparity delta from GRU hidden state."""

    def __init__(self, hidden_dim: int = 128, output_dim: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, output_dim, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.relu(self.conv1(x)))


class ConvexUpsample(nn.Module):
    """Convex upsampling: 4x upsample using learned weights over 3x3 neighborhood.

    Each output pixel is a convex combination of its 3x3 neighborhood at 1/4 res.
    The mask head predicts 4*4 * 9 = 144 channels (16 output pixels x 9 neighbors).
    """

    def __init__(self, hidden_dim: int = 128, up_factor: int = 4):
        super().__init__()
        self.up_factor = up_factor
        # 9 weights for 3x3 neighborhood, for each of up_factor^2 output pixels
        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, up_factor * up_factor * 9, 1),
        )

    def forward(self, disparity: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Upsample disparity using convex combination weights from hidden state.

        Args:
            disparity: (B, 1, H, W) low-res disparity
            hidden: (B, C, H, W) hidden state for weight prediction
        Returns:
            (B, 1, H*up, W*up) upsampled disparity
        """
        B, _, H, W = disparity.shape
        up = self.up_factor

        mask = self.mask_head(hidden)  # (B, up*up*9, H, W)
        mask = mask.reshape(B, 1, 9, up, up, H, W)
        mask = torch.softmax(mask, dim=2)  # convex weights over 3x3 neighborhood

        # Unfold disparity into 3x3 patches
        disp_pad = F.pad(disparity, [1, 1, 1, 1], mode="replicate")
        disp_unfold = F.unfold(disp_pad, kernel_size=3)  # (B, 9, H*W)
        disp_unfold = disp_unfold.reshape(B, 1, 9, 1, 1, H, W)

        # Weighted sum
        up_disp = (mask * disp_unfold).sum(dim=2)  # (B, 1, up, up, H, W)
        up_disp = up_disp.permute(0, 1, 4, 2, 5, 3)  # (B, 1, H, up, W, up)
        up_disp = up_disp.reshape(B, 1, H * up, W * up)

        return up_disp * up  # scale disparity by upsample factor
