"""Feature extractors: SharedBackbone and ContextEncoder."""

import torch
import torch.nn as nn
from .submodules import ResidualBlock


class SharedBackbone(nn.Module):
    """Multi-scale feature extractor shared across aligned modalities.

    Architecture:
        conv1 (7x7, stride 2) -> 1/2
        layer1 (ResBlocks) -> 1/2
        layer2 (ResBlocks, stride 2) -> 1/4
        layer3 (ResBlocks, stride 2) -> 1/8
        layer4 (ResBlocks, stride 2) -> 1/16

    Output: features at 1/4, 1/8, 1/16 via 1x1 projections.
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 256):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64),
            ResidualBlock(64, 64),
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(64, 96, stride=2),
            ResidualBlock(96, 96),
        )
        self.layer3 = nn.Sequential(
            ResidualBlock(96, 128, stride=2),
            ResidualBlock(128, 128),
        )
        self.layer4 = nn.Sequential(
            ResidualBlock(128, 192, stride=2),
            ResidualBlock(192, 192),
        )

        # 1x1 output projections to common dimension
        self.proj_4 = nn.Conv2d(96, feature_dim, 1)   # 1/4
        self.proj_8 = nn.Conv2d(128, feature_dim, 1)   # 1/8
        self.proj_16 = nn.Conv2d(192, feature_dim, 1)  # 1/16

    def forward(self, x: torch.Tensor) -> dict:
        """Extract multi-scale features.

        Args:
            x: (B, C, H, W) input image
        Returns:
            dict with keys "1/4", "1/8", "1/16", each (B, feature_dim, H/s, W/s)
        """
        x = self.conv1(x)      # 1/2
        x = self.layer1(x)     # 1/2
        f4 = self.layer2(x)    # 1/4
        f8 = self.layer3(f4)   # 1/8
        f16 = self.layer4(f8)  # 1/16

        return {
            "1/4": self.proj_4(f4),
            "1/8": self.proj_8(f8),
            "1/16": self.proj_16(f16),
        }


class ContextEncoder(nn.Module):
    """Context encoder producing hidden state + context for GRU.

    Same architecture as SharedBackbone but outputs split into
    hidden_dim and context_dim.
    """

    def __init__(self, in_channels: int = 3, hidden_dim: int = 128, context_dim: int = 128):
        super().__init__()
        out_dim = hidden_dim + context_dim
        self.backbone = SharedBackbone(in_channels=in_channels, feature_dim=out_dim)
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim

    def forward(self, x: torch.Tensor) -> dict:
        """Extract context features at multiple scales.

        Returns:
            dict with keys "1/4", "1/8", "1/16", each a tuple (hidden, context)
        """
        feats = self.backbone(x)
        out = {}
        for key, feat in feats.items():
            h = torch.tanh(feat[:, :self.hidden_dim])
            c = torch.relu(feat[:, self.hidden_dim:])
            out[key] = (h, c)
        return out
