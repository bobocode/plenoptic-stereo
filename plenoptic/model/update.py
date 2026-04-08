"""GRU update block: MotionEncoder, ConvGRU, MultiScaleUpdateBlock."""

import torch
import torch.nn as nn
from .submodules import FlowHead


class MotionEncoder(nn.Module):
    """Encode correlation features and current disparity into a motion feature."""

    def __init__(self, corr_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.corr_conv = nn.Sequential(
            nn.Conv2d(corr_dim, 192, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 128, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.disp_conv = nn.Sequential(
            nn.Conv2d(1, 64, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(128 + 64, hidden_dim - 1, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, corr_feats: torch.Tensor, disparity: torch.Tensor) -> torch.Tensor:
        """
        Args:
            corr_feats: (B, corr_dim, H, W)
            disparity: (B, 1, H, W)
        Returns:
            (B, hidden_dim, H, W) motion features (hidden_dim - 1 from conv + 1 from disp)
        """
        cor = self.corr_conv(corr_feats)
        disp = self.disp_conv(disparity)
        motion = self.out_conv(torch.cat([cor, disp], dim=1))
        # Append raw disparity as last channel
        return torch.cat([motion, disparity], dim=1)


class ConvGRU(nn.Module):
    """Convolutional GRU with context injection."""

    def __init__(self, hidden_dim: int = 128, input_dim: int = 128 + 128):
        super().__init__()
        self.conv_z = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.conv_r = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.conv_q = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)

    def forward(self, h: torch.Tensor, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, hidden_dim, H, W) previous hidden state
            x: (B, input_dim_partial, H, W) motion features
            context: (B, context_dim, H, W) context features
        Returns:
            (B, hidden_dim, H, W) updated hidden state
        """
        inp = torch.cat([x, context], dim=1)
        hx = torch.cat([h, inp], dim=1)
        z = torch.sigmoid(self.conv_z(hx))
        r = torch.sigmoid(self.conv_r(hx))
        q = torch.tanh(self.conv_q(torch.cat([r * h, inp], dim=1)))
        h = (1 - z) * h + z * q
        return h


class MultiScaleUpdateBlock(nn.Module):
    """Update block for one scale level with configurable disparity scale d.

    At coarse scales (d=16), the GRU operates at low resolution but the
    disparity lookup spans a wider range, enabling 1000+ px disparity.
    """

    def __init__(self, hidden_dim: int = 128, context_dim: int = 128,
                 corr_dim: int = 36, d_scale: int = 1):
        super().__init__()
        self.d_scale = d_scale
        self.motion_encoder = MotionEncoder(corr_dim=corr_dim, hidden_dim=hidden_dim)
        self.gru = ConvGRU(hidden_dim=hidden_dim, input_dim=hidden_dim + context_dim)
        self.flow_head = FlowHead(hidden_dim=hidden_dim, output_dim=1)

    def forward(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        corr_feats: torch.Tensor,
        disparity: torch.Tensor,
    ) -> tuple:
        """One GRU update step.

        Args:
            hidden: (B, hidden_dim, H, W) GRU hidden state
            context: (B, context_dim, H, W) context features
            corr_feats: (B, corr_dim, H, W) correlation lookup features
            disparity: (B, 1, H, W) current disparity estimate
        Returns:
            hidden: updated hidden state
            delta_disp: (B, 1, H, W) disparity update (scaled by d_scale)
        """
        motion = self.motion_encoder(corr_feats, disparity / self.d_scale)
        hidden = self.gru(hidden, motion, context)
        delta_disp = self.flow_head(hidden) * self.d_scale
        return hidden, delta_disp
