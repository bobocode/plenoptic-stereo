"""System-level configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np

from .camera import Camera


@dataclass
class StereoPairConfig:
    """A stereo pair: left (reference) and right cameras."""
    left: Camera
    right: Camera
    baseline: float = 0.0  # metres

    def __post_init__(self):
        if self.baseline == 0.0:
            diff = self.left.extrinsics.t - self.right.extrinsics.t
            self.baseline = float(np.linalg.norm(diff))

    @property
    def modality(self) -> str:
        return self.left.modality


@dataclass
class StereoUnitConfig:
    """A stereo unit containing multiple stereo pairs sharing a reference camera."""
    reference_pair: StereoPairConfig
    auxiliary_pairs: List[StereoPairConfig] = field(default_factory=list)

    @property
    def all_pairs(self) -> List[StereoPairConfig]:
        return [self.reference_pair] + self.auxiliary_pairs

    @property
    def num_pairs(self) -> int:
        return 1 + len(self.auxiliary_pairs)


@dataclass
class SystemConfig:
    """Full plenoptic system configuration."""
    units: List[StereoUnitConfig] = field(default_factory=list)
    name: str = "plenoptic_system"


@dataclass
class PStereoConfig:
    """Configuration for the P-Stereo network."""
    # Feature extraction
    feature_dims: int = 256
    context_dims: int = 256  # split into hidden_dim + context_dim
    hidden_dim: int = 128
    context_dim: int = 128

    # Correlation
    corr_radius: int = 4
    corr_levels: int = 4

    # Multi-scale GRU iterations
    n_gru_iters: Tuple[int, ...] = (6, 4, 12)  # at 1/16, 1/8, 1/4
    disparity_scales: Tuple[int, ...] = (16, 4, 1)  # d_scale at each level

    # Input modalities
    rgb_channels: int = 3
    polar_channels: int = 2  # AOLP + DOLP
    ir_channels: int = 1

    # Training
    max_disp: int = 512
    mixed_precision: bool = True

    # Number of stereo pairs (reference + auxiliary)
    num_pairs: int = 3  # default: 1 reference + 2 auxiliary
