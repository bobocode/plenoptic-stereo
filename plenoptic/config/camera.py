"""Camera configuration dataclasses."""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def matrix(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix K."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def matrix_torch(self, device: str = "cpu") -> torch.Tensor:
        """Return 3x3 intrinsic matrix as torch tensor."""
        return torch.tensor(self.matrix(), dtype=torch.float32, device=device)

    @classmethod
    def from_matrix(cls, K: np.ndarray, width: int, height: int) -> CameraIntrinsics:
        return cls(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
                   width=width, height=height)


@dataclass
class CameraExtrinsics:
    """Camera extrinsic parameters (camera-from-world)."""
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous transform."""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    def inverse(self) -> CameraExtrinsics:
        R_inv = self.R.T
        t_inv = -R_inv @ self.t
        return CameraExtrinsics(R=R_inv, t=t_inv)

    def compose(self, other: CameraExtrinsics) -> CameraExtrinsics:
        R = self.R @ other.R
        t = self.R @ other.t + self.t
        return CameraExtrinsics(R=R, t=t)

    def matrix_torch(self, device: str = "cpu") -> torch.Tensor:
        return torch.tensor(self.matrix(), dtype=torch.float32, device=device)


@dataclass
class Camera:
    """Full camera model with intrinsics and extrinsics."""
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics
    modality: str = "rgb"  # "rgb", "polarization", "ir"
    serial: str = ""

    def projection_matrix(self) -> np.ndarray:
        """Return 3x4 projection matrix P = K @ [R|t]."""
        Rt = np.hstack([self.extrinsics.R, self.extrinsics.t[:, None]])
        return self.intrinsics.matrix() @ Rt
