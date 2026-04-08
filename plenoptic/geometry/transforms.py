"""PyTorch-native batched rigid transforms (GPU, differentiable)."""

import torch


def batched_rigid_transform(
    points: torch.Tensor, R: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """Apply rigid transform to batched points.

    Args:
        points: (B, N, 3)
        R: (B, 3, 3)
        t: (B, 3) or (B, 1, 3)
    Returns:
        (B, N, 3) transformed points
    """
    if t.dim() == 2:
        t = t.unsqueeze(1)  # (B, 1, 3)
    return torch.bmm(points, R.transpose(1, 2)) + t


def batched_compose(
    R1: torch.Tensor, t1: torch.Tensor,
    R2: torch.Tensor, t2: torch.Tensor
) -> tuple:
    """Compose two batched rigid transforms: T1 * T2.

    Args:
        R1, t1: (B, 3, 3), (B, 3)
        R2, t2: (B, 3, 3), (B, 3)
    Returns:
        R: (B, 3, 3), t: (B, 3)
    """
    R = torch.bmm(R1, R2)
    t = torch.bmm(R1, t2.unsqueeze(-1)).squeeze(-1) + t1
    return R, t


def batched_inverse(R: torch.Tensor, t: torch.Tensor) -> tuple:
    """Invert batched rigid transform.

    Args:
        R: (B, 3, 3), t: (B, 3)
    Returns:
        R_inv: (B, 3, 3), t_inv: (B, 3)
    """
    R_inv = R.transpose(1, 2)
    t_inv = -torch.bmm(R_inv, t.unsqueeze(-1)).squeeze(-1)
    return R_inv, t_inv


def build_homogeneous(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Build 4x4 homogeneous matrix from R, t.

    Args:
        R: (B, 3, 3), t: (B, 3)
    Returns:
        T: (B, 4, 4)
    """
    B = R.shape[0]
    T = torch.eye(4, device=R.device, dtype=R.dtype).unsqueeze(0).expand(B, -1, -1).clone()
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T
