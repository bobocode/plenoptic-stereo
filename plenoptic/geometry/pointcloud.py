"""Depth map to point cloud conversion and merging."""

import torch


def depth_to_pointcloud(
    depth: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor = None,
    t: torch.Tensor = None,
    mask: torch.Tensor = None,
) -> torch.Tensor:
    """Convert a depth map to a 3D point cloud.

    Args:
        depth: (B, 1, H, W) depth map
        K: (B, 3, 3) intrinsics
        R: (B, 3, 3) optional rotation (camera-to-world)
        t: (B, 3) optional translation (camera-to-world)
        mask: (B, 1, H, W) optional validity mask
    Returns:
        (B, N, 3) point cloud in world coordinates (N = H*W or masked subset)
    """
    B, _, H, W = depth.shape
    device = depth.device
    dtype = depth.dtype

    v_coords, u_coords = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    u_coords = u_coords.unsqueeze(0).expand(B, -1, -1)
    v_coords = v_coords.unsqueeze(0).expand(B, -1, -1)

    fx = K[:, 0, 0].view(B, 1, 1)
    fy = K[:, 1, 1].view(B, 1, 1)
    cx = K[:, 0, 2].view(B, 1, 1)
    cy = K[:, 1, 2].view(B, 1, 1)

    z = depth.squeeze(1)  # (B, H, W)
    x = (u_coords - cx) / fx * z
    y = (v_coords - cy) / fy * z

    points = torch.stack([x, y, z], dim=-1)  # (B, H, W, 3)
    points = points.reshape(B, -1, 3)  # (B, H*W, 3)

    if mask is not None:
        mask_flat = mask.squeeze(1).reshape(B, -1)  # (B, H*W)
        # Apply mask per batch — pad to max valid count
        max_valid = mask_flat.sum(dim=1).max().int().item()
        out = torch.zeros(B, max_valid, 3, device=device, dtype=dtype)
        for b in range(B):
            valid = points[b][mask_flat[b].bool()]
            out[b, :valid.shape[0]] = valid
        points = out

    # Transform to world coordinates
    if R is not None:
        points = torch.bmm(points, R.transpose(1, 2))
        if t is not None:
            points = points + t.unsqueeze(1)

    return points


def merge_pointclouds(clouds: list) -> torch.Tensor:
    """Merge a list of point clouds by concatenation.

    Args:
        clouds: list of (B, N_i, 3) tensors
    Returns:
        (B, sum(N_i), 3) merged point cloud
    """
    return torch.cat(clouds, dim=1)
