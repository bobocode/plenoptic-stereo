"""Image and cost-volume warping utilities."""

import torch
import torch.nn.functional as F


def warp_image(
    image: torch.Tensor,
    disparity: torch.Tensor,
    direction: str = "left_to_right",
) -> torch.Tensor:
    """Warp an image using a disparity map.

    Args:
        image: (B, C, H, W) source image
        disparity: (B, 1, H, W) disparity map (positive values)
        direction: "left_to_right" subtracts disparity from x,
                   "right_to_left" adds disparity to x
    Returns:
        (B, C, H, W) warped image
    """
    B, C, H, W = image.shape
    # Create base grid
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=image.device, dtype=image.dtype),
        torch.arange(W, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    grid_x = grid_x.unsqueeze(0).expand(B, -1, -1)  # (B, H, W)
    grid_y = grid_y.unsqueeze(0).expand(B, -1, -1)

    disp = disparity.squeeze(1)  # (B, H, W)
    if direction == "left_to_right":
        grid_x = grid_x - disp
    else:
        grid_x = grid_x + disp

    # Normalize to [-1, 1]
    grid_x = 2.0 * grid_x / (W - 1) - 1.0
    grid_y = 2.0 * grid_y / (H - 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, H, W, 2)

    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def warp_cost_volume(
    cost_volume: torch.Tensor,
    K_ref: torch.Tensor,
    K_aux: torch.Tensor,
    R_ref2aux: torch.Tensor,
    t_ref2aux: torch.Tensor,
    d_scale: int = 1,
) -> torch.Tensor:
    """Warp an auxiliary cost volume to the reference frame via geometric reprojection.

    For each (u, v, d) in the reference volume, unproject to 3D using reference K,
    transform to auxiliary frame, reproject to get (u', d') in auxiliary, bilinear sample.

    Args:
        cost_volume: (B, D, H, W) auxiliary cost volume
        K_ref: (B, 3, 3) reference intrinsics
        K_aux: (B, 3, 3) auxiliary intrinsics
        R_ref2aux: (B, 3, 3) rotation from ref to aux
        t_ref2aux: (B, 3) translation from ref to aux (in metres)
        d_scale: disparity scale factor at this resolution level
    Returns:
        (B, D, H, W) warped cost volume in reference frame
    """
    B, D, H, W = cost_volume.shape
    device = cost_volume.device
    dtype = cost_volume.dtype

    # Pixel grid
    v_coords, u_coords = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    # Disparity candidates
    d_vals = torch.arange(D, device=device, dtype=dtype) * d_scale  # actual disparity values

    # Expand to (B, D, H, W)
    u = u_coords[None, None].expand(B, D, H, W)
    v = v_coords[None, None].expand(B, D, H, W)
    d = d_vals[None, :, None, None].expand(B, D, H, W)

    # Unproject reference pixels to 3D: depth = f*b / d, but we use normalized coords
    # Instead we work in disparity space directly:
    # x_right = u - d in reference right image -> auxiliary coords via calibration
    fx_ref = K_ref[:, 0, 0].view(B, 1, 1, 1)
    fy_ref = K_ref[:, 1, 1].view(B, 1, 1, 1)
    cx_ref = K_ref[:, 0, 2].view(B, 1, 1, 1)
    cy_ref = K_ref[:, 1, 2].view(B, 1, 1, 1)

    # Avoid division by zero for zero disparity
    safe_d = d.clamp(min=0.1)

    # Unproject to 3D (arbitrary baseline, depth = fx * baseline / d, but baseline cancels)
    # Use unit baseline: Z = fx / d
    Z = fx_ref / safe_d
    X = (u - cx_ref) / fx_ref * Z
    Y = (v - cy_ref) / fy_ref * Z

    # Stack to (B, D*H*W, 3)
    pts = torch.stack([X, Y, Z], dim=-1).reshape(B, -1, 3)

    # Transform to auxiliary frame
    pts_aux = torch.bmm(pts, R_ref2aux.transpose(1, 2)) + t_ref2aux[:, None, :]

    # Project to auxiliary image
    fx_aux = K_aux[:, 0, 0].view(B, 1)
    fy_aux = K_aux[:, 1, 1].view(B, 1)
    cx_aux = K_aux[:, 0, 2].view(B, 1)
    cy_aux = K_aux[:, 1, 2].view(B, 1)

    Z_aux = pts_aux[:, :, 2].clamp(min=1e-6)
    u_aux = fx_aux * pts_aux[:, :, 0] / Z_aux + cx_aux
    d_aux = fx_aux / Z_aux  # disparity in aux frame

    # Reshape back to (B, D, H, W)
    u_aux = u_aux.reshape(B, D, H, W)
    d_aux = d_aux.reshape(B, D, H, W)

    # Normalize for grid_sample: u_aux -> W dim, d_aux -> D dim
    u_norm = 2.0 * u_aux / (W - 1) - 1.0
    d_norm = 2.0 * (d_aux / d_scale) / (D - 1) - 1.0  # map disparity index

    # grid_sample expects (B, D_out, H*W, 2) treating cost_volume as (B, 1, D, W) per row
    # We sample per scanline: reshape cost_volume to (B*H, 1, D, W)
    cv = cost_volume.permute(0, 2, 1, 3).reshape(B * H, 1, D, W)
    grid = torch.stack([u_norm, d_norm], dim=-1)  # (B, D, H, W, 2)
    grid = grid.permute(0, 2, 1, 3, 4).reshape(B * H, D, W, 2)

    warped = F.grid_sample(cv, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    warped = warped.reshape(B, H, D, W).permute(0, 2, 1, 3)  # (B, D, H, W)
    return warped
