"""Bundle adjustment via torch.optim for refining camera extrinsics and 3D points."""

import torch
import torch.nn as nn


class BundleAdjustment(nn.Module):
    """Differentiable bundle adjustment.

    Optimizes camera extrinsics (as axis-angle + translation) and 3D points
    to minimize reprojection error.
    """

    def __init__(
        self,
        num_cameras: int,
        points_3d: torch.Tensor,
        intrinsics: list,
    ):
        """
        Args:
            num_cameras: number of cameras
            points_3d: (N, 3) initial 3D point estimates
            intrinsics: list of (3, 3) intrinsic matrices per camera
        """
        super().__init__()
        # Camera extrinsics as axis-angle (3,) + translation (3,)
        self.cam_axisangle = nn.Parameter(torch.zeros(num_cameras, 3))
        self.cam_translation = nn.Parameter(torch.zeros(num_cameras, 3))
        self.points = nn.Parameter(points_3d.clone())
        self.intrinsics = intrinsics

    @staticmethod
    def axisangle_to_rotation(axisangle: torch.Tensor) -> torch.Tensor:
        """Convert axis-angle to rotation matrix via Rodrigues formula.

        Args:
            axisangle: (3,) axis-angle vector
        Returns:
            (3, 3) rotation matrix
        """
        theta = axisangle.norm()
        if theta < 1e-8:
            return torch.eye(3, device=axisangle.device, dtype=axisangle.dtype)
        k = axisangle / theta
        K = torch.zeros(3, 3, device=axisangle.device, dtype=axisangle.dtype)
        K[0, 1] = -k[2]
        K[0, 2] = k[1]
        K[1, 0] = k[2]
        K[1, 2] = -k[0]
        K[2, 0] = -k[1]
        K[2, 1] = k[0]
        R = torch.eye(3, device=axisangle.device, dtype=axisangle.dtype) + \
            torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)
        return R

    def project(self, cam_idx: int, point_indices: torch.Tensor) -> torch.Tensor:
        """Project 3D points through a camera.

        Args:
            cam_idx: camera index
            point_indices: (M,) indices into self.points
        Returns:
            (M, 2) projected pixel coordinates
        """
        R = self.axisangle_to_rotation(self.cam_axisangle[cam_idx])
        t = self.cam_translation[cam_idx]
        K = self.intrinsics[cam_idx]

        pts = self.points[point_indices]  # (M, 3)
        pts_cam = (R @ pts.T).T + t  # (M, 3)

        # Project
        px = K[0, 0] * pts_cam[:, 0] / pts_cam[:, 2] + K[0, 2]
        py = K[1, 1] * pts_cam[:, 1] / pts_cam[:, 2] + K[1, 2]
        return torch.stack([px, py], dim=1)

    def reprojection_error(self, observations: list) -> torch.Tensor:
        """Compute total reprojection error.

        Args:
            observations: list of (cam_idx, point_indices, pixel_coords)
                where pixel_coords is (M, 2)
        Returns:
            scalar loss
        """
        total = torch.tensor(0.0, device=self.points.device)
        count = 0
        for cam_idx, pt_indices, observed_px in observations:
            projected = self.project(cam_idx, pt_indices)
            err = (projected - observed_px.to(self.points.device)) ** 2
            total = total + err.sum()
            count += len(pt_indices)
        return total / max(count, 1)


def bundle_adjust(
    points_3d: torch.Tensor,
    observations: list,
    intrinsics: list,
    num_cameras: int,
    lr: float = 1e-3,
    num_steps: int = 200,
) -> tuple:
    """Run bundle adjustment.

    Args:
        points_3d: (N, 3) initial 3D points
        observations: list of (cam_idx, point_indices_tensor, pixel_coords_tensor)
        intrinsics: list of (3, 3) numpy or tensor intrinsics
        num_cameras: number of cameras
        lr: learning rate
        num_steps: optimization steps
    Returns:
        (optimized_points, cam_rotations, cam_translations)
    """
    device = points_3d.device
    K_tensors = []
    for K in intrinsics:
        if not isinstance(K, torch.Tensor):
            K = torch.tensor(K, dtype=torch.float32, device=device)
        K_tensors.append(K.to(device))

    ba = BundleAdjustment(num_cameras, points_3d, K_tensors).to(device)
    optimizer = torch.optim.Adam(ba.parameters(), lr=lr)

    for step in range(num_steps):
        optimizer.zero_grad()
        loss = ba.reprojection_error(observations)
        loss.backward()
        optimizer.step()

    # Extract results
    rotations = []
    translations = []
    for i in range(num_cameras):
        R = ba.axisangle_to_rotation(ba.cam_axisangle[i]).detach()
        t = ba.cam_translation[i].detach()
        rotations.append(R)
        translations.append(t)

    return ba.points.detach(), rotations, translations
