"""DLT triangulation of dot correspondences."""

import torch


def triangulate_dlt(
    points1: torch.Tensor,
    points2: torch.Tensor,
    P1: torch.Tensor,
    P2: torch.Tensor,
) -> torch.Tensor:
    """Triangulate 3D points from 2D correspondences using Direct Linear Transform.

    For each correspondence (x1, x2) and projection matrices (P1, P2):
        A = [x1[0]*P1[2] - P1[0],
             x1[1]*P1[2] - P1[1],
             x2[0]*P2[2] - P2[0],
             x2[1]*P2[2] - P2[1]]
    SVD of A gives the solution as the last column of V.

    Args:
        points1: (N, 2) pixel coordinates in camera 1
        points2: (N, 2) pixel coordinates in camera 2
        P1: (3, 4) projection matrix for camera 1
        P2: (3, 4) projection matrix for camera 2
    Returns:
        (N, 3) triangulated 3D points
    """
    N = points1.shape[0]
    device = points1.device

    pts3d = []
    for i in range(N):
        x1, y1 = points1[i, 0], points1[i, 1]
        x2, y2 = points2[i, 0], points2[i, 1]

        A = torch.stack([
            x1 * P1[2] - P1[0],
            y1 * P1[2] - P1[1],
            x2 * P2[2] - P2[0],
            y2 * P2[2] - P2[1],
        ])  # (4, 4)

        _, _, Vh = torch.linalg.svd(A)
        X = Vh[-1]  # last row of V^H
        X = X[:3] / X[3]  # dehomogenize
        pts3d.append(X)

    return torch.stack(pts3d)


def triangulate_dlt_batch(
    points1: torch.Tensor,
    points2: torch.Tensor,
    P1: torch.Tensor,
    P2: torch.Tensor,
) -> torch.Tensor:
    """Batched DLT triangulation (vectorized).

    Args:
        points1: (N, 2), points2: (N, 2)
        P1: (3, 4), P2: (3, 4)
    Returns:
        (N, 3) 3D points
    """
    N = points1.shape[0]
    x1, y1 = points1[:, 0:1], points1[:, 1:2]  # (N, 1)
    x2, y2 = points2[:, 0:1], points2[:, 1:2]

    # Build A matrices: (N, 4, 4)
    A = torch.zeros(N, 4, 4, device=points1.device, dtype=points1.dtype)
    A[:, 0] = x1 * P1[2:3] - P1[0:1]
    A[:, 1] = y1 * P1[2:3] - P1[1:2]
    A[:, 2] = x2 * P2[2:3] - P2[0:1]
    A[:, 3] = y2 * P2[2:3] - P2[1:2]

    _, _, Vh = torch.linalg.svd(A)
    X = Vh[:, -1, :]  # (N, 4)
    return X[:, :3] / X[:, 3:4]
