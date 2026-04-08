"""Point-to-plane Iterative Closest Point (ICP)."""

import torch


def estimate_normals(points: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Estimate point normals using k-nearest neighbors PCA.

    Args:
        points: (N, 3)
        k: number of neighbors
    Returns:
        (N, 3) unit normals
    """
    N = points.shape[0]
    k = min(k, N)

    # Pairwise distances
    dists = torch.cdist(points.unsqueeze(0), points.unsqueeze(0)).squeeze(0)  # (N, N)
    _, indices = dists.topk(k, dim=1, largest=False)  # (N, k)

    normals = torch.zeros_like(points)
    for i in range(N):
        neighbors = points[indices[i]]  # (k, 3)
        centered = neighbors - neighbors.mean(dim=0, keepdim=True)
        cov = centered.T @ centered / k
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        normals[i] = eigenvectors[:, 0]  # smallest eigenvalue

    return normals


def icp_point_to_plane(
    source: torch.Tensor,
    target: torch.Tensor,
    target_normals: torch.Tensor = None,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
    initial_R: torch.Tensor = None,
    initial_t: torch.Tensor = None,
) -> tuple:
    """Point-to-plane ICP alignment.

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud
        target_normals: (M, 3) target normals (computed if None)
        max_iterations: max ICP iterations
        tolerance: convergence threshold on transform change
        initial_R: (3, 3) initial rotation
        initial_t: (3,) initial translation
    Returns:
        R: (3, 3) rotation, t: (3,) translation, source -> target
    """
    if target_normals is None:
        target_normals = estimate_normals(target)

    R = initial_R if initial_R is not None else torch.eye(3, device=source.device, dtype=source.dtype)
    t = initial_t if initial_t is not None else torch.zeros(3, device=source.device, dtype=source.dtype)

    src = source.clone()

    for iteration in range(max_iterations):
        # Transform source
        transformed = (R @ src.T).T + t

        # Find closest target points
        dists = torch.cdist(transformed.unsqueeze(0), target.unsqueeze(0)).squeeze(0)
        closest_idx = dists.argmin(dim=1)  # (N,)
        closest_pts = target[closest_idx]
        closest_normals = target_normals[closest_idx]

        # Point-to-plane linearized system
        # For small rotation angles (alpha, beta, gamma):
        # (R_delta @ p + t_delta - q) . n = 0
        # [n x p | n] @ [alpha, beta, gamma, tx, ty, tz]^T = (q - p) . n
        p = transformed
        q = closest_pts
        n = closest_normals

        cross = torch.cross(p, n, dim=1)  # (N, 3)
        A = torch.cat([cross, n], dim=1)  # (N, 6)
        b = ((q - p) * n).sum(dim=1)  # (N,)

        # Solve least squares
        result = torch.linalg.lstsq(A, b.unsqueeze(-1))
        x = result.solution.squeeze(-1)  # (6,)

        alpha, beta, gamma = x[0], x[1], x[2]
        dt = x[3:6]

        # Small angle rotation matrix
        dR = torch.eye(3, device=source.device, dtype=source.dtype)
        dR[0, 1] = -gamma
        dR[0, 2] = beta
        dR[1, 0] = gamma
        dR[1, 2] = -alpha
        dR[2, 0] = -beta
        dR[2, 1] = alpha

        # Update
        R = dR @ R
        t = dR @ t + dt

        if x.norm() < tolerance:
            break

    return R, t
