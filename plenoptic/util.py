"""NumPy geometry utilities for projection, unprojection, transforms, and depth maps."""

import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Rigid body transforms
# ---------------------------------------------------------------------------

def transform_points(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply rigid body transformation to 3D points.

    Args:
        points: (N, 3) array of 3D points.
        R: (3, 3) rotation matrix.
        t: (3,) translation vector.

    Returns:
        (N, 3) transformed points.  p' = R @ p + t
    """
    return (R @ points.T).T + t


def compose_transforms(
    R1: np.ndarray, t1: np.ndarray, R2: np.ndarray, t2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compose two rigid body transformations T1 * T2.

    Returns:
        R: (3, 3) composed rotation.
        t: (3,) composed translation.  (R1 @ R2,  R1 @ t2 + t1)
    """
    return R1 @ R2, R1 @ t2 + t1


def inverse_transform(R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Invert a rigid body transformation.

    Returns:
        R_inv: (3, 3)  R^T
        t_inv: (3,)   -R^T @ t
    """
    R_inv = R.T
    t_inv = -R_inv @ t
    return R_inv, t_inv


def to_homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous matrix from R and t."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ---------------------------------------------------------------------------
# Projection / unprojection
# ---------------------------------------------------------------------------

def project_points(points_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project 3D camera-frame points to 2D pixel coordinates.

    Args:
        points_3d: (N, 3) points in camera coordinates (X, Y, Z).
        K: (3, 3) intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].

    Returns:
        (N, 2) pixel coordinates (u, v).
    """
    X, Y, Z = points_3d[:, 0], points_3d[:, 1], points_3d[:, 2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * X / Z + cx
    v = fy * Y / Z + cy
    return np.stack((u, v), axis=1)


def unproject_points(
    pixels: np.ndarray, depths: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """Unproject 2D pixels + depth to 3D camera-frame points.

    Args:
        pixels: (N, 2) pixel coordinates (u, v).
        depths: (N,) depth per pixel.
        K: (3, 3) intrinsic matrix.

    Returns:
        (N, 3) 3D points.  X = (u-cx)/fx * Z,  Y = (v-cy)/fy * Z
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u, v = pixels[:, 0], pixels[:, 1]
    X = (u - cx) / fx * depths
    Y = (v - cy) / fy * depths
    return np.stack((X, Y, depths), axis=1)


def project_world_to_pixel(
    points_world: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """World coordinates -> camera coordinates -> pixel coordinates.

    Args:
        points_world: (N, 3) world-frame points.
        K: (3, 3) intrinsic matrix.
        R: (3, 3) world-to-camera rotation.
        t: (3,) world-to-camera translation.

    Returns:
        (N, 2) pixel coordinates.
    """
    points_camera = transform_points(points_world, R, t)
    return project_points(points_camera, K)


# ---------------------------------------------------------------------------
# Depth map
# ---------------------------------------------------------------------------

def project_to_depth_map(
    points_3d: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Project 3D points to a depth map (z-buffer).

    Args:
        points_3d: (N, 3) points in camera coordinates.
        K: (3, 3) intrinsic matrix.
        width: output image width.
        height: output image height.

    Returns:
        (height, width) depth map.  Each pixel holds the closest projected Z,
        or 0 if no point projects there.
    """
    points_3d = np.asarray(points_3d, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    # Filter points behind camera
    mask = points_3d[:, 2] > 0
    pts = points_3d[mask]

    # Project
    projected = (K @ pts.T).T
    u = projected[:, 0] / projected[:, 2]
    v = projected[:, 1] / projected[:, 2]
    z = pts[:, 2]

    # Round to nearest pixel
    u = np.round(u).astype(int)
    v = np.round(v).astype(int)

    # Bounds check
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[valid], v[valid], z[valid]

    # Z-buffer: sort descending so closer points overwrite farther ones
    order = np.argsort(-z)
    u, v, z = u[order], v[order], z[order]

    depth_map = np.zeros((height, width), dtype=np.float64)
    depth_map[v, u] = z
    return depth_map


# ---------------------------------------------------------------------------
# Reprojection error
# ---------------------------------------------------------------------------

def reprojection_error(
    points_3d: np.ndarray,
    pixels_observed: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute per-point reprojection error.

    Args:
        points_3d: (N, 3) world-frame 3D points.
        pixels_observed: (N, 2) observed pixel coordinates.
        K: (3, 3) intrinsic matrix.
        R: (3, 3) world-to-camera rotation.
        t: (3,) world-to-camera translation.

    Returns:
        errors: (N,) Euclidean reprojection error per point (pixels).
        mean_error: scalar mean error.
    """
    pixels_projected = project_world_to_pixel(points_3d, K, R, t)
    errors = np.linalg.norm(pixels_projected - pixels_observed, axis=1)
    return errors, float(np.mean(errors))
