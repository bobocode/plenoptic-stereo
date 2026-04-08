"""Full calibration pipeline: detect -> triangulate -> ICP -> bundle adjustment."""

import torch
from .dot_detection import detect_ir_dots
from .triangulation import triangulate_dlt_batch
from .icp import icp_point_to_plane
from .bundle_adjust import bundle_adjust


def auto_calibrate(
    ir_images: list,
    backgrounds: list = None,
    projection_matrices: list = None,
    intrinsics: list = None,
    reference_points: torch.Tensor = None,
    detection_threshold: float = 0.3,
    nms_radius: int = 5,
    icp_iterations: int = 50,
    ba_steps: int = 200,
) -> dict:
    """Full auto-calibration pipeline.

    Steps:
    1. Detect IR dots in all cameras
    2. Match correspondences (by nearest neighbor in epipolar band)
    3. Triangulate initial 3D points via DLT
    4. Refine with ICP against reference if provided
    5. Bundle adjustment for final optimization

    Args:
        ir_images: list of (1, 1, H, W) IR images per camera
        backgrounds: optional list of background images
        projection_matrices: list of (3, 4) initial projection matrices
        intrinsics: list of (3, 3) intrinsic matrices
        reference_points: (M, 3) optional reference 3D points for ICP
        detection_threshold: dot detection threshold
        nms_radius: NMS radius for dot detection
        icp_iterations: max ICP iterations
        ba_steps: bundle adjustment steps
    Returns:
        dict with "points_3d", "rotations", "translations"
    """
    num_cameras = len(ir_images)
    device = ir_images[0].device

    # Step 1: Detect dots in all cameras
    all_dots = []
    for i, ir_img in enumerate(ir_images):
        bg = backgrounds[i] if backgrounds else None
        dots = detect_ir_dots(ir_img, background=bg,
                              threshold=detection_threshold, nms_radius=nms_radius)
        all_dots.append(dots[0])  # single batch

    # Step 2: Match correspondences between camera 0 and each other camera
    # Simple nearest-neighbor matching along epipolar lines (horizontal for rectified)
    correspondences = []
    ref_dots = all_dots[0]
    for i in range(1, num_cameras):
        aux_dots = all_dots[i]
        if len(ref_dots) == 0 or len(aux_dots) == 0:
            correspondences.append((torch.zeros(0, 2, device=device),
                                    torch.zeros(0, 2, device=device)))
            continue

        # Match by nearest y-coordinate (epipolar constraint for roughly rectified cameras)
        dists = torch.cdist(ref_dots, aux_dots)
        min_idx = dists.argmin(dim=1)
        matched_aux = aux_dots[min_idx]
        correspondences.append((ref_dots, matched_aux))

    # Step 3: Triangulate using first pair
    if projection_matrices and len(correspondences) > 0:
        pts1, pts2 = correspondences[0]
        if len(pts1) > 0:
            points_3d = triangulate_dlt_batch(
                pts1, pts2, projection_matrices[0], projection_matrices[1]
            )
        else:
            points_3d = torch.zeros(0, 3, device=device)
    else:
        points_3d = torch.zeros(0, 3, device=device)

    # Step 4: ICP refinement against reference
    if reference_points is not None and len(points_3d) > 0:
        R_icp, t_icp = icp_point_to_plane(
            points_3d, reference_points, max_iterations=icp_iterations
        )
        points_3d = (R_icp @ points_3d.T).T + t_icp

    # Step 5: Bundle adjustment
    if intrinsics and len(points_3d) > 0:
        observations = []
        # Camera 0 observes all points
        observations.append((0, torch.arange(len(points_3d), device=device), ref_dots[:len(points_3d)]))
        # Other cameras
        for i, (pts1, pts2) in enumerate(correspondences):
            n = min(len(pts2), len(points_3d))
            if n > 0:
                observations.append((i + 1, torch.arange(n, device=device), pts2[:n]))

        points_3d, rotations, translations = bundle_adjust(
            points_3d, observations, intrinsics,
            num_cameras=num_cameras, num_steps=ba_steps,
        )
    else:
        rotations = [torch.eye(3, device=device)] * num_cameras
        translations = [torch.zeros(3, device=device)] * num_cameras

    return {
        "points_3d": points_3d,
        "rotations": rotations,
        "translations": translations,
        "detections": all_dots,
        "correspondences": correspondences,
    }
