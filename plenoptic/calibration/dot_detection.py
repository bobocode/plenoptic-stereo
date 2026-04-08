"""IR dot centroid detection: background subtract, local maxima, quadratic fit."""

import torch
import torch.nn.functional as F


def detect_ir_dots(
    ir_image: torch.Tensor,
    background: torch.Tensor = None,
    threshold: float = 0.3,
    nms_radius: int = 5,
    max_dots: int = 5000,
) -> list:
    """Detect IR dot centroids in an infrared image.

    Pipeline: subtract background -> threshold -> local maxima NMS -> quadratic sub-pixel fit.

    Args:
        ir_image: (B, 1, H, W) IR image
        background: (B, 1, H, W) background image for subtraction (optional)
        threshold: detection threshold after subtraction
        nms_radius: radius for non-maximum suppression
        max_dots: maximum number of dots to return per image
    Returns:
        list of (N_b, 2) tensors of sub-pixel (x, y) centroids, one per batch
    """
    B, _, H, W = ir_image.shape

    # Background subtraction
    if background is not None:
        img = (ir_image - background).clamp(min=0)
    else:
        img = ir_image

    # Local maxima via max pooling NMS
    pad = nms_radius
    pooled = F.max_pool2d(img, kernel_size=2*nms_radius+1, stride=1, padding=pad)
    is_max = (img == pooled) & (img > threshold)

    results = []
    for b in range(B):
        # Get maxima locations
        mask = is_max[b, 0]  # (H, W)
        ys, xs = torch.where(mask)

        if len(xs) == 0:
            results.append(torch.zeros(0, 2, device=ir_image.device))
            continue

        # Sort by intensity, keep top max_dots
        intensities = img[b, 0, ys, xs]
        if len(xs) > max_dots:
            topk = torch.topk(intensities, max_dots)
            xs, ys = xs[topk.indices], ys[topk.indices]

        # Quadratic sub-pixel refinement
        centroids = []
        img_b = img[b, 0]
        for xi, yi in zip(xs, ys):
            x, y = xi.item(), yi.item()
            # Fit parabola in x
            if 1 <= x < W-1:
                dx = 0.5 * (img_b[y, x+1] - img_b[y, x-1]) / \
                     (2*img_b[y, x] - img_b[y, x-1] - img_b[y, x+1] + 1e-8)
                dx = dx.clamp(-0.5, 0.5).item()
            else:
                dx = 0.0
            # Fit parabola in y
            if 1 <= y < H-1:
                dy = 0.5 * (img_b[y+1, x] - img_b[y-1, x]) / \
                     (2*img_b[y, x] - img_b[y-1, x] - img_b[y+1, x] + 1e-8)
                dy = dy.clamp(-0.5, 0.5).item()
            else:
                dy = 0.0

            centroids.append([x + dx, y + dy])

        results.append(torch.tensor(centroids, device=ir_image.device, dtype=ir_image.dtype))

    return results
