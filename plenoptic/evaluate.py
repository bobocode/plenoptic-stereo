"""Evaluation on real/synthetic datasets."""

import argparse
import torch
from torch.utils.data import DataLoader

from .config.system import PStereoConfig
from .model.p_stereo import PStereo
from .data.synthetic_dataset import SyntheticStereoDataset
from .metrics.standard import epe, d1_metric
from .metrics.cam import collision_avoidance_metric
from .geometry.disparity import disparity_to_depth
from .train import build_inputs


@torch.no_grad()
def evaluate(
    checkpoint_path: str,
    data_dir: str,
    split: str = "val",
    batch_size: int = 1,
    focal_length: float = 1000.0,
    baseline: float = 0.1,
    safety_margin: float = 0.05,
    num_workers: int = 2,
) -> dict:
    """Run evaluation and compute metrics.

    Returns:
        dict with aggregate metrics: epe, d1, fnr, fpr
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PStereoConfig()
    model = PStereo(cfg).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dataset = SyntheticStereoDataset(data_dir, split=split)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

    total_epe = 0.0
    total_d1 = 0.0
    total_fnr = 0.0
    total_fpr = 0.0
    count = 0

    for sample in loader:
        inputs = build_inputs(sample, device)
        if inputs["disp_gt"] is None:
            continue

        output = model(
            left_rgb_polar=inputs["left_rgb_polar"],
            right_rgb_polar=inputs["right_rgb_polar"],
            left_ir=inputs["left_ir"],
            right_ir=inputs["right_ir"],
        )

        pred_disp = output["disparity"]
        gt_disp = inputs["disp_gt"]
        valid = (gt_disp > 0) & (gt_disp < cfg.max_disp)

        total_epe += epe(pred_disp, gt_disp, valid).item()
        total_d1 += d1_metric(pred_disp, gt_disp, valid).item()

        # CAM metric
        pred_depth = disparity_to_depth(pred_disp, focal_length, baseline)
        gt_depth = disparity_to_depth(gt_disp, focal_length, baseline)
        cam = collision_avoidance_metric(pred_depth, gt_depth, safety_margin, valid)
        total_fnr += cam["fnr"]
        total_fpr += cam["fpr"]

        count += 1

    if count == 0:
        return {"epe": 0, "d1": 0, "fnr": 0, "fpr": 0}

    results = {
        "epe": total_epe / count,
        "d1": total_d1 / count,
        "fnr": total_fnr / count,
        "fpr": total_fpr / count,
        "num_samples": count,
    }

    print(f"Evaluation Results ({count} samples):")
    print(f"  EPE: {results['epe']:.3f}")
    print(f"  D1:  {results['d1']:.4f}")
    print(f"  FNR: {results['fnr']:.4f}")
    print(f"  FPR: {results['fpr']:.4f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate P-Stereo")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--focal_length", type=float, default=1000.0)
    parser.add_argument("--baseline", type=float, default=0.1)
    args = parser.parse_args()

    evaluate(args.checkpoint, args.data_dir, args.split,
             focal_length=args.focal_length, baseline=args.baseline)
