"""Training script: AdamW, OneCycleLR, mixed precision, gradient clipping."""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from .config.system import PStereoConfig
from .model.p_stereo import PStereo
from .data.synthetic_dataset import SyntheticStereoDataset
from .data.augmentations import StereoAugmentor
from .losses.sequence_loss import sequence_loss


def build_inputs(sample: dict, device: torch.device) -> dict:
    """Prepare model inputs from a dataset sample."""
    left_rgb = sample["left_rgb"].to(device)
    right_rgb = sample["right_rgb"].to(device)
    disp_gt = sample["disparity"].to(device) if "disparity" in sample else None

    # Build RGB+polar concatenation
    left_polar = []
    right_polar = []
    if "left_aolp" in sample and "left_dolp" in sample:
        left_polar = [sample["left_aolp"].to(device), sample["left_dolp"].to(device)]
        right_polar = [sample["right_aolp"].to(device), sample["right_dolp"].to(device)]

    if left_polar:
        left_input = torch.cat([left_rgb] + left_polar, dim=1)
        right_input = torch.cat([right_rgb] + right_polar, dim=1)
    else:
        # Pad to expected channels if no polarization
        B, _, H, W = left_rgb.shape
        pad = torch.zeros(B, 2, H, W, device=device)
        left_input = torch.cat([left_rgb, pad], dim=1)
        right_input = torch.cat([right_rgb, pad], dim=1)

    left_ir = sample.get("left_ir")
    right_ir = sample.get("right_ir")
    if left_ir is not None:
        left_ir = left_ir.to(device)
    if right_ir is not None:
        right_ir = right_ir.to(device)

    return {
        "left_rgb_polar": left_input,
        "right_rgb_polar": right_input,
        "left_ir": left_ir,
        "right_ir": right_ir,
        "disp_gt": disp_gt,
    }


def train(
    data_dir: str,
    output_dir: str = "checkpoints",
    num_steps: int = 200000,
    batch_size: int = 4,
    lr: float = 2e-4,
    grad_clip: float = 1.0,
    gamma: float = 0.9,
    crop_size: tuple = (384, 512),
    mixed_precision: bool = True,
    num_workers: int = 4,
    save_freq: int = 10000,
    log_freq: int = 100,
):
    """Main training loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config
    cfg = PStereoConfig(mixed_precision=mixed_precision)

    # Model
    model = PStereo(cfg).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    # Scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=num_steps,
        pct_start=0.05, anneal_strategy="cos",
    )

    # AMP
    scaler = GradScaler("cuda", enabled=mixed_precision)

    # Dataset
    augmentor = StereoAugmentor(crop_size=crop_size)
    dataset = SyntheticStereoDataset(data_dir, split="train", augmentor=augmentor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, pin_memory=True, drop_last=True)

    # Training loop
    model.train()
    data_iter = iter(loader)
    os.makedirs(output_dir, exist_ok=True)

    for step in range(1, num_steps + 1):
        try:
            sample = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            sample = next(data_iter)

        inputs = build_inputs(sample, device)

        optimizer.zero_grad()

        with autocast(device_type=device.type, enabled=mixed_precision):
            output = model(
                left_rgb_polar=inputs["left_rgb_polar"],
                right_rgb_polar=inputs["right_rgb_polar"],
                left_ir=inputs["left_ir"],
                right_ir=inputs["right_ir"],
            )
            loss, metrics = sequence_loss(
                output["disparity_sequence"],
                inputs["disp_gt"],
                gamma=gamma,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % log_freq == 0:
            print(f"Step {step}/{num_steps} | Loss: {metrics['loss']:.4f} | "
                  f"EPE: {metrics['epe']:.3f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        if step % save_freq == 0:
            path = os.path.join(output_dir, f"pstereo_{step:07d}.pth")
            torch.save({
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, path)
            print(f"Saved checkpoint: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train P-Stereo")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", default="checkpoints")
    parser.add_argument("--num_steps", type=int, default=200000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[384, 512])
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        crop_size=tuple(args.crop_size),
        mixed_precision=not args.no_amp,
    )
