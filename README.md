# Plenoptic 3D Vision System

Research-grade PyTorch implementation of the plenoptic stereo vision system from:

> **A Plenoptic 3D Vision System**
> Kalra et al., ACM Transactions on Graphics (SIGGRAPH Asia 2024)
> [Project Page](https://www.intrinsic.ai/publications/siggraphasia2024)

A multi-modal (RGB, polarization, IR), multi-baseline deep stereo system for industrial robotics 3D reconstruction.

> **Disclaimer:** This project was built entirely via vibe coding and has **not been tested**. Use at your own risk — there may be bugs, shape mismatches, or other issues that only surface at runtime.

## Architecture

**P-Stereo** extends RAFT-Stereo with three key innovations:

1. **Multi-modal feature fusion** — RGB + AOLP + DOLP share a backbone (features summed); IR has a separate backbone
2. **Cost volume fusion** — auxiliary cost volumes are geometrically warped to the reference frame and summed
3. **Disparity scale parameter** — coarse-to-fine GRU iterations with scales (16, 4, 1) enable 1000+ px disparity ranges

## Project Structure

```
plenoptic/
├── util.py                   # NumPy geometry utilities (projection, transforms, depth maps)
├── config/                   # Camera and system dataclasses
├── geometry/                 # PyTorch-native transforms, disparity, warp, pointcloud
├── model/                    # P-Stereo network
│   ├── submodules.py         # ResidualBlock, FlowHead, ConvexUpsample
│   ├── extractor.py          # SharedBackbone, ContextEncoder
│   ├── corr.py               # CorrBlock1D (1D stereo correlation + pyramid)
│   ├── corr_fusion.py        # Cost volume warping and fusion
│   ├── update.py             # MotionEncoder, ConvGRU, MultiScaleUpdateBlock
│   └── p_stereo.py           # Top-level PStereo module
├── isp/                      # Image signal processing (HDR, polarization)
├── calibration/              # IR dot detection, DLT, ICP, bundle adjustment
├── data/                     # Synthetic dataset loader + augmentations
├── losses/                   # Sequence loss (exponentially weighted)
├── metrics/                  # CAM, EPE, D1, Chamfer distance
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
└── infer.py                  # End-to-end inference pipeline
```

## Installation

```bash
pip install -e .
```

For EXR file support (Mitsuba 3 rendered data):
```bash
pip install -e ".[exr]"
```

## Quick Start

### Forward pass smoke test

```python
import torch
from plenoptic.model import PStereo
from plenoptic.config import PStereoConfig

model = PStereo(PStereoConfig())
B, H, W = 1, 256, 320

output = model(
    left_rgb_polar=torch.randn(B, 5, H, W),
    right_rgb_polar=torch.randn(B, 5, H, W),
)
print(output["disparity"].shape)  # (1, 1, 256, 320)
```

### Training

```bash
python -m plenoptic.train --data_dir /path/to/synthetic_data --batch_size 4 --num_steps 200000
```

### Evaluation

```bash
python -m plenoptic.evaluate --checkpoint checkpoints/pstereo.pth --data_dir /path/to/data --split val
```

### Inference

```python
from plenoptic.infer import PlenopticInferencePipeline

pipeline = PlenopticInferencePipeline(checkpoint_path="checkpoints/pstereo.pth")
result = pipeline(raw_left, raw_right, K)
# result["disparity"], result["depth"], result["pointcloud"]
```

## Synthetic Data

Training uses scenes rendered with [Mitsuba 3](https://www.mitsuba-renderer.org/). Expected per-scene layout:

```
scene_dir/
├── left_rgb.exr
├── right_rgb.exr
├── left_polar_{0,60,120}.exr
├── right_polar_{0,60,120}.exr
├── left_ir.exr
├── right_ir.exr
├── disparity.npy
└── depth.npy
```

## Citation

```bibtex
@article{kalra2024plenoptic,
  title={A Plenoptic 3D Vision System},
  author={Kalra, Agastya and Taamazyan, Vage and Dall'olio, Alberto and Khanna, Raghav and Gerlich, Tomas and Giannopoulou, Georgia and Stoppi, Guy and Baxter, Daniel and Ghosh, Abhijit and Szeliski, Rick and Venkataraman, Kartik},
  journal={ACM Transactions on Graphics (SIGGRAPH Asia)},
  year={2024}
}
```

## License

MIT
