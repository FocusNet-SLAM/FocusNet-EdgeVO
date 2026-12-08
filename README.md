# FocusNet-EdgeVO

**A Lightweight RGB-D Visual SLAM System with CNN-Based Dynamic Feature Masking for Resource-Constrained Environments**

*Official code, pretrained weights, and evaluation scripts for FocusNet / FocusNetLight RGB-D Visual Odometry & SLAM.*

**Authors:**  
- **Madhu Sudan M P**\* (JSS Science and Technology University, Mysuru, India) — `madhusudan.mp@jssstuniv.in`  
- **Sudarshan Patil Kulkarni** (JSS Science and Technology University, Mysuru, India) — `sudarshan_pk@jssstuniv.in`  
- **Aprameya C V** (JSS Science and Technology University, Mysuru, India) — `aprameyacv01@gmail.com`  

---

## Overview

`FocusNet-EdgeVO` provides a lightweight dynamic-aware RGB-D visual odometry / SLAM front-end engineered for CPU-constrained edge platforms (4-core CPUs, Raspberry Pi 4, Jetson Nano). Its pipeline combines:

1. **Lightweight Dynamic Feature Masking CNN (`src/focusnet/mask.py`)**:
   - `FocusNetV2`: Multi-scale depthwise-separable encoder-decoder with a single Convolutional Block Attention Module (`CBAM`) stage (**41,779 trainable parameters**, 167.1 KB FP32 memory footprint; checkpoint included in `weights/focusnet_main.pt`).
   - `DynamicMaskNet`: Ultra-compact variant (`variant="main"` with 5,571 parameters; `variant="light"` without attention at 497 parameters; checkpoint included in `weights/focusnet_tiny_main.pt`).
2. **Masked Feature Extraction & Spatial Grid Selection (`src/focusnet/vo.py`)**:
   - Suppresses keypoints in high-probability dynamic regions ($M_{ij} > 0.5$) prior to ORB descriptor matching with automatic minimum-feature fallback and spatial grid bucketing (`8x10` cells).
3. **Depth Consistency Gating & RANSAC-PnP Pose Estimation (`src/focusnet/enhanced_vo.py`)**:
   - Filters candidate correspondences using bounded absolute ($\tau_{\text{depth,abs}} = 0.15\,\text{m}$) and relative ($\tau_{\text{depth,rel}} = 0.10$) depth checks, kinematic motion-prior seeding, SQPNP-RANSAC, and iterative PnP refinement.

---

## Repository Structure

```text
FocusNet-EdgeVO/
├── Dockerfile                  # Reproducible Python 3.10 + PyTorch + OpenCV image
├── pyproject.toml              # Package metadata (pip install -e .)
├── requirements.txt            # Core Python dependencies
├── weights/
│   ├── focusnet_main.pt        # Pretrained FocusNetV2 checkpoint (41,779 params)
│   ├── focusnet_tiny_main.pt   # Pretrained DynamicMaskNet checkpoint (5,571 params)
│   └── focusnet_main_metrics.json
├── src/focusnet/
│   ├── mask.py                 # CNN models (FocusNetV2, DynamicMaskNet, CBAM) & training
│   ├── vo.py                   # Masked ORB RGB-D VO, depth check, ATE/RPE evaluation
│   └── enhanced_vo.py          # Motion-prior seeded VO + dual reprojection purging
├── scripts/
│   ├── train_mask.py           # Train dynamic feature mask CNN (seed=42 default)
│   ├── run_vo.py               # Run standard or enhanced VO on TUM RGB-D sequences
│   ├── frontend_benchmark.py   # Compare front-end inliers, latency, & masking coverage
│   ├── simulate_rpi.py         # Single-thread SBC latency stage profiler
│   ├── tune_tracker.py         # Grid search over dual-gating and Lowe ratio thresholds
│   ├── draw_neural_architecture.py
│   └── generate_paper_plots.py
├── results/                    # Sample trajectory & frame statistics outputs
│   ├── fr1_room/
│   └── fr3_walking_rpy/
└── tests/
    └── test_smoke.py           # Offline smoke test on synthetic 640x480 TUM frames
```

---

## Installation

### Local Python Environment (Python 3.10+)

```bash
git clone https://github.com/FocusNet-SLAM/FocusNet-EdgeVO.git
cd FocusNet-EdgeVO
pip install -r requirements.txt
pip install -e .
```

### Docker

```bash
docker build -t focusnet-edgevo .
docker run --rm focusnet-edgevo
```

---

## Quick Start

### 1. Verify Installation (Offline Smoke Test)

```bash
python tests/test_smoke.py
```

### 2. Run Visual Odometry on a TUM RGB-D Sequence

Download sequences from the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (e.g., `rgbd_dataset_freiburg3_walking_rpy` or `rgbd_dataset_freiburg1_room`) and run:

```bash
python scripts/run_vo.py \
  --sequences /path/to/rgbd_dataset_freiburg3_walking_rpy \
  --mask-model weights/focusnet_main.pt \
  --mode enhanced \
  --out outputs/fr3_walking_rpy
```

The script exports `trajectory.tum`, `frame_stats.csv`, and `metrics.json` (ATE RMSE, RPE translation/rotation RMSE, per-frame latency).

### 3. Benchmark Front-End & Profile CPU Stage Latencies

```bash
python scripts/frontend_benchmark.py \
  --sequences /path/to/rgbd_dataset_freiburg3_walking_rpy \
  --weights weights/focusnet_main.pt \
  --out outputs/frontend_benchmark

python scripts/simulate_rpi.py \
  --sequence /path/to/rgbd_dataset_freiburg3_walking_rpy \
  --weights weights/focusnet_main.pt \
  --threads 1
```

### 4. Train the Dynamic Feature Mask CNN

```bash
python scripts/train_mask.py \
  --train-sequences /path/to/train_seq \
  --val-sequences /path/to/val_seq \
  --teacher yolo11n-seg.pt \
  --architecture v2 \
  --variant main \
  --seed 42 \
  --out outputs/mask_training
```

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@misc{madhusudan2026focusnet,
  author       = {Madhu Sudan, M. P. and Kulkarni, Sudarshan Patil and Aprameya, C. V.},
  title        = {FocusNet-EdgeVO: A Lightweight RGB-D Visual SLAM System with CNN-Based Dynamic Feature Masking for Resource-Constrained Environments},
  year         = {2026},
  howpublished = {\url{https://github.com/FocusNet-SLAM/FocusNet-EdgeVO}}
}
```
