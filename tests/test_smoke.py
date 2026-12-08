"""Offline smoke test verifying FocusNet models, checkpoint loading, and RGB-D VO execution."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from focusnet import DynamicMaskNet, FocusNetV2, MaskPredictor, run_focusnet_vo, run_sequence

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_tum_sequence(seq_dir: Path, num_frames: int = 4) -> None:
    rgb_dir = seq_dir / "rgb"
    depth_dir = seq_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    base_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(250):
        x, y = int(rng.integers(40, 600)), int(rng.integers(40, 440))
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        cv2.circle(base_rgb, (x, y), int(rng.integers(4, 12)), color, -1)

    base_depth = np.full((480, 640), 10000, dtype=np.uint16)  # 2.0 m at TUM scale 5000

    rgb_lines = ["# timestamp filename"]
    depth_lines = ["# timestamp filename"]
    gt_lines = ["# timestamp tx ty tz qx qy qz qw"]

    for i in range(num_frames):
        ts = 1000.0 + i * 0.033
        M = np.float32([[1, 0, i * 2.0], [0, 1, 0]])
        frame_rgb = cv2.warpAffine(base_rgb, M, (640, 480))
        rgb_name = f"{ts:.6f}.png"
        depth_name = f"{ts:.6f}.png"
        cv2.imwrite(str(rgb_dir / rgb_name), frame_rgb)
        cv2.imwrite(str(depth_dir / depth_name), base_depth)
        rgb_lines.append(f"{ts:.6f} rgb/{rgb_name}")
        depth_lines.append(f"{ts:.6f} depth/{depth_name}")
        gt_lines.append(f"{ts:.6f} {i * 0.01:.6f} 0.0 0.0 0.0 0.0 0.0 1.0")

    (seq_dir / "rgb.txt").write_text("\n".join(rgb_lines) + "\n", encoding="utf-8")
    (seq_dir / "depth.txt").write_text("\n".join(depth_lines) + "\n", encoding="utf-8")
    (seq_dir / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")


def main() -> None:
    v2 = FocusNetV2()
    v2_params = sum(p.numel() for p in v2.parameters())
    assert v2_params == 41779, f"Expected 41,779 FocusNetV2 params, got {v2_params}"

    main_tiny = DynamicMaskNet("main")
    light_tiny = DynamicMaskNet("light")
    assert sum(p.numel() for p in light_tiny.parameters()) < sum(p.numel() for p in main_tiny.parameters())

    ckpt = ROOT / "weights" / "focusnet_main.pt"
    predictor = MaskPredictor(ckpt)
    prob = predictor(np.zeros((480, 640, 3), dtype=np.uint8))
    assert prob.shape == (480, 640) and prob.dtype == np.float32

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        seq_dir = tmp_path / "rgbd_dataset_freiburg1_synthetic"
        _make_synthetic_tum_sequence(seq_dir, num_frames=4)

        res_std = run_sequence(seq_dir, tmp_path / "out_std", mask_model=str(ckpt))
        assert res_std["frames"] == 4
        assert (tmp_path / "out_std" / "trajectory.tum").exists()

        res_enh = run_focusnet_vo(seq_dir, tmp_path / "out_enh", mask_model=str(ckpt))
        assert res_enh["frames"] == 4
        assert (tmp_path / "out_enh" / "trajectory.tum").exists()

    print(
        f"SMOKE TEST PASSED: FocusNetV2={v2_params} params, "
        f"standard_VO_frames={res_std['frames']}, enhanced_VO_frames={res_enh['frames']}"
    )


if __name__ == "__main__":
    main()
