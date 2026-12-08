#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from focusnet.mask import MaskPredictor
from focusnet.vo import depth_at, grid_select, intrinsics, read_associated_frames

ROOT = Path(__file__).resolve().parents[1]


def profile_stages(sequence_path: Path, mask_model_path: Path, num_threads: int = 1):
    torch.set_num_threads(num_threads)
    cv2.setNumThreads(num_threads)

    predictor = MaskPredictor(mask_model_path)
    total_params = sum(p.numel() for p in predictor.model.parameters())

    frames = read_associated_frames(sequence_path)[:60]
    fx, fy, cx, cy = intrinsics(sequence_path)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=15, scaleFactor=1.2, nlevels=8, scoreType=cv2.ORB_FAST_SCORE)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    mask_times, orb_times, match_times, depth_times, pnp_times = [], [], [], [], []

    prev_rgb = cv2.imread(str(frames[0][1]))
    prev_depth = cv2.imread(str(frames[0][2]), cv2.IMREAD_UNCHANGED)
    prev_prob = predictor(prev_rgb)
    prev_mask = (prev_prob < 0.5).astype(np.uint8) * 255
    prev_kp, prev_des = orb.detectAndCompute(prev_rgb, prev_mask)
    prev_kp, prev_des = grid_select(prev_kp or [], prev_des, prev_rgb.shape, 8, 10, 35)

    for _, rgb_p, d_p in frames[1:]:
        rgb = cv2.imread(str(rgb_p))
        depth = cv2.imread(str(d_p), cv2.IMREAD_UNCHANGED)

        t0 = time.perf_counter()
        prob = predictor(rgb)
        mask_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        static_mask = (prob < 0.5).astype(np.uint8) * 255
        curr_kp, curr_des = orb.detectAndCompute(rgb, static_mask)
        curr_kp, curr_des = grid_select(curr_kp or [], curr_des, rgb.shape, 8, 10, 35)
        orb_times.append((time.perf_counter() - t0) * 1000)

        if curr_des is None or prev_des is None:
            continue

        t0 = time.perf_counter()
        knn = matcher.knnMatch(prev_des, curr_des, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.65 * p[1].distance]
        match_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        pts_3d, pts_2d = [], []
        for m in good:
            u0, v0 = prev_kp[m.queryIdx].pt
            u1, v1 = curr_kp[m.trainIdx].pt
            d0 = depth_at(prev_depth, u0, v0)
            d1 = depth_at(depth, u1, v1)
            if d0 <= 0.1 or d1 <= 0.1:
                continue
            diff = abs(d0 - d1)
            if diff > 0.15 and (diff / max(d0, d1)) > 0.10:
                continue
            pts_3d.append([(u0 - cx) * d0 / fx, (v0 - cy) * d0 / fy, d0])
            pts_2d.append([u1, v1])
        depth_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        if len(pts_3d) >= 10:
            pts_3d_np = np.asarray(pts_3d, dtype=np.float32)
            pts_2d_np = np.asarray(pts_2d, dtype=np.float32)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts_3d_np, pts_2d_np, K, None,
                iterationsCount=200, reprojectionError=2.5, confidence=0.999, flags=cv2.SOLVEPNP_SQPNP
            )
            if ok and inliers is not None:
                inlier_idx = inliers.reshape(-1)
                proj, _ = cv2.projectPoints(pts_3d_np[inlier_idx], rvec, tvec, K, None)
                res = np.linalg.norm(proj.reshape(-1, 2) - pts_2d_np[inlier_idx], axis=1)
                inlier_idx = inlier_idx[res < 2.2]
                if len(inlier_idx) >= 12:
                    cv2.solvePnP(pts_3d_np[inlier_idx], pts_2d_np[inlier_idx], K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
        pnp_times.append((time.perf_counter() - t0) * 1000)

        prev_rgb, prev_depth, prev_kp, prev_des = rgb, depth, curr_kp, curr_des

    m_mask = float(np.mean(mask_times))
    m_orb = float(np.mean(orb_times))
    m_match = float(np.mean(match_times)) if match_times else 0.0
    m_depth = float(np.mean(depth_times)) if depth_times else 0.0
    m_pnp = float(np.mean(pnp_times)) if pnp_times else 0.0
    m_total = m_mask + m_orb + m_match + m_depth + m_pnp

    print(f"=== Single-Thread Constrained Latency (Threads={num_threads}) ===")
    print(f"Model parameters: {total_params:,}")
    print(f"Mask inference:   {m_mask:.2f} ms")
    print(f"ORB extraction:   {m_orb:.2f} ms")
    print(f"Matching:         {m_match:.2f} ms")
    print(f"Depth filtering:  {m_depth:.2f} ms")
    print(f"PnP + Dual Gate:  {m_pnp:.2f} ms")
    print(f"Total per-frame:  {m_total:.2f} ms ({1000.0 / max(m_total, 1e-6):.2f} FPS)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile stage-wise CPU latency on a TUM RGB-D sequence.")
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "focusnet_main.pt")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    profile_stages(args.sequence, args.weights, num_threads=args.threads)
