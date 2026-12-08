#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from focusnet.mask import MaskPredictor
from focusnet.vo import depth_at, evaluate, grid_select, intrinsics, read_associated_frames, se3_inverse

ROOT = Path(__file__).resolve().parents[1]


def run_tuned(seq_path: Path, mask_model_path: Path, purge_thresh: float = 2.2, ratio_thresh: float = 0.65, use_motion_prior: bool = True):
    frames = read_associated_frames(seq_path)
    fx, fy, cx, cy = intrinsics(seq_path)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    predictor = MaskPredictor(mask_model_path)
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=15, scaleFactor=1.2, nlevels=8, scoreType=cv2.ORB_FAST_SCORE)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    poses = [np.eye(4, dtype=np.float64)]
    timestamps = [frames[0][0]]

    prev_rgb = cv2.imread(str(frames[0][1]))
    prev_depth = cv2.imread(str(frames[0][2]), cv2.IMREAD_UNCHANGED)
    prev_prob = predictor(prev_rgb)
    prev_mask = (prev_prob < 0.5).astype(np.uint8) * 255
    prev_kp, prev_des = orb.detectAndCompute(prev_rgb, prev_mask)
    if len(prev_kp or []) < 200:
        prev_kp, prev_des = orb.detectAndCompute(prev_rgb, None)
    prev_kp, prev_des = grid_select(prev_kp or [], prev_des, prev_rgb.shape, 8, 10, 35)

    last_rel_T = np.eye(4, dtype=np.float64)
    purged_total = 0
    t0_all = time.perf_counter()

    for idx, (ts, rgb_p, d_p) in enumerate(frames[1:], start=1):
        rgb = cv2.imread(str(rgb_p))
        depth = cv2.imread(str(d_p), cv2.IMREAD_UNCHANGED)
        prob = predictor(rgb)

        static_mask = (prob < 0.5).astype(np.uint8) * 255
        curr_kp, curr_des = orb.detectAndCompute(rgb, static_mask)
        if len(curr_kp or []) < 200:
            curr_kp, curr_des = orb.detectAndCompute(rgb, None)
        curr_kp, curr_des = grid_select(curr_kp or [], curr_des, rgb.shape, 8, 10, 35)

        if curr_des is None or prev_des is None or len(curr_des) < 6 or len(prev_des) < 6:
            poses.append(poses[-1].copy())
            timestamps.append(ts)
            prev_rgb, prev_depth, prev_kp, prev_des = rgb, depth, curr_kp or [], curr_des
            continue

        knn = matcher.knnMatch(prev_des, curr_des, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio_thresh * p[1].distance]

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

        pose = poses[-1].copy()
        if len(pts_3d) >= 10:
            pts_3d_np = np.asarray(pts_3d, dtype=np.float32)
            pts_2d_np = np.asarray(pts_2d, dtype=np.float32)
            if use_motion_prior and idx > 1:
                init_rvec, _ = cv2.Rodrigues(last_rel_T[:3, :3])
                init_tvec = last_rel_T[:3, 3].copy()
                use_extrinsic = True
            else:
                init_rvec, init_tvec, use_extrinsic = None, None, False

            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts_3d_np, pts_2d_np, K, None,
                rvec=init_rvec, tvec=init_tvec, useExtrinsicGuess=use_extrinsic,
                iterationsCount=200, reprojectionError=2.5, confidence=0.999, flags=cv2.SOLVEPNP_SQPNP,
            )

            if ok and inliers is not None and len(inliers) >= 15:
                inlier_idx = inliers.reshape(-1)
                proj, _ = cv2.projectPoints(pts_3d_np[inlier_idx], rvec, tvec, K, None)
                res = np.linalg.norm(proj.reshape(-1, 2) - pts_2d_np[inlier_idx], axis=1)
                keep = res < purge_thresh
                purged_total += int((~keep).sum())
                inlier_idx = inlier_idx[keep]

                if len(inlier_idx) >= 12:
                    refined, rvec_ref, tvec_ref = cv2.solvePnP(
                        pts_3d_np[inlier_idx], pts_2d_np[inlier_idx], K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
                    )
                    R_step, _ = cv2.Rodrigues(rvec_ref if refined else rvec)
                    t_step = (tvec_ref if refined else tvec).reshape(3)
                    step_T = np.eye(4, dtype=np.float64)
                    step_T[:3, :3] = R_step
                    step_T[:3, 3] = t_step
                    pose = poses[-1] @ se3_inverse(step_T)
                    last_rel_T = step_T.copy()

        poses.append(pose)
        timestamps.append(ts)
        prev_rgb, prev_depth, prev_kp, prev_des = rgb, depth, curr_kp, curr_des

    eval_res = evaluate(timestamps, poses, seq_path / "groundtruth.txt")
    total_time = time.perf_counter() - t0_all
    print(f"Purge Thresh: {purge_thresh}, Ratio: {ratio_thresh}, Motion Prior: {use_motion_prior}")
    print(f"Total time: {total_time:.2f}s ({total_time / len(frames) * 1000:.1f} ms/frame)")
    print(f"Purged dynamic outliers: {purged_total}")
    print(f"ATE RMSE: {eval_res.get('ate_rmse_m')} m")
    print(f"RPE Trans: {eval_res.get('rpe_translation_rmse_m_per_step')} m/step")
    print(f"RPE Rot: {eval_res.get('rpe_rotation_rmse_deg_per_step')} deg/step")
    return eval_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grid-search tracker dual-gating and ratio thresholds.")
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "focusnet_main.pt")
    args = parser.parse_args()
    for pt in [2.2, 2.5]:
        for rt in [0.65, 0.68]:
            run_tuned(args.sequence, args.weights, purge_thresh=pt, ratio_thresh=rt, use_motion_prior=True)
