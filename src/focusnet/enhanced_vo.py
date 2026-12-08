from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .mask import MaskPredictor
from .vo import (
    INTRINSICS,
    depth_at,
    evaluate,
    grid_select,
    intrinsics,
    read_associated_frames,
    read_tum,
    rigid_alignment,
    se3_inverse,
    write_tum,
)


def run_focusnet_vo(
    sequence: Path,
    out_dir: Path,
    mask_model: str | Path,
    mask_threshold: float = 0.50,
    nfeatures: int = 2500,
    ratio: float = 0.65,
    depth_abs: float = 0.15,
    depth_rel: float = 0.10,
    purge_threshold_px: float = 2.2,
    pnp_error: float = 2.5,
    fast_threshold: int = 15,
    scale_factor: float = 1.2,
    nlevels: int = 8,
    pnp_iters: int = 200,
    min_inliers: int = 15,
    use_motion_prior: bool = True,
    grid_rows: int = 8,
    grid_cols: int = 10,
    max_per_cell: int = 35,
):
    """FocusNet: Dynamic-Aware RGB-D Visual Odometry with Dual Gating & Motion Prior."""
    frames = read_associated_frames(sequence)
    if len(frames) < 2:
        raise RuntimeError(f"Insufficient associated frames in {sequence}")

    fx, fy, cx, cy = intrinsics(sequence)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    predictor = MaskPredictor(mask_model) if mask_model else None
    orb = cv2.ORB_create(
        nfeatures=nfeatures,
        fastThreshold=fast_threshold,
        scaleFactor=scale_factor,
        nlevels=nlevels,
        scoreType=cv2.ORB_FAST_SCORE,
    )
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    poses = [np.eye(4, dtype=np.float64)]
    timestamps = [frames[0][0]]
    frame_rows = []

    # Frame 0 setup
    prev_rgb = cv2.imread(str(frames[0][1]), cv2.IMREAD_COLOR)
    prev_depth = cv2.imread(str(frames[0][2]), cv2.IMREAD_UNCHANGED)
    prev_prob = predictor(prev_rgb) if predictor else np.zeros(prev_rgb.shape[:2], dtype=np.float32)

    prev_mask = (prev_prob < mask_threshold).astype(np.uint8) * 255
    prev_kp, prev_des = orb.detectAndCompute(prev_rgb, prev_mask)
    if len(prev_kp or []) < 200:
        prev_kp, prev_des = orb.detectAndCompute(prev_rgb, None)
    prev_kp, prev_des = grid_select(prev_kp or [], prev_des, prev_rgb.shape, grid_rows, grid_cols, max_per_cell)

    last_rel_T = np.eye(4, dtype=np.float64)
    total_purged = 0
    total_raw_matches = 0
    total_depth_consistent = 0
    total_inliers = 0
    reprojection_errors = []
    skipped = 0

    t_start = time.perf_counter()

    for index, (timestamp, rgb_path, depth_path) in enumerate(frames[1:], start=1):
        t0 = time.perf_counter()
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

        # 1. Mask inference
        prob = predictor(rgb) if predictor else np.zeros(rgb.shape[:2], dtype=np.float32)

        # 2. Masked ORB extraction with spatial grid
        static_mask = (prob < mask_threshold).astype(np.uint8) * 255
        curr_kp, curr_des = orb.detectAndCompute(rgb, static_mask)
        if len(curr_kp or []) < 200:
            curr_kp, curr_des = orb.detectAndCompute(rgb, None)
        curr_kp, curr_des = grid_select(curr_kp or [], curr_des, rgb.shape, grid_rows, grid_cols, max_per_cell)

        if curr_des is None or prev_des is None or len(curr_des) < 6 or len(prev_des) < 6:
            skipped += 1
            poses.append(poses[-1].copy())
            timestamps.append(timestamp)
            prev_rgb, prev_depth, prev_kp, prev_des, prev_prob = rgb, depth, curr_kp or [], curr_des, prob
            continue

        # 3. Descriptor matching with ratio test
        knn = matcher.knnMatch(prev_des, curr_des, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        total_raw_matches += len(good)

        # 4. Depth consistency filtering
        pts_3d, pts_2d = [], []
        for m in good:
            u0, v0 = prev_kp[m.queryIdx].pt
            u1, v1 = curr_kp[m.trainIdx].pt
            d0 = depth_at(prev_depth, u0, v0)
            d1 = depth_at(depth, u1, v1)
            if d0 <= 0.1 or d1 <= 0.1:
                continue
            diff = abs(d0 - d1)
            if diff > depth_abs and (diff / max(d0, d1)) > depth_rel:
                continue
            pts_3d.append([(u0 - cx) * d0 / fx, (v0 - cy) * d0 / fy, d0])
            pts_2d.append([u1, v1])

        total_depth_consistent += len(pts_3d)
        pnp_inliers = 0
        frame_purged = 0
        mean_reproj = 0.0
        pose = poses[-1].copy()

        # 5. Motion estimation with Kinematic Motion Prior & Dual Gating
        if len(pts_3d) >= 10:
            pts_3d_np = np.asarray(pts_3d, dtype=np.float32)
            pts_2d_np = np.asarray(pts_2d, dtype=np.float32)

            # Motion prior extrinsic seed
            if use_motion_prior and index > 1:
                init_rvec, _ = cv2.Rodrigues(last_rel_T[:3, :3])
                init_tvec = last_rel_T[:3, 3].copy()
                use_extrinsic = True
            else:
                init_rvec, init_tvec = None, None
                use_extrinsic = False

            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts_3d_np,
                pts_2d_np,
                K,
                None,
                rvec=init_rvec,
                tvec=init_tvec,
                useExtrinsicGuess=use_extrinsic,
                iterationsCount=pnp_iters,
                reprojectionError=pnp_error,
                confidence=0.999,
                flags=cv2.SOLVEPNP_SQPNP,
            )

            if ok and inliers is not None and len(inliers) >= min_inliers:
                inlier_idx = inliers.reshape(-1)

                # Semantic-Geometric Dual Gating: Dynamic Purge
                proj, _ = cv2.projectPoints(pts_3d_np[inlier_idx], rvec, tvec, K, None)
                res = np.linalg.norm(proj.reshape(-1, 2) - pts_2d_np[inlier_idx], axis=1)
                keep = res < purge_threshold_px
                frame_purged = int((~keep).sum())
                total_purged += frame_purged
                inlier_idx = inlier_idx[keep]

                if len(inlier_idx) >= 12:
                    refined, rvec_ref, tvec_ref = cv2.solvePnP(
                        pts_3d_np[inlier_idx],
                        pts_2d_np[inlier_idx],
                        K,
                        None,
                        rvec,
                        tvec,
                        True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    R_step, _ = cv2.Rodrigues(rvec_ref if refined else rvec)
                    t_step = (tvec_ref if refined else tvec).reshape(3)

                    proj_ref, _ = cv2.projectPoints(pts_3d_np[inlier_idx], rvec_ref, tvec_ref, K, None)
                    mean_reproj = float(np.sqrt(np.mean(np.sum((proj_ref.reshape(-1, 2) - pts_2d_np[inlier_idx]) ** 2, axis=1))))
                    reprojection_errors.append(mean_reproj)

                    step_T = np.eye(4, dtype=np.float64)
                    step_T[:3, :3] = R_step
                    step_T[:3, 3] = t_step
                    pose = poses[-1] @ se3_inverse(step_T)
                    last_rel_T = step_T.copy()
                    pnp_inliers = len(inlier_idx)
                    total_inliers += pnp_inliers
                else:
                    skipped += 1
            else:
                skipped += 1
        else:
            skipped += 1

        poses.append(pose)
        timestamps.append(timestamp)

        row = {
            "frame": index,
            "timestamp": timestamp,
            "raw_matches": len(good),
            "depth_consistent": len(pts_3d),
            "pnp_inliers": pnp_inliers,
            "purged": frame_purged,
            "reproj_rmse_px": mean_reproj,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "skipped": int(pnp_inliers < min_inliers),
        }
        frame_rows.append(row)
        prev_rgb, prev_depth, prev_kp, prev_des, prev_prob = rgb, depth, curr_kp, curr_des, prob

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tum(out_dir / "trajectory.tum", timestamps, poses)
    with (out_dir / "frame_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)

    eval_results = evaluate(timestamps, poses, sequence / "groundtruth.txt")

    summary = {
        "sequence": sequence.name,
        "frames": len(frames),
        "elapsed_s": time.perf_counter() - t_start,
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in frame_rows])),
        "p95_latency_ms": float(np.percentile([r["latency_ms"] for r in frame_rows], 95)),
        "skipped_frames": skipped,
        "raw_matches": total_raw_matches,
        "depth_consistent_matches": total_depth_consistent,
        "total_pnp_inliers": total_inliers,
        "pnp_inlier_ratio": float(total_inliers / max(1, total_depth_consistent)),
        "mean_reprojection_rmse_px": float(np.mean(reprojection_errors)) if reprojection_errors else float("nan"),
        "total_purged_dynamic_outliers": total_purged,
        "trajectory_evaluation": eval_results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary
