from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .mask import MaskPredictor


INTRINSICS = {
    "freiburg1": (517.3, 516.5, 318.6, 255.3),
    "freiburg2": (525.0, 525.0, 319.5, 239.5),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}


def read_associated_frames(sequence: Path, tolerance=0.02):
    def read_list(path):
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) >= 2:
                    rows.append((float(fields[0]), sequence / fields[1]))
        return rows

    rgb = read_list(sequence / "rgb.txt")
    depth = read_list(sequence / "depth.txt")
    result = []
    j = 0
    for ts, rgb_path in rgb:
        while j + 1 < len(depth) and abs(depth[j + 1][0] - ts) <= abs(depth[j][0] - ts):
            j += 1
        if depth and abs(depth[j][0] - ts) <= tolerance:
            result.append((ts, rgb_path, depth[j][1]))
    return result


def read_tum(path: Path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = line.split()
            if len(values) >= 8:
                ts, tx, ty, tz, qx, qy, qz, qw = map(float, values[:8])
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                pose[:3, 3] = [tx, ty, tz]
                rows.append((ts, pose))
    rows.sort(key=lambda item: item[0])
    return rows


def intrinsics(sequence: Path):
    for key, values in INTRINSICS.items():
        if key in str(sequence):
            return values
    return INTRINSICS["freiburg2"]


def depth_at(depth, u, v, scale=5000.0, radius=2):
    h, w = depth.shape[:2]
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        return 0.0
    patch = depth[max(0, v-radius):min(h, v+radius+1), max(0, u-radius):min(w, u+radius+1)]
    values = patch[patch > 0]
    return float(np.median(values)) / scale if values.size else 0.0


def se3_inverse(T):
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = T[:3, :3].T
    result[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return result


def estimate_3d3d_ransac(source, target, threshold=0.05, iterations=200, seed=7):
    """Estimate source-to-target SE(3) from RGB-D 3D-3D correspondences."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if len(source) < 3:
        return False, np.eye(4), np.zeros((0,), dtype=bool)
    rng = np.random.default_rng(seed)
    best = np.zeros((len(source),), dtype=bool)
    best_transform = np.eye(4)
    for _ in range(iterations):
        sample = rng.choice(len(source), size=3, replace=False)
        if np.linalg.matrix_rank(source[sample] - source[sample].mean(axis=0)) < 2:
            continue
        transform = rigid_transform(source[sample], target[sample])
        predicted = (transform[:3, :3] @ source.T).T + transform[:3, 3]
        inliers = np.linalg.norm(predicted - target, axis=1) <= threshold
        if int(inliers.sum()) > int(best.sum()):
            best = inliers
            best_transform = transform
    if int(best.sum()) < 3:
        return False, best_transform, best
    return True, rigid_transform(source[best], target[best]), best


def rigid_transform(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (target - target_mean).T @ (source - source_mean)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    transform = np.eye(4)
    transform[:3, :3] = u @ correction @ vt
    transform[:3, 3] = target_mean - transform[:3, :3] @ source_mean
    return transform


def grid_select(keypoints, descriptors, image_shape, rows=8, cols=10, max_per_cell=40):
    """Keep strong, spatially distributed ORB features."""
    if descriptors is None or not keypoints:
        return keypoints or [], descriptors
    height, width = image_shape[:2]
    buckets = {}
    for index, keypoint in enumerate(keypoints):
        x, y = keypoint.pt
        col = min(cols - 1, max(0, int(x / max(1, width) * cols)))
        row = min(rows - 1, max(0, int(y / max(1, height) * rows)))
        buckets.setdefault((row, col), []).append(index)
    selected = []
    for indices in buckets.values():
        indices.sort(key=lambda index: keypoints[index].response, reverse=True)
        selected.extend(indices[:max_per_cell])
    selected.sort()
    return [keypoints[index] for index in selected], descriptors[selected]


def nearest_pose(ts, gt, tolerance=0.02):
    if not gt:
        return None
    index = min(range(len(gt)), key=lambda i: abs(gt[i][0] - ts))
    return gt[index][1] if abs(gt[index][0] - ts) <= tolerance else None


def rigid_alignment(source, target):
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    covariance = (target - target_mean).T @ (source - source_mean)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_mean - rotation @ source_mean
    return transform


def evaluate(timestamps, poses, gt_path: Path | None):
    if gt_path is None or not gt_path.exists():
        return {"available": False, "reason": "groundtruth.txt not found"}
    gt = read_tum(gt_path)
    pairs = [(i, nearest_pose(ts, gt)) for i, ts in enumerate(timestamps)]
    pairs = [(i, pose) for i, pose in pairs if pose is not None]
    if len(pairs) < 2:
        return {"available": False, "reason": "fewer than two timestamp matches"}
    indices = [item[0] for item in pairs]
    gt_poses = [item[1] for item in pairs]
    estimated = [poses[i] for i in indices]
    alignment = rigid_alignment(
        np.asarray([pose[:3, 3] for pose in estimated]),
        np.asarray([pose[:3, 3] for pose in gt_poses]),
    )
    aligned = [alignment @ pose for pose in estimated]
    ate = np.asarray([np.linalg.norm(a[:3, 3] - g[:3, 3]) for a, g in zip(aligned, gt_poses)])
    rpe_t, rpe_r = [], []
    for i in range(len(aligned) - 1):
        estimated_delta = se3_inverse(aligned[i]) @ aligned[i + 1]
        gt_delta = se3_inverse(gt_poses[i]) @ gt_poses[i + 1]
        error = se3_inverse(gt_delta) @ estimated_delta
        rpe_t.append(np.linalg.norm(error[:3, 3]))
        angle = np.clip((np.trace(error[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rpe_r.append(np.degrees(np.arccos(angle)))
    return {
        "available": True,
        "matched_poses": len(pairs),
        "coverage": len(pairs) / len(poses),
        "ate_rmse_m": float(np.sqrt(np.mean(ate ** 2))),
        "ate_mean_m": float(np.mean(ate)),
        "ate_median_m": float(np.median(ate)),
        "ate_max_m": float(np.max(ate)),
        "rpe_translation_rmse_m_per_step": float(np.sqrt(np.mean(np.asarray(rpe_t) ** 2))),
        "rpe_rotation_rmse_deg_per_step": float(np.sqrt(np.mean(np.asarray(rpe_r) ** 2))),
        "rpe_samples": len(rpe_t),
    }


def write_tum(path: Path, timestamps, poses):
    with path.open("w", encoding="utf-8") as handle:
        for timestamp, pose in zip(timestamps, poses):
            qx, qy, qz, qw = Rotation.from_matrix(pose[:3, :3]).as_quat()
            xyz = pose[:3, 3]
            handle.write(f"{timestamp:.9f} {xyz[0]:.9f} {xyz[1]:.9f} {xyz[2]:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")


def run_sequence(sequence: Path, out_dir: Path, mask_model: str | None = None,
                 mask_threshold=0.5, nfeatures=2500, ratio=0.72,
                 depth_abs=0.15, depth_rel=0.10, pnp_error=3.0,
                 fast_threshold=15, scale_factor=1.2, nlevels=8,
                 edge_threshold=31, pnp_iters=200, min_inliers=15,
                 strategy="binary", confidence_threshold=0.25,
                 max_matches=1200, min_features=200, temporal_alpha=0.70,
                 solver="pnp", rigid_threshold=0.05, grid_rows=8,
                 grid_cols=10, max_per_cell=40, refine_pnp=True):
    frames = read_associated_frames(sequence)
    if len(frames) < 2:
        raise RuntimeError(f"Insufficient associated RGB-D frames in {sequence}")
    fx, fy, cx, cy = intrinsics(sequence)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    predictor = MaskPredictor(mask_model) if mask_model else None
    orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=fast_threshold,
                         scaleFactor=scale_factor, nlevels=nlevels,
                         edgeThreshold=edge_threshold, scoreType=cv2.ORB_FAST_SCORE)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    poses = [np.eye(4, dtype=np.float64)]
    timestamps = [frames[0][0]]
    frame_rows = []
    previous_rgb = cv2.imread(str(frames[0][1]), cv2.IMREAD_COLOR)
    previous_depth = cv2.imread(str(frames[0][2]), cv2.IMREAD_UNCHANGED)
    previous_prob = predictor(previous_rgb) if predictor else np.zeros(previous_rgb.shape[:2], dtype=np.float32)
    previous_mask = (previous_prob < mask_threshold).astype(np.uint8) * 255
    previous_kp, previous_des = orb.detectAndCompute(previous_rgb, previous_mask)
    if predictor and len(previous_kp or []) < min_features:
        previous_kp, previous_des = orb.detectAndCompute(previous_rgb, None)
    previous_kp, previous_des = grid_select(previous_kp or [], previous_des, previous_rgb.shape, grid_rows, grid_cols, max_per_cell)
    previous_kp = previous_kp or []
    skipped = 0
    mask_fallbacks = 0
    confidence_rejected = 0
    total_raw_matches = total_depth_valid = total_depth_consistent = total_pnp_inliers = 0
    start_all = time.perf_counter()

    for index, (timestamp, rgb_path, depth_path) in enumerate(frames[1:], start=1):
        tic = time.perf_counter()
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        probability = predictor(rgb) if predictor else np.zeros(rgb.shape[:2], dtype=np.float32)
        effective_probability = probability
        if strategy == "temporal" and predictor:
            effective_probability = temporal_alpha * previous_prob + (1.0 - temporal_alpha) * probability
        static_mask = (effective_probability < mask_threshold).astype(np.uint8) * 255
        current_kp, current_des = orb.detectAndCompute(rgb, static_mask)
        used_fallback = 0
        if predictor and len(current_kp or []) < min_features:
            current_kp, current_des = orb.detectAndCompute(rgb, None)
            used_fallback = 1
            mask_fallbacks += 1
        current_kp, current_des = grid_select(current_kp or [], current_des, rgb.shape, grid_rows, grid_cols, max_per_cell)
        if current_des is None or previous_des is None or len(current_des) < 2 or len(previous_des) < 2:
            skipped += 1
            poses.append(poses[-1].copy())
            frame_rows.append({"frame": index, "timestamp": timestamp, "raw_matches": 0, "depth_valid": 0, "depth_consistent": 0, "pnp_inliers": 0, "skipped": 1, "mask_fraction": float(np.mean(probability >= mask_threshold)), "mask_fallback": 0, "latency_ms": (time.perf_counter() - tic) * 1000})
            previous_rgb, previous_depth, previous_kp, previous_des, previous_prob = rgb, depth, current_kp or [], current_des, effective_probability
            continue
        knn = matcher.knnMatch(previous_des, current_des, k=2)
        good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
        total_raw_matches += len(good)
        if strategy in {"confidence", "temporal"} and predictor:
            scored = []
            for match in good:
                old_u, old_v = previous_kp[match.queryIdx].pt
                new_u, new_v = current_kp[match.trainIdx].pt
                old_vp = previous_prob[int(np.clip(round(old_v), 0, previous_prob.shape[0]-1)), int(np.clip(round(old_u), 0, previous_prob.shape[1]-1))]
                new_vp = effective_probability[int(np.clip(round(new_v), 0, effective_probability.shape[0]-1)), int(np.clip(round(new_u), 0, effective_probability.shape[1]-1))]
                score = 1.0 - max(float(old_vp), float(new_vp))
                if score >= confidence_threshold:
                    scored.append((score, match))
                else:
                    confidence_rejected += 1
            scored.sort(key=lambda item: item[0], reverse=True)
            good = [match for _, match in scored[:max_matches]]
        points_3d, points_3d_current, points_2d, correspondence_scores = [], [], [], []
        valid_depth = consistent_depth = 0
        for match in good:
            old_pt = previous_kp[match.queryIdx].pt
            new_pt = current_kp[match.trainIdx].pt
            old_depth = depth_at(previous_depth, *old_pt)
            new_depth = depth_at(depth, *new_pt)
            if old_depth <= 0 or new_depth <= 0:
                continue
            valid_depth += 1
            difference = abs(old_depth - new_depth)
            relative = difference / max(old_depth, new_depth)
            if difference > depth_abs and relative > depth_rel:
                continue
            consistent_depth += 1
            u, v = old_pt
            points_3d.append([(u - cx) * old_depth / fx, (v - cy) * old_depth / fy, old_depth])
            nu, nv = new_pt
            points_3d_current.append([(nu - cx) * new_depth / fx, (nv - cy) * new_depth / fy, new_depth])
            points_2d.append(new_pt)
            if strategy in {"confidence", "temporal"} and predictor:
                old_vp = previous_prob[int(np.clip(round(v), 0, previous_prob.shape[0]-1)), int(np.clip(round(u), 0, previous_prob.shape[1]-1))]
                nu, nv = new_pt
                new_vp = effective_probability[int(np.clip(round(nv), 0, effective_probability.shape[0]-1)), int(np.clip(round(nu), 0, effective_probability.shape[1]-1))]
                correspondence_scores.append(1.0 - max(float(old_vp), float(new_vp)))
            else:
                correspondence_scores.append(1.0)
        total_depth_valid += valid_depth
        total_depth_consistent += consistent_depth
        pnp_inliers = 0
        pose = poses[-1].copy()
        if len(points_3d) >= 6:
            if strategy in {"confidence", "temporal"} and len(points_3d) > max_matches:
                order = np.argsort(np.asarray(correspondence_scores))[::-1][:max_matches]
                points_3d = [points_3d[i] for i in order]
                points_2d = [points_2d[i] for i in order]
            if solver == "3d3d":
                ok, transform, inlier_mask = estimate_3d3d_ransac(
                    points_3d, points_3d_current, threshold=rigid_threshold,
                    iterations=pnp_iters, seed=7 + index,
                )
                pnp_inliers = int(inlier_mask.sum())
            else:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    np.asarray(points_3d, dtype=np.float32), np.asarray(points_2d, dtype=np.float32),
                    K, None, iterationsCount=pnp_iters, reprojectionError=pnp_error,
                    confidence=0.999, flags=cv2.SOLVEPNP_SQPNP,
                )
                pnp_inliers = int(len(inliers)) if inliers is not None else 0
                transform = np.eye(4, dtype=np.float64)
                if ok:
                    transform[:3, :3], _ = cv2.Rodrigues(rvec)
                    transform[:3, 3] = tvec.reshape(3)
                if ok and refine_pnp and inliers is not None and len(inliers) >= min_inliers:
                    inlier_indices = inliers.reshape(-1)
                    refined, refined_rvec, refined_tvec = cv2.solvePnP(
                        np.asarray(points_3d, dtype=np.float32)[inlier_indices],
                        np.asarray(points_2d, dtype=np.float32)[inlier_indices],
                        K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if refined:
                        transform[:3, :3], _ = cv2.Rodrigues(refined_rvec)
                        transform[:3, 3] = refined_tvec.reshape(3)
            total_pnp_inliers += pnp_inliers
            if ok and pnp_inliers >= min_inliers:
                pose = poses[-1] @ se3_inverse(transform)
            else:
                skipped += 1
        else:
            skipped += 1
        poses.append(pose)
        timestamps.append(timestamp)
        row = {"frame": index, "timestamp": timestamp, "raw_matches": len(good), "depth_valid": valid_depth, "depth_consistent": consistent_depth, "pnp_inliers": pnp_inliers, "skipped": int(pnp_inliers < min_inliers), "mask_fraction": float(np.mean(effective_probability >= mask_threshold)), "mask_fallback": used_fallback, "latency_ms": (time.perf_counter() - tic) * 1000}
        frame_rows.append(row)
        previous_rgb, previous_depth, previous_kp, previous_des, previous_prob = rgb, depth, current_kp or [], current_des, effective_probability

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tum(out_dir / "trajectory.tum", timestamps, poses)
    with (out_dir / "frame_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader(); writer.writerows(frame_rows)
    metrics = {
        "sequence": sequence.name,
        "frames": len(frames),
        "elapsed_s": time.perf_counter() - start_all,
        "mean_latency_ms": float(np.mean([row["latency_ms"] for row in frame_rows])),
        "p95_latency_ms": float(np.percentile([row["latency_ms"] for row in frame_rows], 95)),
        "skipped_frames": skipped,
        "raw_matches": total_raw_matches,
        "depth_valid_matches": total_depth_valid,
        "depth_consistent_matches": total_depth_consistent,
        "depth_consistency_ratio": total_depth_consistent / max(1, total_depth_valid),
        "mean_pnp_inliers": total_pnp_inliers / max(1, len(frame_rows)),
        "mask_model": str(mask_model) if mask_model else None,
        "mask_strategy": strategy,
        "mask_fallbacks": mask_fallbacks,
        "confidence_rejected_matches": confidence_rejected,
        "mask_threshold": mask_threshold,
        "orb": {"nfeatures": nfeatures, "fast_threshold": fast_threshold,
                "scale_factor": scale_factor, "nlevels": nlevels,
                "edge_threshold": edge_threshold, "ratio": ratio},
        "pnp": {"reprojection_error_px": pnp_error, "iterations": pnp_iters,
                "min_inliers": min_inliers, "solver": solver,
                "rigid_threshold_m": rigid_threshold, "refine": refine_pnp},
        "grid": {"rows": grid_rows, "cols": grid_cols, "max_per_cell": max_per_cell},
        "depth_abs_threshold_m": depth_abs,
        "depth_relative_threshold": depth_rel,
        "trajectory_evaluation": evaluate(timestamps, poses, sequence / "groundtruth.txt"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
