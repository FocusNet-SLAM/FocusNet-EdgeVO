#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from focusnet.mask import MaskPredictor
from focusnet.vo import depth_at, intrinsics, read_associated_frames


ROOT = Path(__file__).resolve().parents[1]


def spatial_coverage(keypoints, shape, rows=8, cols=10):
    cells = set()
    height, width = shape[:2]
    for keypoint in keypoints or []:
        x, y = keypoint.pt
        cells.add((min(rows - 1, int(y / height * rows)), min(cols - 1, int(x / width * cols))))
    return len(cells) / float(rows * cols)


def teacher_mask_for(rgb_path: Path, sequence_name: str, teacher_root: Path | None):
    if teacher_root is None:
        return None
    path = teacher_root / sequence_name / f"{rgb_path.stem}.png"
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None


def pair_metrics(rgb0, depth0, rgb1, depth1, predictor, variant, orb, matcher, K, config):
    mask_ms = 0.0
    if predictor is not None:
        tic = time.perf_counter()
        p0 = predictor(rgb0)
        p1 = predictor(rgb1)
        mask_ms = (time.perf_counter() - tic) * 1000.0 / 2.0
        mask0 = (p0 < config["mask_threshold"]).astype(np.uint8) * 255
        mask1 = (p1 < config["mask_threshold"]).astype(np.uint8) * 255
    else:
        p0 = p1 = np.zeros(rgb0.shape[:2], dtype=np.float32)
        mask0 = mask1 = None

    tic = time.perf_counter()
    kp0, des0 = orb.detectAndCompute(cv2.cvtColor(rgb0, cv2.COLOR_BGR2GRAY), mask0)
    kp1, des1 = orb.detectAndCompute(cv2.cvtColor(rgb1, cv2.COLOR_BGR2GRAY), mask1)
    orb_ms = (time.perf_counter() - tic) * 1000.0 / 2.0
    kp0, kp1 = kp0 or [], kp1 or []
    raw = []
    tic = time.perf_counter()
    if des0 is not None and des1 is not None and len(des0) >= 2 and len(des1) >= 2:
        pairs = matcher.knnMatch(des0, des1, k=2)
        raw = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < config["ratio"] * pair[1].distance]
    match_ms = (time.perf_counter() - tic) * 1000.0
    tic = time.perf_counter()
    valid_depth = consistent = 0
    points3d, points2d = [], []
    for match in raw:
        old_u, old_v = kp0[match.queryIdx].pt
        new_u, new_v = kp1[match.trainIdx].pt
        old_d = depth_at(depth0, old_u, old_v)
        new_d = depth_at(depth1, new_u, new_v)
        if old_d <= 0 or new_d <= 0:
            continue
        valid_depth += 1
        difference = abs(old_d - new_d)
        relative = difference / max(old_d, new_d)
        if difference > config["depth_abs"] and relative > config["depth_rel"]:
            continue
        consistent += 1
        points3d.append([(old_u - K[0, 2]) * old_d / K[0, 0], (old_v - K[1, 2]) * old_d / K[1, 1], old_d])
        points2d.append([new_u, new_v])
    depth_ms = (time.perf_counter() - tic) * 1000.0
    tic = time.perf_counter()
    inliers = 0
    reprojection = float("nan")
    if len(points3d) >= 6:
        ok, rvec, tvec, indices = cv2.solvePnPRansac(
            np.asarray(points3d, np.float32),
            np.asarray(points2d, np.float32),
            K,
            None,
            iterationsCount=config["pnp_iters"],
            reprojectionError=config["pnp_error"],
            confidence=0.999,
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if ok and indices is not None:
            indices = indices.reshape(-1)
            inliers = len(indices)
            projected, _ = cv2.projectPoints(np.asarray(points3d, np.float32)[indices], rvec, tvec, K, None)
            residual = projected.reshape(-1, 2) - np.asarray(points2d, np.float32)[indices]
            reprojection = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    pnp_ms = (time.perf_counter() - tic) * 1000.0
    teacher = teacher_mask_for(config["rgb0_path"], config["sequence"], config.get("teacher_root"))
    teacher_dynamic = float("nan")
    if teacher is not None and kp0:
        dynamic = [
            teacher[min(teacher.shape[0] - 1, max(0, int(round(kp.pt[1])))), min(teacher.shape[1] - 1, max(0, int(round(kp.pt[0]))))] > 127
            for kp in kp0
        ]
        teacher_dynamic = float(np.mean(dynamic))
    return {
        "variant": variant,
        "keypoints_prev": len(kp0),
        "keypoints_curr": len(kp1),
        "raw_matches": len(raw),
        "valid_depth_matches": valid_depth,
        "depth_consistent_matches": consistent,
        "depth_consistency_ratio": consistent / max(1, valid_depth),
        "pnp_inliers": inliers,
        "pnp_inlier_ratio": inliers / max(1, consistent),
        "reprojection_rmse_px": reprojection,
        "teacher_reference_dynamic_keypoint_fraction": teacher_dynamic,
        "mask_area_fraction": float(np.mean(p0 >= config["mask_threshold"])) if predictor else 0.0,
        "spatial_coverage": spatial_coverage(kp0, rgb0.shape),
        "mask_ms": mask_ms,
        "orb_ms": orb_ms,
        "match_ms": match_ms,
        "depth_ms": depth_ms,
        "pnp_ms": pnp_ms,
        "total_ms": mask_ms + orb_ms + match_ms + depth_ms + pnp_ms,
    }


def run(sequence: Path, out: Path, weights: Path, stride: int = 10, teacher_root: Path | None = None):
    frames = read_associated_frames(sequence)
    fx, fy, cx, cy = intrinsics(sequence)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=15, scoreType=cv2.ORB_FAST_SCORE)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    predictor = MaskPredictor(weights)
    base = {
        "mask_threshold": 0.5,
        "ratio": 0.65,
        "depth_abs": 0.15,
        "depth_rel": 0.10,
        "pnp_iters": 200,
        "pnp_error": 2.0,
        "sequence": sequence.name,
        "teacher_root": teacher_root,
    }
    records = []
    for index in range(0, len(frames) - stride, stride):
        ts0, rgb0_path, depth0_path = frames[index]
        ts1, rgb1_path, depth1_path = frames[index + stride]
        rgb0 = cv2.imread(str(rgb0_path))
        rgb1 = cv2.imread(str(rgb1_path))
        depth0 = cv2.imread(str(depth0_path), cv2.IMREAD_UNCHANGED)
        depth1 = cv2.imread(str(depth1_path), cv2.IMREAD_UNCHANGED)
        if rgb0 is None or rgb1 is None or depth0 is None or depth1 is None:
            continue
        for variant, model in (("no_mask", None), ("FocusNet", predictor)):
            cfg = dict(base, rgb0_path=rgb0_path)
            row = pair_metrics(rgb0, depth0, rgb1, depth1, model, variant, orb, matcher, K, cfg)
            row.update({"sequence": sequence.name, "frame0": index, "frame1": index + stride, "timestamp0": ts0, "timestamp1": ts1})
            records.append(row)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "front_end_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summaries = {}
    for variant in ("no_mask", "FocusNet"):
        subset = [row for row in records if row["variant"] == variant]
        summaries[variant] = {
            key: float(np.nanmean([row[key] for row in subset]))
            for key in (
                "keypoints_prev",
                "keypoints_curr",
                "raw_matches",
                "valid_depth_matches",
                "depth_consistent_matches",
                "depth_consistency_ratio",
                "pnp_inliers",
                "pnp_inlier_ratio",
                "reprojection_rmse_px",
                "teacher_reference_dynamic_keypoint_fraction",
                "mask_area_fraction",
                "spatial_coverage",
                "mask_ms",
                "orb_ms",
                "match_ms",
                "depth_ms",
                "pnp_ms",
                "total_ms",
            )
        }
        summaries[variant]["pairs"] = len(subset)
    (out / "front_end_summary.json").write_text(json.dumps({"sequence": sequence.name, "stride": stride, "summaries": summaries}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark FocusNet front-end stages vs unmasked baseline.")
    parser.add_argument("--sequences", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "focusnet_main.pt")
    parser.add_argument("--teacher-root", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    for sequence in args.sequences:
        run(sequence, args.out / sequence.name, args.weights, args.stride, args.teacher_root)
