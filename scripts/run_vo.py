#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from focusnet.enhanced_vo import run_focusnet_vo
from focusnet.vo import run_sequence


def main():
    parser = argparse.ArgumentParser(description="Run FocusNet / FocusNetLight RGB-D visual odometry on TUM RGB-D sequences.")
    parser.add_argument("--sequences", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mask-model", type=Path, default=None, help="Path to trained .pt dynamic mask checkpoint")
    parser.add_argument("--mode", choices=("standard", "enhanced"), default="standard")
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--nfeatures", type=int, default=2500)
    parser.add_argument("--ratio", type=float, default=0.72)
    parser.add_argument("--depth-abs", type=float, default=0.15)
    parser.add_argument("--depth-rel", type=float, default=0.10)
    parser.add_argument("--pnp-error", type=float, default=3.0)
    parser.add_argument("--fast-threshold", type=int, default=15)
    parser.add_argument("--scale-factor", type=float, default=1.2)
    parser.add_argument("--nlevels", type=int, default=8)
    parser.add_argument("--edge-threshold", type=int, default=31)
    parser.add_argument("--pnp-iters", type=int, default=200)
    parser.add_argument("--min-inliers", type=int, default=15)
    parser.add_argument("--strategy", choices=("binary", "confidence", "temporal"), default="binary")
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--max-matches", type=int, default=1200)
    parser.add_argument("--min-features", type=int, default=200)
    parser.add_argument("--temporal-alpha", type=float, default=0.70)
    parser.add_argument("--solver", choices=("pnp", "3d3d"), default="pnp")
    parser.add_argument("--rigid-threshold", type=float, default=0.05)
    parser.add_argument("--grid-rows", type=int, default=8)
    parser.add_argument("--grid-cols", type=int, default=10)
    parser.add_argument("--max-per-cell", type=int, default=40)
    parser.add_argument("--no-pnp-refine", action="store_true")
    args = parser.parse_args()

    results = []
    for sequence in args.sequences:
        if args.mode == "enhanced":
            result = run_focusnet_vo(
                sequence,
                args.out / sequence.name,
                str(args.mask_model) if args.mask_model else None,
                mask_threshold=args.mask_threshold,
                nfeatures=args.nfeatures,
                ratio=args.ratio,
                depth_abs=args.depth_abs,
                depth_rel=args.depth_rel,
                pnp_error=args.pnp_error,
                fast_threshold=args.fast_threshold,
                scale_factor=args.scale_factor,
                nlevels=args.nlevels,
                pnp_iters=args.pnp_iters,
                min_inliers=args.min_inliers,
                grid_rows=args.grid_rows,
                grid_cols=args.grid_cols,
                max_per_cell=args.max_per_cell,
            )
        else:
            result = run_sequence(
                sequence,
                args.out / sequence.name,
                str(args.mask_model) if args.mask_model else None,
                args.mask_threshold,
                args.nfeatures,
                args.ratio,
                args.depth_abs,
                args.depth_rel,
                args.pnp_error,
                args.fast_threshold,
                args.scale_factor,
                args.nlevels,
                args.edge_threshold,
                args.pnp_iters,
                args.min_inliers,
                args.strategy,
                args.confidence_threshold,
                args.max_matches,
                args.min_features,
                args.temporal_alpha,
                args.solver,
                args.rigid_threshold,
                args.grid_rows,
                args.grid_cols,
                args.max_per_cell,
                not args.no_pnp_refine,
            )
        results.append(result)
        print(json.dumps(result, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
