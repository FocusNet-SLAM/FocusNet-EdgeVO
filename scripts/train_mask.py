#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from focusnet.mask import generate_teacher_records, train_mask


def main():
    parser = argparse.ArgumentParser(description="Train FocusNet dynamic feature masking CNN.")
    parser.add_argument("--train-sequences", nargs="+", type=Path, required=True)
    parser.add_argument("--val-sequences", nargs="+", type=Path, required=True)
    parser.add_argument("--teacher", required=True, help="Teacher segmentation model checkpoint (e.g. yolov8/yolo11n-seg.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=("main", "light"), default="main")
    parser.add_argument("--architecture", choices=("tiny", "v2", "lraspp"), default="v2")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--records", type=Path, help="Reuse an existing records.json and skip teacher inference")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.records:
        payload = json.loads(args.records.read_text(encoding="utf-8"))
        train_records, val_records = payload["train"], payload["val"]
    else:
        teacher_dir = args.out / "teacher_masks"
        train_records = generate_teacher_records(args.train_sequences, args.teacher, teacher_dir, args.stride, args.device)
        val_records = generate_teacher_records(args.val_sequences, args.teacher, teacher_dir, args.stride, args.device)
        (args.out / "records.json").write_text(json.dumps({"train": train_records, "val": val_records}, indent=2), encoding="utf-8")
    train_mask(
        train_records,
        val_records,
        args.out,
        args.variant,
        args.epochs,
        device=args.device,
        architecture=args.architecture,
        pretrained=args.pretrained,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
