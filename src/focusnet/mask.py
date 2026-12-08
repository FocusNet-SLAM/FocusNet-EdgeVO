from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        return torch.sigmoid(self.mlp(self.avg(x)) + self.mlp(self.max(x)))


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        pooled = torch.cat(
            [x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1
        )
        return torch.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = x * self.channel(x)
        return x * self.spatial(x)


class DynamicMaskNet(nn.Module):
    """Small binary dynamic-region predictor.

    ``main`` is the one-CBAM model used for the accuracy-oriented variant;
    ``light`` removes attention and is the speed-oriented ablation.
    """

    def __init__(self, variant: str = "main"):
        super().__init__()
        if variant not in {"main", "light"}:
            raise ValueError("variant must be 'main' or 'light'")
        self.variant = variant
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        if variant == "main":
            self.body = nn.Sequential(
                nn.Conv2d(16, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                CBAM(32),
            )
            channels = 32
        else:
            self.body = nn.Identity()
            channels = 16
        self.head = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        return self.head(self.body(self.conv1(x)))


class DepthwiseBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1,
                      groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FocusNetV2(nn.Module):
    """Efficient multi-scale mask network for the revised FocusNet study.

    It keeps a high-resolution detail path, adds a downsampled context path,
    and uses one CBAM stage at the coarsest feature scale. All convolutions
    are depthwise-separable except the input and prediction projections.
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.detail = DepthwiseBlock(16, 16)
        self.enc2 = DepthwiseBlock(16, 32, stride=2)
        self.enc3 = DepthwiseBlock(32, 64, stride=2)
        self.enc4 = DepthwiseBlock(64, 96, stride=2)
        self.attention = CBAM(96)
        self.context = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=2, dilation=2, groups=96, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.dec3 = DepthwiseBlock(96 + 64, 64)
        self.dec2 = DepthwiseBlock(64 + 32, 32)
        self.dec1 = DepthwiseBlock(32 + 16, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        input_size = x.shape[-2:]
        d1 = self.detail(self.stem(x))
        e2 = self.enc2(d1)
        e3 = self.enc3(e2)
        e4 = self.context(self.attention(self.enc4(e3)))
        u3 = nn.functional.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = nn.functional.interpolate(u3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = nn.functional.interpolate(u2, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, d1], dim=1))
        logits = self.head(nn.functional.interpolate(u1, size=input_size, mode="bilinear", align_corners=False))
        return logits


def build_mask_model(architecture="tiny", variant="main", pretrained=False):
    if architecture == "tiny":
        return DynamicMaskNet(variant)
    if architecture == "lraspp":
        from torchvision.models.segmentation import (
            LRASPP_MobileNet_V3_Large_Weights,
            lraspp_mobilenet_v3_large,
        )
        if pretrained:
            model = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
            model.classifier.low_classifier = nn.Conv2d(40, 1, 1)
            model.classifier.high_classifier = nn.Conv2d(128, 1, 1)
        else:
            model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=1)
        model._focusnet_architecture = "lraspp"
        return model
    if architecture == "v2":
        return FocusNetV2()
    raise ValueError("architecture must be 'tiny', 'v2', or 'lraspp'")


class MaskDataset(Dataset):
    def __init__(self, records: list[dict], size: tuple[int, int] = (240, 320), augment=False):
        self.records = records
        self.height, self.width = size
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = cv2.imread(record["image"], cv2.IMREAD_COLOR)
        mask = cv2.imread(record["mask"], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(record)
        image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
        image = torch.from_numpy(image[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
        mask = torch.from_numpy((mask > 127).astype(np.float32))[None]
        return image, mask


def rgb_paths(sequence: Path) -> list[Path]:
    rgb_txt = sequence / "rgb.txt"
    rows = []
    with rgb_txt.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) >= 2:
                rows.append(sequence / fields[1])
    return rows


def _person_mask(result, shape):
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else []
    if result.masks is not None and len(classes):
        masks = result.masks.data.cpu().numpy()
        for index, cls in enumerate(classes):
            if cls != 0:
                continue
            current = cv2.resize(masks[index].astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
            mask[current > 0.5] = 255
    elif result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        for box, cls in zip(boxes, classes):
            if cls != 0:
                continue
            x1, y1, x2, y2 = np.round(box).astype(int)
            mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 255
    return mask


def generate_teacher_records(sequences: list[Path], teacher_path: str, out_dir: Path,
                             stride: int = 3, device: str = "cpu") -> list[dict]:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(teacher_path)
    records = []
    for sequence in sequences:
        paths = rgb_paths(sequence)[::max(1, stride)]
        mask_dir = out_dir / sequence.name
        mask_dir.mkdir(parents=True, exist_ok=True)
        results = model([str(path) for path in paths], device=device, verbose=False)
        for path, result in zip(paths, results):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            mask_path = mask_dir / f"{path.stem}.png"
            cv2.imwrite(str(mask_path), _person_mask(result, image.shape))
            records.append({"sequence": sequence.name, "image": str(path), "mask": str(mask_path)})
    return records


def _dice_loss(logits, target):
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def mask_metrics(model, loader, device):
    model.eval()
    tp = fp = fn = union = intersection = 0
    with torch.no_grad():
        for images, targets in loader:
            output = model(images.to(device))
            logits = output["out"] if isinstance(output, dict) else output
            predicted = torch.sigmoid(logits) > 0.5
            truth = targets.to(device) > 0.5
            tp += int((predicted & truth).sum())
            fp += int((predicted & ~truth).sum())
            fn += int((~predicted & truth).sum())
            intersection += int((predicted & truth).sum())
            union += int((predicted | truth).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": intersection / max(1, union),
            "true_positive_pixels": tp, "false_positive_pixels": fp, "false_negative_pixels": fn}


def train_mask(records_train: list[dict], records_val: list[dict], out_dir: Path,
               variant: str = "main", epochs: int = 8, batch_size: int = 8,
               size: tuple[int, int] = (240, 320), device: str = "cpu",
               architecture: str = "tiny", pretrained: bool = False,
               seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_obj = torch.device(device)
    train_loader = DataLoader(MaskDataset(records_train, size, augment=True), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(MaskDataset(records_val, size), batch_size=batch_size, shuffle=False, num_workers=0)
    model = build_mask_model(architecture, variant, pretrained=pretrained).to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    best_iou = -1.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        losses = []
        for images, targets in train_loader:
            images, targets = images.to(device_obj), targets.to(device_obj)
            output = model(images)
            logits = output["out"] if isinstance(output, dict) else output
            positive = targets.sum().clamp_min(1.0)
            negative = targets.numel() - positive
            pos_weight = (negative / positive).clamp(1.0, 20.0)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
            loss = bce + _dice_loss(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = mask_metrics(model, val_loader, device_obj)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), **metrics})
        print(json.dumps(history[-1]))
        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint = out_dir / f"focusnet_{variant}.pt"
    torch.save({"model": model.state_dict(), "architecture": architecture, "variant": variant,
                "pretrained": pretrained, "size": size, "history": history}, checkpoint)
    (out_dir / f"focusnet_{variant}_metrics.json").write_text(json.dumps({"history": history}, indent=2))
    return checkpoint


class MaskPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        self.device = torch.device(device)
        self.size = tuple(payload.get("size", (240, 320)))
        self.architecture = payload.get("architecture", "tiny")
        self.model = build_mask_model(self.architecture, payload.get("variant", "main"), pretrained=False).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval()

    def __call__(self, bgr_image: np.ndarray) -> np.ndarray:
        height, width = bgr_image.shape[:2]
        resized = cv2.resize(bgr_image, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(resized[:, :, ::-1].copy()).float().permute(2, 0, 1)[None] / 255.0
        if self.architecture == "lraspp":
            mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
            rgb = (rgb - mean) / std
        with torch.no_grad():
            output = self.model(rgb.to(self.device))
            logits = output["out"] if isinstance(output, dict) else output
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
        probability = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
        return probability
