"""Train a lightweight 5-class Hold/Foul Grip Classifier on top of DINOv2-Small ONNX.

Expected dataset directory layout:
  data/grip_dataset/
    No_Contact/           # Tamers near/behind bull without gripping
    Valid_Hump_Hold/      # Valid hump holds
    Foul_Tail_Hold/       # Tail holds/pulls
    Foul_Horn_Hold/       # Horn holds
    Foul_Hind_Leg_Hold/   # Hind-leg holds

Usage:
  python scripts/train_grip_classifier.py --data-dir data/grip_dataset --epochs 30

Outputs:
  models/grip_classifier/grip_classifier.onnx
  models/grip_classifier/class_mapping.json
(Auto-detected and activated by GripClassifier on the next analysis run.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

CLASSES = [
    "No_Contact",
    "Valid_Hump_Hold",
    "Foul_Tail_Hold",
    "Foul_Horn_Hold",
    "Foul_Hind_Leg_Hold",
]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = 256.0 / max(1, min(h, w))
    nh, nw = max(224, int(round(h * scale))), max(224, int(round(w * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    y0, x0 = max(0, (nh - 224) // 2), max(0, (nw - 224) // 2)
    crop = resized[y0 : y0 + 224, x0 : x0 + 224].astype(np.float32) / 255.0
    return np.ascontiguousarray(((crop - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None, :], dtype=np.float32)


def extract_dataset(data_dir: Path, encoder_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    sess = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cdir = data_dir / cls_name
        if not cdir.exists():
            continue
        for p in sorted(cdir.glob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            emb = sess.run(None, {in_name: preprocess_image(p)})[0][0]
            xs.append(emb)
            ys.append(cls_idx)
    if not xs:
        raise RuntimeError(f"No labelled images found under {data_dir}")
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


class GripMLPHead(nn.Module):
    def __init__(self, in_dim: int = 384, num_classes: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-class DINOv2 Grip Classifier ONNX head.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/grip_dataset"))
    parser.add_argument("--encoder", type=Path, default=Path("models/breed_classifier/dinov2_encoder.onnx"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/grip_classifier"))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    X, y = extract_dataset(args.data_dir, args.encoder)
    print(f"Extracted {len(X)} embeddings of shape {X.shape[1]} across {len(set(y.tolist()))} classes.")

    model = GripMLPHead(in_dim=X.shape[1], num_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    tx, ty = torch.from_numpy(X), torch.from_numpy(y)

    model.train()
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        logits = model(tx)
        loss = loss_fn(logits, ty)
        loss.backward()
        opt.step()
        if ep % 10 == 0 or ep == args.epochs:
            acc = float((logits.argmax(dim=1) == ty).float().mean().item())
            print(f"Epoch {ep:3d}/{args.epochs} | loss={loss.item():.4f} | train_acc={acc*100:.1f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / "grip_classifier.onnx"
    model.eval()
    torch.onnx.export(
        model,
        torch.zeros((1, X.shape[1]), dtype=torch.float32),
        str(onnx_path),
        input_names=["embedding"],
        output_names=["logits"],
        dynamic_axes={"embedding": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    mapping_path = args.out_dir / "class_mapping.json"
    mapping_path.write_text(json.dumps({str(i): c for i, c in enumerate(CLASSES)}, indent=2), encoding="utf-8")
    print(f"Saved ONNX classifier to {onnx_path} and mapping to {mapping_path}")


if __name__ == "__main__":
    main()
