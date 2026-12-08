import argparse
import json
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision.models import mobilenet_v2

from preprocessing import get_transforms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "artifacts" / "model_v2.pt"
MANIFEST_PATH = ROOT / "docs" / "split_manifest.json"
DATASET_ROOT = ROOT.parent / "trashnet-raw" / "dataset-resized"


def resolve_image_path(original_path):
    # Manifest paths may be Windows-style (backslashes) or Mac/Linux-style (forward slashes).
    # PureWindowsPath splits on both separators on any OS, so this works on every laptop.
    if Path(original_path).exists():
        return Path(original_path)
    parts = PureWindowsPath(original_path).parts
    for i, part in enumerate(parts):
        if part.lower() == "dataset-resized":
            return DATASET_ROOT / Path(*parts[i + 1 :])
    raise ValueError(f"Invalid dataset path: {original_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACT, help="Path to .pt checkpoint")
    args = parser.parse_args()

    artifact_path = args.model if args.model.is_absolute() else ROOT / args.model
    device = torch.device("cpu")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    test_samples = manifest["test"]

    checkpoint = torch.load(artifact_path, map_location=device, weights_only=True)
    classes = checkpoint["classes"]

    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    transform = get_transforms(train=False)

    # Warm up CPU once
    dummy = torch.zeros((1, 3, 224, 224), device=device)
    with torch.inference_mode():
        _ = model(dummy)

    y_true, y_pred, latencies_ms = [], [], []

    with torch.inference_mode():
        for sample in test_samples:
            image_path = resolve_image_path(sample["path"])
            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)

            t0 = time.perf_counter()
            output = model(image_tensor)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_idx = output.argmax(dim=1).item()
            y_true.append(sample["label"])
            y_pred.append(classes[pred_idx])

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    print("\n========== MODEL EVALUATION ==========")
    print(f"Artifact:        {artifact_path.name}")
    print(f"Model Version:   {checkpoint.get('version', 'unknown')}")
    print("Device:          CPU")
    print(f"Test Images:     {len(test_samples)}")
    print(f"\nAccuracy:        {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro Precision: {prec:.4f}")
    print(f"Macro Recall:    {rec:.4f}")
    print(f"Macro F1-Score:  {f1:.4f} ({f1 * 100:.2f}%)")
    print(f"Avg CPU Latency: {np.mean(latencies_ms):.2f} ms (p95: {np.percentile(latencies_ms, 95):.2f} ms)")
    print(f"\nClass Order:     {classes}")
    print("\nConfusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()