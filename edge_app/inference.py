from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v2

# Ensure repo root is importable so we can reuse training/preprocessing.py
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.preprocessing import CLASSES, get_transforms  # noqa: E402

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
REGISTRY_PATH = ARTIFACTS_DIR / "registry.json"

DEVICE = torch.device("cpu")
INFERENCE_TRANSFORM = get_transforms(train=False)

CLASS_NAMES: list[str] = list(CLASSES)
MODEL_VERSION: str = "v1.0.0"
_MODEL: nn.Module | None = None


def _build_mobilenet_v2(num_classes: int) -> nn.Module:
    """Matches the exact architecture in training/train_baseline.py."""
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def _resolve_active_model_path() -> tuple[Path, str]:
    """Reads artifacts/registry.json to find the active model file and version."""
    version = "v1.0.0"
    model_path = ARTIFACTS_DIR / "model_v1.pt"

    if REGISTRY_PATH.exists():
        try:
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            active_ver = registry.get("active_version") or registry.get("latest_version")
            if active_ver:
                version = active_ver

            v2_path = ARTIFACTS_DIR / "model_v2.pt"
            if v2_path.exists() and str(version).startswith("v2"):
                model_path = v2_path
            elif "model_path" in registry:
                candidate = REPO_ROOT / registry["model_path"]
                if candidate.exists():
                    model_path = candidate
        except (json.JSONDecodeError, OSError):
            pass

    return model_path, version


def load_model(weights_path: Path | str | None = None) -> nn.Module:
    """Loads (or reloads) checkpoint weights onto CPU and sets eval mode."""
    global _MODEL, MODEL_VERSION, CLASS_NAMES

    resolved_version = MODEL_VERSION
    if weights_path is not None:
        target_path = Path(weights_path)
    else:
        target_path, resolved_version = _resolve_active_model_path()

    if not target_path.exists():
        # Never fall back to random weights: predictions would be meaningless.
        raise FileNotFoundError(
            f"Model file not found: {target_path}. "
            f"Run `python training/train_baseline.py` to create artifacts/model_v1.pt."
        )

    checkpoint = torch.load(target_path, map_location=DEVICE, weights_only=True)
    ckpt_classes = list(CLASSES)
    ckpt_version = None
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        ckpt_classes = list(checkpoint.get("classes", CLASSES))
        ckpt_version = checkpoint.get("version")
    else:
        state_dict = checkpoint

    # Build and load fully before swapping globals, so a bad file leaves the
    # current model untouched and a live webcam thread never sees a half-loaded model.
    model = _build_mobilenet_v2(num_classes=len(ckpt_classes))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    CLASS_NAMES = ckpt_classes
    if ckpt_version:
        MODEL_VERSION = ckpt_version
    elif weights_path is None:
        MODEL_VERSION = resolved_version
    _MODEL = model
    return _MODEL


def reload_model() -> str:
    """Hot-reloads the latest model weights from disk and returns the active version."""
    load_model()
    return MODEL_VERSION


def _to_pil_image(image: Union[Image.Image, np.ndarray]) -> Image.Image:
    """Converts PIL Images and HxWx3 NumPy arrays (from webrtc) into RGB PIL Images."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"Expected HxWx3 or HxWx4 array, got shape {image.shape}")
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        return Image.fromarray(image).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def predict(image: Union[Image.Image, np.ndarray]) -> Dict[str, Any]:
    """
    Runs local CPU inference on a PIL Image or HxWx3 NumPy array.
    Returns dict with 'class', 'confidence', 'probabilities', 'latency_ms', and 'model_version'.
    """
    global _MODEL
    if _MODEL is None:
        load_model()

    pil_img = _to_pil_image(image)
    tensor = INFERENCE_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)

    start_time = time.perf_counter()
    with torch.no_grad():
        logits = _MODEL(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    conf_val, pred_idx = torch.max(probs, dim=0)
    predicted_class = CLASS_NAMES[int(pred_idx.item())]
    confidence = float(conf_val.item())

    return {
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": {
            cls_name: float(probs[i].item()) for i, cls_name in enumerate(CLASS_NAMES)
        },
        "latency_ms": round(latency_ms, 2),
        "model_version": MODEL_VERSION,
    }


# Alias for tests/test_inference.py compatibility
predict_image = predict