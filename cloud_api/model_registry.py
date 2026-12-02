import json
import os
import threading
from pathlib import Path

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent

# Patchable module-level names (kept compatible with the original layout).
ARTIFACT_DIR = ROOT / "artifacts"
REGISTRY_INDEX = ARTIFACT_DIR / "registry.json"
REGISTRY_HISTORY = ARTIFACT_DIR / "registry_history.json"

DEFAULT_V1_META = {
    "version": "v1.0.0",
    "classes": ["cardboard", "paper", "plastic", "glass"],
    "artifact_file": "model_v1.pt",
}

_lock = threading.Lock()


def _write_json_atomic(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _bootstrap_registry() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if REGISTRY_INDEX.exists():
        return
    v1_meta = ARTIFACT_DIR / "model_v1.json"
    meta = json.loads(v1_meta.read_text(encoding="utf-8")) if v1_meta.exists() else dict(DEFAULT_V1_META)
    _write_json_atomic(REGISTRY_INDEX, meta)


def get_latest_model_meta() -> dict:
    with _lock:
        _bootstrap_registry()
        try:
            return json.loads(REGISTRY_INDEX.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail="Model registry is corrupted")


def get_latest_model_path() -> Path:
    meta = get_latest_model_meta()
    artifact = meta.get("artifact_file")
    if not artifact:
        raise HTTPException(status_code=500, detail="Registry entry has no artifact_file")
    model_path = ARTIFACT_DIR / Path(artifact).name  # .name blocks path traversal
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model artifact not found: {model_path.name}")
    return model_path


def list_model_versions() -> list[dict]:
    """History of all registered versions (oldest first); falls back to the latest only."""
    with _lock:
        _bootstrap_registry()
        if REGISTRY_HISTORY.exists():
            try:
                return json.loads(REGISTRY_HISTORY.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
    return [get_latest_model_meta()]


def register_model(meta: dict) -> dict:
    """Publish `meta` as the new latest model (called by the training job).

    Required keys: version, artifact_file. The weights file must already exist in artifacts/.
    """
    for key in ("version", "artifact_file"):
        if not meta.get(key):
            raise ValueError(f"model metadata is missing '{key}'")
    if not (ARTIFACT_DIR / Path(meta["artifact_file"]).name).exists():
        raise FileNotFoundError(f"Cannot register {meta['version']}: {meta['artifact_file']} not in artifacts/")

    with _lock:
        _bootstrap_registry()
        history = []
        if REGISTRY_HISTORY.exists():
            try:
                history = json.loads(REGISTRY_HISTORY.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                history = []
        if not history:  # seed with the current latest so v1 is never lost
            history = [json.loads(REGISTRY_INDEX.read_text(encoding="utf-8"))]
        history = [m for m in history if m.get("version") != meta["version"]] + [meta]
        _write_json_atomic(REGISTRY_HISTORY, history)
        _write_json_atomic(REGISTRY_INDEX, meta)
    return meta
