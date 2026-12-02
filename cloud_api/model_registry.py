import json
from pathlib import Path
from fastapi import HTTPException

ARTIFACT_DIR = Path("artifacts")
REGISTRY_INDEX = ARTIFACT_DIR / "registry.json"


def _bootstrap_registry():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if not REGISTRY_INDEX.exists():
        v1_meta = ARTIFACT_DIR / "model_v1.json"
        if v1_meta.exists():
            meta = json.loads(v1_meta.read_text(encoding="utf-8"))
        else:
            meta = {
                "version": "v1.0.0",
                "classes": ["cardboard", "paper", "plastic", "glass"],
                "artifact_file": "model_v1.pt",
            }
        REGISTRY_INDEX.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def get_latest_model_meta() -> dict:
    _bootstrap_registry()
    return json.loads(REGISTRY_INDEX.read_text(encoding="utf-8"))


def get_latest_model_path() -> Path:
    meta = get_latest_model_meta()
    model_path = ARTIFACT_DIR / meta["artifact_file"]
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model artifact not found: {model_path}")
    return model_path