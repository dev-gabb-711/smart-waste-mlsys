import io
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_CLASSES = {"cardboard", "paper", "plastic", "glass"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB (CAN BE CHANGED)

# Module-level names are intentionally patchable (tests redirect them to a tmp dir).
FEEDBACK_DIR = ROOT / "feedback_data"
IMAGES_DIR = FEEDBACK_DIR / "images"
RECORDS_FILE = FEEDBACK_DIR / "records.jsonl"

_lock = threading.Lock()


def init_storage():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if not RECORDS_FILE.exists():
        RECORDS_FILE.touch()


def _display_path(path: Path) -> str:
    """Repo-relative POSIX path when possible, otherwise the full POSIX path."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _normalize_label(value: str) -> str:
    return (value or "").strip().lower()


def _validate_labels(predicted_label: str, corrected_label: str) -> tuple[str, str]:
    predicted = _normalize_label(predicted_label)
    corrected = _normalize_label(corrected_label)
    if predicted not in ALLOWED_CLASSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid predicted_label '{predicted_label}'. Allowed: {sorted(ALLOWED_CLASSES)}",
        )
    if corrected not in ALLOWED_CLASSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid corrected_label '{corrected_label}'. Allowed: {sorted(ALLOWED_CLASSES)}",
        )
    return predicted, corrected


def _validate_image(contents: bytes) -> str:
    """Verify the bytes are a real JPEG/PNG and return the file extension to use."""
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        )
    try:
        with Image.open(io.BytesIO(contents)) as img:
            fmt = img.format
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise HTTPException(status_code=415, detail=f"Unsupported image format: {fmt}")
    return ALLOWED_IMAGE_FORMATS[fmt]


async def save_feedback_item(
    file: UploadFile,
    predicted_label: str,
    corrected_label: str,
    confidence: float,
    model_version: str,
) -> dict:
    """Validate and persist one corrected sample (image + metadata). Returns the record."""
    predicted, corrected = _validate_labels(predicted_label, corrected_label)

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")
    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(status_code=400, detail="confidence must be between 0 and 1")
    model_version = (model_version or "").strip()
    if not model_version:
        raise HTTPException(status_code=400, detail="model_version must not be empty")

    contents = await file.read()
    ext = _validate_image(contents)

    init_storage()
    sample_id = uuid.uuid4().hex[:12]
    img_path = IMAGES_DIR / f"{sample_id}{ext}"
    img_path.write_bytes(contents)

    record = {
        "id": sample_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_path": _display_path(img_path),
        "predicted_label": predicted,
        "corrected_label": corrected,
        "confidence": round(confidence, 4),
        "model_version": model_version,
        "used_in_training": False,
    }

    with _lock:
        with RECORDS_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return record


def list_feedback_records() -> list[dict]:
    """All feedback records, oldest first. Corrupt lines are skipped, not fatal."""
    init_storage()
    records = []
    with _lock:
        with RECORDS_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def resolve_image_path(record: dict) -> Path:
    """Absolute path of a record's image (for the training job)."""
    p = Path(record["image_path"])
    return p if p.is_absolute() else ROOT / p


def mark_used_in_training(sample_ids) -> int:
    """Flag records as consumed by a training run. Returns how many were updated."""
    ids = set(sample_ids)
    if not ids:
        return 0
    init_storage()
    updated = 0
    with _lock:
        records = []
        with RECORDS_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("id") in ids and not rec.get("used_in_training"):
                    rec["used_in_training"] = True
                    updated += 1
                records.append(rec)
        tmp = RECORDS_FILE.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        os.replace(tmp, RECORDS_FILE)
    return updated