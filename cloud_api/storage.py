import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import HTTPException, UploadFile

ALLOWED_CLASSES = {"cardboard", "paper", "plastic", "glass"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}

FEEDBACK_DIR = Path("feedback_data")
IMAGES_DIR = FEEDBACK_DIR / "images"
RECORDS_FILE = FEEDBACK_DIR / "records.jsonl"


def init_storage():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if not RECORDS_FILE.exists():
        RECORDS_FILE.touch()


async def save_feedback_item(
    file: UploadFile,
    predicted_label: str,
    corrected_label: str,
    confidence: float,
    model_version: str,
) -> dict:
    init_storage()

    if corrected_label not in ALLOWED_CLASSES:
        raise HTTPException(status_code=400, detail=f"Invalid corrected_label: {corrected_label}")
    if predicted_label not in ALLOWED_CLASSES:
        raise HTTPException(status_code=400, detail=f"Invalid predicted_label: {predicted_label}")
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")

    sample_id = uuid.uuid4().hex[:12]
    ext = Path(file.filename or "upload.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png"}:
        ext = ".jpg"

    img_filename = f"{sample_id}{ext}"
    img_path = IMAGES_DIR / img_filename

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")

    img_path.write_bytes(contents)

    record = {
        "id": sample_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_path": str(img_path.as_posix()),
        "predicted_label": predicted_label,
        "corrected_label": corrected_label,
        "confidence": round(confidence, 4),
        "model_version": model_version,
        "used_in_training": False,
    }

    with RECORDS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return record


def list_feedback_records() -> list[dict]:
    init_storage()
    records = []
    with RECORDS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records