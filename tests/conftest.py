"""Shared fixtures for smoke/API tests.

Run from the repo root:  pytest -v
"""
import io
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASSES = ["cardboard", "paper", "plastic", "glass"]


@pytest.fixture
def sample_image():
    """A synthetic 224x224 RGB image (no dataset needed)."""
    from PIL import Image

    random.seed(0)
    img = Image.new("RGB", (224, 224))
    img.putdata([(random.randint(0, 255),) * 3 for _ in range(224 * 224)])
    return img


@pytest.fixture
def sample_jpeg_bytes(sample_image):
    buf = io.BytesIO()
    sample_image.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def feedback_dir(tmp_path):
    """Temporary feedback folder so tests never touch the real feedback_data/."""
    d = tmp_path / "feedback_data"
    d.mkdir()
    return d


@pytest.fixture
def client(feedback_dir, monkeypatch):
    """FastAPI TestClient with storage redirected to the temp folder."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import cloud_api.storage as storage

    monkeypatch.setattr(storage, "FEEDBACK_DIR", feedback_dir)
    monkeypatch.setattr(storage, "IMAGES_DIR", feedback_dir / "images")
    monkeypatch.setattr(storage, "RECORDS_FILE", feedback_dir / "records.jsonl")

    from cloud_api.main import app
    return TestClient(app)