"""Shared fixtures for smoke/API tests.

Run from the repo root:  pytest -v
"""
import io
import os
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
    import random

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
def feedback_dir(tmp_path, monkeypatch):
    """Point the Cloud at a temp feedback folder so tests never touch the real feedback_data/."""
    d = tmp_path / "feedback_data"
    d.mkdir()
    monkeypatch.setenv("FEEDBACK_DIR", str(d))
    return d


@pytest.fixture
def client(feedback_dir, monkeypatch):
    """FastAPI TestClient with storage redirected to the temp folder."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import cloud_api.storage as storage
    for attr in ("FEEDBACK_DIR", "FEEDBACK_PATH", "DATA_DIR"):
        if hasattr(storage, attr):
            monkeypatch.setattr(storage, attr, type(getattr(storage, attr))(feedback_dir))

    from cloud_api.main import app
    return TestClient(app)