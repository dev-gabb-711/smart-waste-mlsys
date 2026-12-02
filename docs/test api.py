"""API tests for the Cloud FastAPI service (health, feedback, model registry)."""
import json
import pytest

from conftest import CLASSES

# Field names for POST /feedback. Align with cloud_api/main.py if Member 3 uses different ones.
IMAGE_FIELD = "image"
FORM = {"predicted_class": "plastic", "corrected_class": "glass",
        "confidence": "0.81", "model_version": "v1.0.0"}


def _post_feedback(client, jpeg, **overrides):
    data = {**FORM, **overrides}
    return client.post("/feedback", data=data,
                       files={IMAGE_FIELD: ("test.jpg", jpeg, "image/jpeg")})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") in ("ok", "healthy", "OK")


def test_feedback_starts_empty(client):
    r = client.get("/feedback")
    assert r.status_code == 200
    body = r.json()
    count = body["count"] if isinstance(body, dict) else len(body)
    assert count == 0


def test_post_feedback_saves_image_and_metadata(client, sample_jpeg_bytes, feedback_dir):
    r = _post_feedback(client, sample_jpeg_bytes)
    assert r.status_code in (200, 201)

    files = list(feedback_dir.rglob("*"))
    assert any(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in files), "image not saved"
    meta_files = [f for f in files if f.suffix == ".json"]
    assert meta_files, "metadata JSON not saved"
    meta = json.loads(meta_files[0].read_text())
    assert meta.get("corrected_class") == "glass"


def test_feedback_count_increments(client, sample_jpeg_bytes):
    _post_feedback(client, sample_jpeg_bytes)
    _post_feedback(client, sample_jpeg_bytes, corrected_class="paper")
    body = client.get("/feedback").json()
    count = body["count"] if isinstance(body, dict) else len(body)
    assert count == 2


def test_feedback_rejects_invalid_class(client, sample_jpeg_bytes):
    r = _post_feedback(client, sample_jpeg_bytes, corrected_class="metal")
    assert r.status_code in (400, 422)


def test_feedback_rejects_missing_image(client):
    r = client.post("/feedback", data=FORM)
    assert r.status_code in (400, 422)


def test_model_latest_metadata(client):
    r = client.get("/model/latest")
    assert r.status_code == 200
    assert "version" in r.json()


def test_model_download_returns_file(client):
    r = client.get("/model/download")
    if r.status_code == 404:
        pytest.skip("No model file registered yet (model_v1.pt not present in this environment)")
    assert r.status_code == 200
    assert len(r.content) > 0