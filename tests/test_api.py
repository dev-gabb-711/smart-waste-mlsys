"""API tests for the Cloud FastAPI service (health, feedback, model registry)."""
import json
import pytest

IMAGE_FIELD = "file"
FORM = {
    "predicted_label": "plastic",
    "corrected_label": "glass",
    "confidence": "0.81",
    "model_version": "v1.0.0",
}


def _post_feedback(client, jpeg, **overrides):
    data = {**FORM, **overrides}
    return client.post(
        "/feedback",
        data=data,
        files={IMAGE_FIELD: ("test.jpg", jpeg, "image/jpeg")},
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_feedback_starts_empty(client):
    r = client.get("/feedback")
    assert r.status_code == 200
    assert r.json()["total_count"] == 0


def test_post_feedback_saves_image_and_metadata(client, sample_jpeg_bytes, feedback_dir):
    r = _post_feedback(client, sample_jpeg_bytes)
    assert r.status_code == 201

    saved_images = list((feedback_dir / "images").glob("*"))
    assert any(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in saved_images), "image not saved"

    records_file = feedback_dir / "records.jsonl"
    assert records_file.exists(), "records.jsonl not saved"
    lines = [json.loads(line) for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["corrected_label"] == "glass"


def test_feedback_count_increments(client, sample_jpeg_bytes):
    _post_feedback(client, sample_jpeg_bytes)
    _post_feedback(client, sample_jpeg_bytes, corrected_label="paper")
    body = client.get("/feedback").json()
    assert body["total_count"] == 2


def test_feedback_rejects_invalid_class(client, sample_jpeg_bytes):
    r = _post_feedback(client, sample_jpeg_bytes, corrected_label="metal")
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