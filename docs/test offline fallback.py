"""Edge must keep working when the Cloud is down."""
import socket
import pytest

from conftest import CLASSES

inference = pytest.importorskip("edge_app.inference")


@pytest.fixture
def no_network(monkeypatch):
    """Any attempt to open a network connection fails, like a dead Cloud."""
    def boom(*a, **k):
        raise ConnectionRefusedError("network disabled for test")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setenv("CLOUD_API_URL", "http://127.0.0.1:9")


def test_inference_works_without_cloud(no_network, sample_image):
    fn = getattr(inference, "predict", None) or getattr(inference, "predict_image")
    res = fn(sample_image)
    label = res.get("class") or res.get("label") if isinstance(res, dict) else res[0]
    assert label in CLASSES


def test_feedback_submit_fails_gracefully(no_network, sample_jpeg_bytes):
    """Submitting feedback while Cloud is down must not crash the UI."""
    client_mod = pytest.importorskip("edge_app.cloud_client")
    submit = getattr(client_mod, "submit_feedback", None)
    if submit is None:
        pytest.skip("edge_app.cloud_client.submit_feedback not implemented yet")
    result = submit(sample_jpeg_bytes, predicted_class="plastic",
                    corrected_class="glass", confidence=0.8, model_version="v1.0.0")
    assert not result or result is None or result is False  # failure signalled, no exception