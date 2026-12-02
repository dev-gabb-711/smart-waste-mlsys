"""Tests for local Edge inference (image + video frame inputs)."""
import pytest

from conftest import CLASSES

np = pytest.importorskip("numpy")
inference = pytest.importorskip("edge_app.inference")


def _unpack(result):
    """Support either (class_name, confidence) or {'class': ..., 'confidence': ...}."""
    if isinstance(result, dict):
        label = result.get("class") or result.get("label") or result.get("predicted_label")
        conf = result.get("confidence") or result.get("score")
    else:
        label, conf = result[0], result[1]
    return label, float(conf)


def _predict(img):
    fn = getattr(inference, "predict", None) or getattr(inference, "predict_image", None)
    if fn is None:
        pytest.skip("edge_app.inference prediction function not implemented yet")
    return fn(img)


def test_single_image_returns_valid_class(sample_image):
    label, conf = _unpack(_predict(sample_image))
    assert label in CLASSES
    assert 0.0 <= conf <= 1.0


def test_video_frame_numpy_array(sample_image):
    """streamlit-webrtc gives frames as HxWx3 numpy arrays."""
    frame = np.array(sample_image)
    label, conf = _unpack(_predict(frame))
    assert label in CLASSES
    assert 0.0 <= conf <= 1.0


def test_inference_is_repeatable(sample_image):
    a = _unpack(_predict(sample_image))
    b = _unpack(_predict(sample_image))
    assert a[0] == b[0]
    assert abs(a[1] - b[1]) < 1e-5


def test_model_version_constant():
    ver = getattr(inference, "MODEL_VERSION", None)
    if ver is None:
        pytest.skip("MODEL_VERSION not exposed by inference.py")
    assert isinstance(ver, str) and len(ver) > 0