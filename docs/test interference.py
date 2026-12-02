"""Smoke tests: local Edge inference works on a single image and on a video-frame-like array."""
import numpy as np
import pytest

from conftest import CLASSES

inference = pytest.importorskip("edge_app.inference")


def _unpack(result):
    """Accept dict or tuple results so the test survives small API differences."""
    if isinstance(result, dict):
        label = result.get("class") or result.get("label") or result.get("predicted_class")
        conf = result.get("confidence")
        return label, conf
    return result[0], result[1]


def _predict(img):
    fn = getattr(inference, "predict", None) or getattr(inference, "predict_image")
    return fn(img)


def test_single_image_returns_valid_class(sample_image):
    label, conf = _unpack(_predict(sample_image))
    assert label in CLASSES
    assert 0.0 <= float(conf) <= 1.0


def test_video_frame_numpy_array(sample_image):
    """streamlit-webrtc gives frames as HxWx3 numpy arrays."""
    frame = np.array(sample_image)
    label, conf = _unpack(_predict(frame))
    assert label in CLASSES
    assert 0.0 <= float(conf) <= 1.0


def test_inference_is_repeatable(sample_image):
    a = _unpack(_predict(sample_image))
    b = _unpack(_predict(sample_image))
    assert a[0] == b[0]


def test_model_version_constant():
    v = getattr(inference, "MODEL_VERSION", None)
    if v is None:
        pytest.skip("MODEL_VERSION not exposed by inference.py")
    assert v == "v1.0.0"