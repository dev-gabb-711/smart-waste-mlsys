"""
Smart Waste Classification - Edge App (Streamlit).

Run from the repo root:
    streamlit run edge_app/app.py

Optional: start the cloud first so feedback and model updates work:
    uvicorn cloud_api.main:app --reload
Without the cloud the app still classifies offline; feedback is queued locally.
"""

from __future__ import annotations

import io
import json
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import av
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

# `streamlit run edge_app/app.py` only puts edge_app/ on sys.path, so add the
# repo root too (needed for training.preprocessing).
EDGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EDGE_DIR.parent
for _p in (str(EDGE_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inference  # noqa: E402  (module import so MODEL_VERSION is always read live)
from inference import predict, reload_model  # noqa: E402
from training.preprocessing import CLASSES  # noqa: E402

try:
    import api_client  # noqa: E402  (Person 2)
except Exception:  # empty file, import error, missing dependency...
    api_client = None

STUB_DIR = REPO_ROOT / "feedback_data" / "pending_stub"
DOWNLOAD_DIR = REPO_ROOT / "artifacts" / "downloads"
LIVE_INFER_EVERY_N_FRAMES = 5

st.set_page_config(page_title="Smart Waste Edge Classifier", layout="centered")


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------

@st.cache_resource
def _load_model_once() -> str:
    """Load the active model a single time per server process."""
    return reload_model()


try:
    _load_model_once()
except FileNotFoundError as exc:
    st.error(
        f"No model file found.\n\n{exc}\n\n"
        "Run `python training/train_baseline.py` first to create artifacts/model_v1.pt."
    )
    st.stop()


def current_version() -> str:
    return inference.MODEL_VERSION


# ------------------------------------------------------------------
# Cloud helpers (all failures are caught: the edge must never crash)
# ------------------------------------------------------------------

def _client_fn(name: str):
    return getattr(api_client, name, None) if api_client is not None else None


def _to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _save_local_stub(img: Image.Image, result: dict, corrected: str) -> str:
    """Offline fallback: queue the correction on disk so it is not lost."""
    STUB_DIR.mkdir(parents=True, exist_ok=True)
    sample_id = uuid.uuid4().hex[:10]
    img.convert("RGB").save(STUB_DIR / f"{sample_id}.jpg", format="JPEG")
    record = {
        "id": sample_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_label": result["class"],
        "corrected_label": corrected,
        "confidence": result["confidence"],
        "model_version": result["model_version"],
        "status": "queued_offline",
    }
    (STUB_DIR / f"{sample_id}.json").write_text(json.dumps(record, indent=2))
    return sample_id


def send_feedback(img: Image.Image, result: dict, corrected: str) -> tuple[bool, str]:
    """Returns (sent_to_cloud, message)."""
    submit = _client_fn("submit_feedback")
    if submit is not None:
        try:
            resp = submit(
                _to_jpeg_bytes(img),
                predicted_label=result["class"],
                corrected_label=corrected,
                confidence=float(result["confidence"]),
                model_version=result["model_version"],
            )
        except Exception:
            resp = None
        if resp:
            record = resp.get("record", resp) if isinstance(resp, dict) else {}
            rid = record.get("id", "") if isinstance(record, dict) else ""
            return True, f"Feedback sent to the cloud{f' (ID: `{rid}`)' if rid else ''}."

    sample_id = _save_local_stub(img, result, corrected)
    reason = "cloud unreachable" if submit is not None else "cloud client not set up yet"
    return False, f"Saved locally instead ({reason}). Queued as `{sample_id}` in feedback_data/pending_stub/."


def check_and_pull_update() -> tuple[str, str]:
    """Returns (level, message) where level is success/info/warning."""
    get_latest = _client_fn("get_latest_model_info")
    download = _client_fn("download_latest_model")
    if get_latest is None or download is None:
        return "warning", "Cloud client (edge_app/api_client.py) is not ready yet."

    try:
        info = get_latest()
    except Exception:
        info = None
    if not info:
        return "warning", "Cloud is unreachable. Still running the local model offline."

    latest = info.get("active_version") or info.get("version")
    if latest and latest == current_version():
        return "info", f"Already on the latest model ({latest})."

    try:
        path = download(DOWNLOAD_DIR)
    except Exception:
        path = None
    if not path:
        return "warning", f"Found {latest} on the cloud but the download failed."

    old = current_version()
    try:
        inference.load_model(path)  # hot-swap; version is read from the checkpoint
    except Exception as exc:
        return "warning", f"Downloaded file could not be loaded ({exc}). Still on {old}."
    _clear_cached_predictions()
    return "success", f"Model updated: {old} -> {current_version()}"


def _clear_cached_predictions():
    for key in ("captured_frame", "captured_result", "pred_key", "pred_result"):
        st.session_state.pop(key, None)


# ------------------------------------------------------------------
# Sidebar: model status + update
# ------------------------------------------------------------------

with st.sidebar:
    st.header("Edge model")
    st.metric("Active version", current_version())
    if api_client is not None and getattr(api_client, "CLOUD_API_URL", None):
        st.caption(f"Cloud: `{api_client.CLOUD_API_URL}`")

    if st.button("Check for model update", type="primary", width="stretch"):
        with st.spinner("Contacting cloud..."):
            level, msg = check_and_pull_update()
        st.session_state["update_msg"] = (level, msg)
        if level == "success":
            st.rerun()

    if st.button("Reload local model", width="stretch",
                 help="Re-read artifacts/registry.json and load the active model from disk."):
        old = current_version()
        try:
            new = reload_model()
            _clear_cached_predictions()
            st.session_state["update_msg"] = ("success", f"Reloaded from disk: {old} -> {new}")
            st.rerun()
        except Exception as exc:
            st.session_state["update_msg"] = ("warning", f"Reload failed: {exc}")

    if "update_msg" in st.session_state:
        level, msg = st.session_state["update_msg"]
        getattr(st, level)(msg)


# ------------------------------------------------------------------
# Live webcam processor
# ------------------------------------------------------------------

class WasteVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame: Image.Image | None = None
        self.latest_result: dict | None = None
        self.frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_image()  # PIL RGB
        self.frame_count += 1

        res = self.latest_result
        # Run inference every Nth frame so the video stays smooth on CPU.
        if res is None or self.frame_count % LIVE_INFER_EVERY_N_FRAMES == 1:
            try:
                res = predict(img)
                with self.lock:
                    self.latest_frame = img.copy()
                    self.latest_result = res
            except Exception:
                pass  # keep streaming even if one frame fails

        annotated = img.copy()
        if res is not None:
            draw = ImageDraw.Draw(annotated)
            text = (
                f"{res['class'].upper()} ({res['confidence'] * 100:.1f}%) | "
                f"{res['latency_ms']} ms | {res['model_version']}"
            )
            draw.rectangle([(0, 0), (annotated.width, 36)], fill=(20, 20, 20))
            draw.text((10, 10), text, fill=(0, 255, 140))
        return av.VideoFrame.from_image(annotated)


def predict_cached(img: Image.Image, key: str) -> dict:
    """Avoid re-running inference on every Streamlit rerun for the same image."""
    full_key = f"{key}|{current_version()}"
    if st.session_state.get("pred_key") != full_key:
        st.session_state["pred_key"] = full_key
        st.session_state["pred_result"] = predict(img)
    return st.session_state["pred_result"]


def _file_key(f) -> str:
    return str(getattr(f, "file_id", None) or f"{f.name}-{f.size}")


# ------------------------------------------------------------------
# Main page
# ------------------------------------------------------------------

st.title("Smart Waste Classification - Edge App")
st.caption(
    f"Active local model: **{current_version()}** | "
    f"Classes: `{', '.join(CLASSES)}` | Inference: **offline CPU**"
)

mode = st.radio(
    "Select input source:",
    ["Live Webcam Stream", "Take Photo (Fallback)", "Upload Image (Fallback)"],
    horizontal=True,
)

active_image: Image.Image | None = None
active_result: dict | None = None

if mode == "Live Webcam Stream":
    st.info("Point an item at the webcam. Click **Capture current frame** to review or correct it.")
    ctx = webrtc_streamer(
        key="waste-live-stream",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=WasteVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if ctx.video_processor:
        if st.button("Capture current frame for review / correction", type="primary"):
            with ctx.video_processor.lock:
                if ctx.video_processor.latest_frame is not None:
                    st.session_state["captured_frame"] = ctx.video_processor.latest_frame.copy()
                    st.session_state["captured_result"] = dict(ctx.video_processor.latest_result)
                else:
                    st.warning("No frame yet. Wait for the video to start.")

    if "captured_frame" in st.session_state:
        active_image = st.session_state["captured_frame"]
        active_result = st.session_state["captured_result"]
        st.image(active_image, caption="Captured frame from live stream", width="stretch")

elif mode == "Take Photo (Fallback)":
    cam_file = st.camera_input("Take a photo of the waste item")
    if cam_file is not None:
        active_image = Image.open(cam_file).convert("RGB")
        active_result = predict_cached(active_image, "cam-" + _file_key(cam_file))

else:
    uploaded = st.file_uploader("Upload a waste image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        active_image = Image.open(uploaded).convert("RGB")
        st.image(active_image, caption="Uploaded image", width="stretch")
        active_result = predict_cached(active_image, "up-" + _file_key(uploaded))

# Prediction + correction flow
if active_image is not None and active_result is not None:
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted", active_result["class"].upper())
    c2.metric("Confidence", f"{active_result['confidence'] * 100:.1f}%")
    c3.metric("Latency", f"{active_result['latency_ms']:.1f} ms")
    c4.metric("Model", active_result["model_version"])

    probs = active_result.get("probabilities")
    if probs:
        with st.expander("Class probabilities"):
            for cls, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
                st.progress(float(p), text=f"{cls}: {p * 100:.1f}%")

    st.subheader("Submit correction / feedback")
    predicted = active_result["class"]
    corrected = st.selectbox(
        "Select the true waste category:",
        options=CLASSES,
        index=CLASSES.index(predicted) if predicted in CLASSES else 0,
    )
    if corrected == predicted:
        st.caption("Prediction is correct? You can still submit it as confirmed feedback.")

    if st.button("Submit feedback"):
        with st.spinner("Sending feedback..."):
            sent, msg = send_feedback(active_image, active_result, corrected)
        (st.success if sent else st.warning)(msg)
