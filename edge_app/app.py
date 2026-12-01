import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import av
from PIL import Image, ImageDraw
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from inference import LocalWasteClassifier

st.set_page_config(page_title="Smart Waste Edge Classifier", layout="centered")

STUB_DIR = Path("feedback_data/pending_stub")
MODEL_PATH = "artifacts/model_v1.pt"


@st.cache_resource
def get_classifier() -> LocalWasteClassifier:
    return LocalWasteClassifier(MODEL_PATH)


clf = get_classifier()


class WasteVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame: Image.Image | None = None
        self.latest_result: dict | None = None
        self.frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_image()  # PIL RGB Image
        self.frame_count += 1

        # Run inference every 5th frame (~1-2x/sec on CPU) to keep video smooth
        if self.frame_count % 5 == 1 or self.latest_result is None:
            res = clf.predict(img)
            with self.lock:
                self.latest_frame = img.copy()
                self.latest_result = res
        else:
            with self.lock:
                res = self.latest_result

        # Draw live HUD banner onto the video frame
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        label_text = (
            f"{res['predicted_label'].upper()} ({res['confidence']*100:.1f}%) "
            f"| {res['latency_ms']} ms | {res['model_version']}"
        )
        draw.rectangle([(0, 0), (annotated.width, 36)], fill=(20, 20, 20))
        draw.text((10, 10), label_text, fill=(0, 255, 140))

        return av.VideoFrame.from_image(annotated)


st.title("Smart Waste Classification — Edge App")
st.caption(
    f"Active Local Model: **{clf.version}** | "
    f"Classes: `{', '.join(clf.classes)}` | Inference: **Offline CPU**"
)

mode = st.radio(
    "Select Input Source:",
    ["Live Webcam Stream", "Take Photo (Fallback)", "Upload Image (Fallback)"],
    horizontal=True,
)

active_image: Image.Image | None = None
active_result: dict | None = None

if mode == "Live Webcam Stream":
    st.info("Point an item at the webcam. Click **Capture Current Frame** below if you want to submit a correction.")
    ctx = webrtc_streamer(
        key="waste-live-stream",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=WasteVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if ctx.video_processor:
        if st.button("Capture Current Frame for Review / Correction", type="primary"):
            with ctx.video_processor.lock:
                if ctx.video_processor.latest_frame is not None:
                    st.session_state["captured_frame"] = ctx.video_processor.latest_frame.copy()
                    st.session_state["captured_result"] = dict(ctx.video_processor.latest_result)

    if "captured_frame" in st.session_state:
        active_image = st.session_state["captured_frame"]
        active_result = st.session_state["captured_result"]
        st.image(active_image, caption="Captured Frame from Live Stream", use_container_width=True)

elif mode == "Take Photo (Fallback)":
    cam_file = st.camera_input("Take a photo of the waste item")
    if cam_file is not None:
        active_image = Image.open(cam_file).convert("RGB")
        active_result = clf.predict(active_image)

else:
    uploaded = st.file_uploader("Upload a waste image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        active_image = Image.open(uploaded).convert("RGB")
        st.image(active_image, caption="Uploaded Image", use_container_width=True)
        active_result = clf.predict(active_image)

# Display Prediction + Correction Flow whenever an image/frame is selected
if active_image is not None and active_result is not None:
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Class", active_result["predicted_label"].upper())
    col2.metric("Confidence", f"{active_result['confidence'] * 100:.2f}%")
    col3.metric("Local Latency", f"{active_result['latency_ms']} ms")

    st.subheader("Submit Correction / Feedback")
    default_idx = clf.classes.index(active_result["predicted_label"])
    corrected_label = st.selectbox(
        "Select the true waste category:",
        options=clf.classes,
        index=default_idx,
    )

    if st.button("Submit Feedback"):
        # Day 2 local stub (Day 4 replaces this with POST to FastAPI Cloud)
        STUB_DIR.mkdir(parents=True, exist_ok=True)
        sample_id = uuid.uuid4().hex[:10]
        img_path = STUB_DIR / f"{sample_id}.jpg"
        meta_path = STUB_DIR / f"{sample_id}.json"

        active_image.save(img_path, format="JPEG")
        record = {
            "id": sample_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "predicted_label": active_result["predicted_label"],
            "corrected_label": corrected_label,
            "confidence": active_result["confidence"],
            "model_version": active_result["model_version"],
            "status": "queued_local_stub",
        }
        meta_path.write_text(json.dumps(record, indent=2))
        st.success(
            f"Feedback saved locally (ID: `{sample_id}`, `{active_result['predicted_label']}` -> `{corrected_label}`). "
            "Ready to wire to Cloud API once Member 3 finishes Day 3 endpoints."
        )