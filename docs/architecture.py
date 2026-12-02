"""Generates docs/architecture.png  ->  python docs/make_architecture.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 7))
ax.set_xlim(0, 13); ax.set_ylim(0, 7); ax.axis("off")

def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="#333", lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)

def arrow(x1, y1, x2, y2, label="", dashed=False, dy=0.15):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#222",
                                linestyle="--" if dashed else "-"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", fontsize=8.5,
                bbox=dict(fc="white", ec="none", pad=1.5))

# Zones
ax.add_patch(FancyBboxPatch((0.2, 0.3), 5.6, 6.2, boxstyle="round,pad=0.05",
                            fc="#eef6ff", ec="#2a6fb0", lw=2))
ax.text(3.0, 6.2, "EDGE (Laptop, CPU)", ha="center", fontsize=12, weight="bold", color="#2a6fb0")
ax.add_patch(FancyBboxPatch((7.2, 0.3), 5.6, 6.2, boxstyle="round,pad=0.05",
                            fc="#fff4e8", ec="#c76a12", lw=2))
ax.text(10.0, 6.2, "CLOUD (FastAPI)", ha="center", fontsize=12, weight="bold", color="#c76a12")

# Edge
box(0.6, 4.6, 4.8, 0.9, "Input: live webcam (streamlit-webrtc)\n+ Take Photo / Upload Image fallbacks", "#ffffff")
box(0.6, 3.3, 4.8, 0.9, "edge_app/inference.py\nlocal model (model_v1.pt) -> class, confidence, latency", "#ffffff")
box(0.6, 2.0, 4.8, 0.9, "edge_app/app.py (Streamlit UI)\nprediction, latency, version, correction dropdown", "#ffffff")
box(0.6, 0.6, 4.8, 0.9, "Submit Feedback\n(offline-safe: app keeps working if Cloud is down)", "#ffffff")
arrow(3.0, 4.6, 3.0, 4.2); arrow(3.0, 3.3, 3.0, 2.9); arrow(3.0, 2.0, 3.0, 1.5)

# Cloud
box(7.6, 4.6, 4.8, 0.9, "cloud_api/main.py\nGET /health   POST /feedback   GET /feedback", "#ffffff")
box(7.6, 3.3, 4.8, 0.9, "cloud_api/storage.py\nfeedback_data/ (corrected images + JSON metadata)", "#ffffff")
box(7.6, 2.0, 4.8, 0.9, "training/train_update.py\nfine-tune v1 + replay subset (train split only) -> eval on test", "#ffffff")
box(7.6, 0.6, 4.8, 0.9, "cloud_api/model_registry.py\nmodel_v2.pt + metadata\nGET /model/latest   GET /model/download", "#ffffff")
arrow(10.0, 4.6, 10.0, 4.2); arrow(10.0, 3.3, 10.0, 2.9); arrow(10.0, 2.0, 10.0, 1.5)

# Edge <-> Cloud
arrow(5.4, 1.05, 7.6, 4.9, "1. corrected image + label", dy=0.9)
arrow(7.6, 0.95, 5.4, 3.7, "2. check / download new model", dashed=True, dy=-0.9)

plt.tight_layout()
plt.savefig("docs/architecture.png", dpi=160)
print("saved docs/architecture.png")