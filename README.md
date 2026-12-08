# Smart Waste Classification and Adaptive Recycling System

An end-to-end, two-tier Machine Learning System (**Edge + Cloud**) built for our **MLSys** end-of-term project. The system classifies waste items locally on an Edge device using a lightweight MobileNetV2 model, collects user corrections when predictions are wrong, sends feedback to a Cloud FastAPI service for transfer-learning updates, and deploys versioned model updates back to the Edge.

---

## Project Progress Log

### Day 1 — Repository Skeleton, Dataset Lock & Baseline Model (`v1.0.0`)
* **Completed by:** Gabriel Infante

1. **Repository & Environment Setup:** Initialized the `smart-waste-mlsys` directory structure (`edge_app/`, `cloud_api/`, `training/`, `artifacts/`, `feedback_data/`, `tests/`, `docs/`), configured `.gitignore` to exclude raw datasets and binary `.pt` checkpoints, and locked dependencies in `requirements.txt`.
2. **Dataset & Split Lock:** Downloaded the **TrashNet** dataset outside the repository (`../trashnet-raw/dataset-resized`) and locked the four target classes (`cardboard`, `paper`, `plastic`, `glass`). Generated a deterministic 70% / 15% / 15% train/validation/test split saved in `docs/split_manifest.json` (`1,980` total images: `1,384` train, `296` val, `300` test) so all team members use the exact same data partitions and the held-out test set is never leaked into training or replay.
3. **Baseline Transfer Learning (`v1.0.0`):** Fine-tuned a pretrained `MobileNetV2` classifier (`training/train_baseline.py`) and saved the baseline artifact (`artifacts/model_v1.pt`) and metadata (`artifacts/model_v1.json`).
   * **Published Baseline Test Accuracy:** `89.67%` (`0.8967`)
   * **Published Baseline Test Macro-F1:** `0.8959`
4. **Local Edge Inference Verification:** Implemented `edge_app/inference.py` and verified offline CPU inference.

### Day 2 — Edge Application UI (`edge_app/app.py`)
- **Completed by:** Marion Melanio

  - Built the local Streamlit Edge application (`edge_app/app.py`) powered by offline CPU inference.
  - Implemented **Live Webcam Stream** (`streamlit-webrtc`) with a real-time HUD overlay (predicted class, confidence score, model version, and inference latency in ms) plus a frame-capture button for reviewing live detections.
  - Added **Take Photo** (`st.camera_input`) and **Upload Image** (`st.file_uploader`) as instant fallback input modes.
  - Built the user correction dropdown (`cardboard`, `paper`, `plastic`, `glass`) and local offline feedback queue (`feedback_data/pending_stub/`).
  - Verified end-to-end input-to-prediction flow across all three input modes locally.

### Day 3 — Cloud API & Feedback Pipeline (`cloud_api/`)
- **Completed by:** Sofia Maravilla

  - Implemented the FastAPI Cloud service (`cloud_api/main.py`) with interactive OpenAPI docs (`/docs`).
  - Built persistent feedback ingestion and validation (`cloud_api/storage.py`): uploads are validated as real JPEG/PNG images (max 10 MB), labels and confidence are checked, and records are written atomically with file locking to `feedback_data/images/` and `feedback_data/records.jsonl`.
  - Created the model artifact registry (`cloud_api/model_registry.py`, `artifacts/registry.json`) with version history and `register_model()` support.
  - Verified all 5 Cloud API endpoints (`GET /health`, `POST /feedback`, `GET /feedback`, `GET /model/latest`, and `GET /model/download`).

### Day 4 — Edge Integration, Hot-Reload & Replay Training (`12/07/2026` — `Kent Lopez`)
- **Completed by:** Kent Lopez
  - Implemented `edge_app/api_client.py` (`submit_feedback`, `get_latest_model_info`, `download_latest_model`) with connection/read timeouts, atomic temp-file downloads, and graceful offline error handling.
  - Wired `edge_app/app.py` to the Cloud API and added a sidebar model panel with **Check for model update** (downloads `model_v2.pt` to `artifacts/downloads/` and hot-swaps weights without restarting the UI) and **Reload local model**.
  - Implemented incremental retraining (`training/train_update.py`) mixing `feedback_data/` corrections with a fixed `train`-split-only replay subset (20 images/class, seed `42`), cross-OS manifest path resolution, test-set leakage checks, and automatic `registry.json` promotion to `v2.0.0` (`91.67%` accuracy, `0.9153` macro-F1).

### Day 5 — QA, End-to-End Verification & Final Results (`12/08/2026` — `Gabriel Infante`)
- **Completed by:** Airam Tumbocon
  - Patched `training/train_update.py` (`load_feedback()`) to ingest app-submitted corrections from `feedback_data/records.jsonl` alongside legacy class subfolders (`feedback_data/<class>/`).
  - Enhanced `training/evaluate.py` with `--model` checkpoint selection and Edge CPU latency benchmarking (`avg` and `p95` ms).
  - Executed the full automated test suite (`pytest -v`): **14/14 tests passing** across Cloud API endpoints, local Edge image/video inference, offline fallback resilience, and model artifact downloads.
  - Completed the full end-to-end workflow (predict -> submit feedback -> retrain `v2.0.0` -> pull and hot-reload update in the Streamlit UI) and finalized `docs/results.md`.

---

## Setup and Installation
1. Clone the Repository & Install Dependencies
- Run these commands
```bash
git clone [https://github.com/dev-gabb-711/smart-waste-mlsys.git](https://github.com/dev-gabb-711/smart-waste-mlsys.git)
cd smart-waste-mlsys
python -m venv .venv
```

Activate the virutal environment
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (Command Prompt): `.venv\Scripts\activate.bat`
- macOS / Linux: `source .venv/bin/activate`

Install the Python packages
`pip install -r requirements.txt`

2. Download the Trashnet Dataset (Outside the Repo)
```bash
cd ..
curl.exe -L -o dataset-resized.zip [https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip](https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip)
mkdir trashnet-raw
tar -xf dataset-resized.zip -C trashnet-raw
cd smart-waste-mlsys
```

Verify your folder structure looks like this:
```text
parent-folder/
├── smart-waste-mlsys/        # Cloned Git repository
└── trashnet-raw/
    └── dataset-resized/
        ├── cardboard/
        ├── glass/
        ├── paper/
        └── plastic/
```

## How to Run Training and Evaluation
Make sure your virtual environment (.venv) is active and you are inside the smart-waste-mlsys root directory:
1. Train the baseline model (v1.0.0)
- Trains the MobileNetV2 classifier head on the locked train split (1,384 images) and generates artifacts/model_v1.pt + artifacts/model_v1.json:
```bash
python training/train_baseline.py
```

2. Run Incremental Retraining (v2.0.0)
- Mixes corrected samples from feedback_data/ (records.jsonl and/or class subfolders) with a fixed replay subset (20 images/class from the train split only), fine-tunes model_v1.pt, and writes artifacts/model_v2.pt, artifacts/model_v2.json, and updates artifacts/registry.json:
```bash
python training/train_update.py
```

3. Evaluate Model Accuracy & Edge CPU Latency
Evaluates any .pt checkpoint against the locked 300-image test split and reports Accuracy, Macro Precision/Recall/F1, Confusion Matrix, and CPU inference latency (avg and p95 ms):
```bash
python training/evaluate.py --model artifacts/model_v1.pt
python training/evaluate.py --model artifacts/model_v2.pt
```

4. Run the Automated Test Suite
```bash
pytest -v
```

## How to Run the Application (Edge + Cloud)
You can run the system in Full Two-Tier Mode (Edge UI connected to the Cloud API for live feedback submission and over-the-air model updates) or Offline Edge-Only Mode.

**Option A: Full Two-Tier Mode (Recommended)**
- Open two terminals inside smart-waste-mlsys (with .venv activated in both):
- Terminal 1 - Start Cloud FastAPI Server
```bash
uvicorn cloud_api.main:app --reload
```
  - Cloud API runs at http://127.0.0.1:8000 (interactive Swagger docs at http://127.0.0.1:8000/docs).
- Terminal 2 - Start the Edge Streamlit App:
```bash
streamlit run edge_app/app.py
```
  - Opens the Edge UI in your browser at http://localhost:8501.

**End-to-End Adaptive Loop Walkthrough:**
1. In the Streamlit UI, select Live Webcam Stream, Take Photo, or Upload Image to classify a waste item locally on CPU.
2. Under Submit correction / feedback, pick the true label (cardboard, paper, plastic, or glass) and click Submit feedback (sends the image + metadata to POST /feedback).
3. Run python training/train_update.py --force to retrain and publish v2.0.0 to the Cloud model registry.
4. In the Streamlit sidebar, click Check for model update to download model_v2.pt and hot-reload the model live without restarting the app.

**Option B: Offline Edge-Only Mode**
- If the Cloud API is not running, start only the Streamlit app:
```bash
streamlit run edge_app/app.py
```
- Local classification continues working offline with zero errors, and any submitted feedback is safely queued on disk under feedback_data/pending_stub/.

---

## System Architecture

```text
[Tier 1: Edge (Laptop / Streamlit)]
   │  1. Capture/upload waste image
   │  2. Run local MobileNetV2 inference (offline-capable)
   │  3. User submits correction (image + true label + predicted label + model version)
   ▼
[Tier 2: Cloud (FastAPI + PyTorch)]
   │  4. Store feedback image & JSON metadata
   │  5. Fine-tune model on feedback + fixed replay subset
   │  6. Evaluate candidate & publish versioned artifact (v2.0.0)
   ▼
[Tier 1: Edge (Model Update)]
      7. Check metadata endpoint, download updated weights, and reload locally