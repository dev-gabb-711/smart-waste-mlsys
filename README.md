# Smart Waste Classification and Adaptive Recycling System

An end-to-end, two-tier Machine Learning System (**Edge + Cloud**) built for our **MLSys** end-of-term project. The system classifies waste items locally on an Edge device using a lightweight MobileNetV2 model, collects user corrections when predictions are wrong, sends feedback to a Cloud FastAPI service for transfer-learning updates, and deploys versioned model updates back to the Edge.

---

## Project Progress Log

### Day 1 — Repository Skeleton, Dataset Lock & Baseline Model (`v1.0.0`)
* **Completed by:** Gabriel Infante
* **Date:** 11/30/2026
* **Status:** Completed and verified

**What was completed:**
1. **Repository & Environment Setup:** Initialized the `smart-waste-mlsys` directory structure (`edge_app/`, `cloud_api/`, `training/`, `artifacts/`, `feedback_data/`, `tests/`, `docs/`), configured `.gitignore` to exclude raw datasets and binary `.pt` checkpoints, and locked dependencies in `requirements.txt`.
2. **Dataset & Split Lock:** Downloaded the **TrashNet** dataset outside the repository (`../trashnet-raw/dataset-resized`) and locked the four target classes (`cardboard`, `paper`, `plastic`, `metal`). Generated a deterministic 70% / 15% / 15% train/validation/test split saved in `docs/split_manifest.json` so all team members use the exact same data partitions and the held-out test set (`286` images) is never leaked into training or replay.
3. **Baseline Transfer Learning (`v1.0.0`):** Fine-tuned a pretrained `MobileNetV2` classifier (`training/train_baseline.py`) and saved the baseline artifact (`artifacts/model_v1.pt`) and metadata (`artifacts/model_v1.json`).
   * **Baseline Test Accuracy:** `91.61%`
   * **Baseline Test Macro-F1:** `0.9164`
4. **Local Edge Inference Verification:** Implemented `edge_app/inference.py` and verified offline CPU inference on a held-out test image (`cardboard`, `0.9976` confidence, `241.55 ms` latency).

### Day 2 — Edge Application UI (`[DATE]` — `[NAME]`)
- **Completed:**
  - Built the local Streamlit Edge application (`edge_app/app.py`) powered by offline CPU inference (`LocalWasteClassifier`, `v1.0.0`).
  - Implemented **Live Webcam Stream** (`streamlit-webrtc`) with a real-time HUD overlay (predicted class, confidence score, and inference latency in ms) plus a frame-capture button for reviewing live detections.
  - Added **Take Photo** (`st.camera_input`) and **Upload Image** (`st.file_uploader`) as instant fallback input modes.
  - Built the user correction dropdown (`cardboard`, `paper`, `plastic`, `glass`) and local feedback submission stub (`feedback_data/pending_stub/`).
  - Verified end-to-end input-to-prediction flow across all three input modes locally.
- **Next Up:** Day 3 — Build the FastAPI Cloud service (`cloud_api/`) for feedback ingestion, metadata tracking, and model artifact distribution.

### Day 3 — Cloud API & Feedback Pipeline (`[DATE]` — `[NAME]`)
- **Completed:**
  - Implemented the FastAPI Cloud service (`cloud_api/main.py`) with interactive OpenAPI docs (`/docs`).
  - Built persistent feedback ingestion and validation (`cloud_api/storage.py`) storing uploaded images in `feedback_data/images/` and structured metadata records in `feedback_data/records.jsonl`.
  - Created the model artifact registry (`cloud_api/model_registry.py`, `artifacts/registry.json`) tracking the active `v1.0.0` model metadata.
  - Verified all 5 Cloud API endpoints (`GET /health`, `POST /feedback`, `GET /feedback`, `GET /model/latest`, and `GET /model/download`) via Swagger UI.
  - Built persistent feedback ingestion and validation (`cloud_api/storage.py`): uploads must be real JPEG/PNG images (max 10 MB [NOTE: can be changed]), labels and confidence are checked, and records are written with file locking to `feedback_data/images/` and `feedback_data/records.jsonl`.
  - Created the model artifact registry (`cloud_api/model_registry.py`, `artifacts/registry.json`) with version history and a `register_model()` helper so the training job can publish new model versions.
  - Added optional `limit` and `unused_only` filters to `GET /feedback`.
- **Next Up:** Day 4 — Wire the Edge app (`edge_app/api_client.py`) to the Cloud API and implement the replay-based fine-tuning update script (`training/train_update.py`).

### Day 4 — Edge UI Integration, Model Hot-Reload & Bug Fixes (`12/07/2026` — `Kent Lopez`)
- **Completed:**
  - Rebuilt the Streamlit Edge app (`edge_app/app.py`) on the new inference API (`predict`, `reload_model`) — the old `LocalWasteClassifier` import and hardcoded `model_v1.pt` path were removed.
  - Prediction panel now shows **Predicted class, Confidence, Latency (ms), and Model version**, plus a per-class probability breakdown. The live webcam HUD also shows the model version.
  - Wired **Submit Feedback** to `edge_app/api_client.submit_feedback()`. If the Cloud is unreachable (or the client isn't ready), feedback is queued locally in `feedback_data/pending_stub/` with a warning — the app never crashes offline.
  - Added a **sidebar model panel**: active version, **Check for model update** (queries `/model/latest`, downloads the new artifact to `artifacts/downloads/`, hot-swaps it), and **Reload local model** (re-reads `artifacts/registry.json`).
  - Verified **v1.0.0 → v2.0.0 hot-reload without restarting the app** (and back to v1.0.0) on the same test image.
  - **Fixes:** Python 3.9 compatibility in `edge_app/inference.py` and `edge_app/app.py` (`X | None` type hints); `inference.py` now raises a clear error when the model file is missing instead of silently using random weights; `requirements.txt` typo `httpx2` → `httpx`; `.gitignore` now excludes `artifacts/downloads/`.
  - `pytest -v`: **12 passed, 2 skipped** (skips waiting on `api_client.submit_feedback` and the Cloud model-download test).
- **Next Up:**
  - Implement `edge_app/api_client.py` (`submit_feedback`, `get_latest_model_info`, `download_latest_model`) with timeouts and graceful offline failure.
  - Full end-to-end demo run: predict → submit feedback → retrain `v2.0.0` → pull update from the sidebar.
  - Fill in final v2.0.0 accuracy, macro-F1, and Edge CPU latency in `docs/results.md`.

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
   │  6. Evaluate candidate & publish versioned artifact (e.g., v1.1.0)
   ▼
[Tier 1: Edge (Model Update)]
      7. Check metadata endpoint, download updated weights, and reload locally
```

---

## Teammate Setup & How to Run the Dataset Locally

Because raw datasets and binary `.pt` model files are excluded via `.gitignore`, follow these steps on your machine to reproduce the exact same environment and baseline model:

### 0. How to Run the App

Type into console
```bash
streamlit run edge_app/app.py
```
Then access the Localhost or Network Link, wait for it a bit too load and then feel free to test it

### 1. Clone the Repository & Create a Virtual Environment
```bash
git clone https://github.com/dev-gabb-711/smart-waste-mlsys.git
cd smart-waste-mlsys
python -m venv .venv
```

Activate the virtual environment:
* **Windows (Command Prompt):** `.venv\Scripts\activate.bat`
* **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
* **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Download the TrashNet Dataset (Outside the Repo)
Navigate **one folder above** `smart-waste-mlsys` so the dataset stays outside Git:
```bash
cd ..
curl.exe -L -o dataset-resized.zip https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip
```
*(On macOS/Linux, use `curl -L -o dataset-resized.zip ...` instead of `curl.exe`.)*

Extract the archive into `trashnet-raw`:
* **Windows (Command Prompt / PowerShell) & macOS/Linux:**
  ```bash
  mkdir trashnet-raw
  tar -xf dataset-resized.zip -C trashnet-raw
  ```

Verify that your folder structure looks like this:
```text
parent-folder/
├── smart-waste-mlsys/        # Your cloned Git repository
└── trashnet-raw/
    └── dataset-resized/
        ├── cardboard/
        ├── metal/
        ├── paper/
        └── plastic/
```

### 3. Generate Your Local Baseline Artifact (`v1.0.0`)
Return to `smart-waste-mlsys` and run the baseline training script. Because `docs/split_manifest.json` is tracked in Git, the script will automatically use the **exact same locked train/val/test split**:
```bash
cd smart-waste-mlsys
python training/train_baseline.py
```
This creates `artifacts/model_v1.pt` locally (~1–2 minutes on CPU).

### 4. Test Local Offline Inference
Run the Edge inference wrapper on any held-out test image:
```bash
python edge_app/inference.py ../trashnet-raw/dataset-resized/cardboard/cardboard400.jpg
```

---

## Team Role Ownership
* **Member 1 (Edge UI & Integration Lead):** Streamlit UI (`edge_app/app.py`), webcam/upload input, correction form, Edge API client (`edge_app/api_client.py`).
* **Member 2 (Edge Inference & Evaluation):** Inference wrapper (`edge_app/inference.py`), latency benchmarking, evaluation metrics (`training/evaluate.py`).
* **Member 3 (Cloud API & Storage):** FastAPI endpoints (`cloud_api/main.py`), feedback storage (`cloud_api/storage.py`), model registry (`cloud_api/model_registry.py`).
* **Member 4 (Training & Model Lifecycle):** Fine-tuning & replay update script (`training/train_update.py`), candidate evaluation, artifact versioning.
* **Member 5 (Integration, Testing & Docs Coordinator):** End-to-end integration tests (`tests/`), architecture diagram, metrics documentation (`docs/results.md`), demo script.
