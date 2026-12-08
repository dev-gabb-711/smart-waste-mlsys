# Model Evaluation & System Results

## Dataset & Split Summary
- **Dataset:** TrashNet (4-class subset: `cardboard`, `paper`, `plastic`, `glass`)
- **Split Strategy:** 70% Train / 15% Validation / 15% Test (seed = `42`, locked in `docs/split_manifest.json`)
- **Total Samples:** 1,980 (`train`: 1,384 | `val`: 296 | `test`: 300)

## Model Comparison (`v1.0.0` vs. `v2.0.0`)
- **Baseline (`v1.0.0`):** MobileNetV2 (ImageNet pretrained, frozen feature extractor, linear classifier head), 5 epochs, Adam (`lr=1e-3`), batch size 32, Cross-Entropy Loss (`artifacts/model_v1.pt`).
- **Updated (`v2.0.0`):** Incremental fine-tuning on 120 feedback samples + 80 replay samples (20/class from `train` split only), 10 epochs, Adam (`lr=1e-4`), batch size 32, frozen backbone (`artifacts/model_v2.pt`).

| Metric | Baseline (`v1.0.0`) | Updated (`v2.0.0`) | Delta |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | `0.8967` (89.67%) | `0.9167` (91.67%) | `+2.00%` |
| **Test Macro-F1** | `0.8959` (89.59%) | `0.9153` (91.53%) | `+1.94%` |
| **Test Macro-Precision** | `0.8985` (89.85%) | — | — |
| **Test Macro-Recall** | `0.8944` (89.44%) | — | — |
| **Avg Edge CPU Latency** | `40.74 ms` (`p95: 125.28 ms`) | `16.33 ms` (`p95: 18.75 ms`) | `-24.41 ms` |

> **Reproducibility Note:** The metrics above match the published artifact metadata in `artifacts/registry.json` and `artifacts/model_v2.json`. Because `train_baseline.py` initializes the linear classifier head without a fixed PyTorch seed and `feedback_data/` is excluded from Git, fresh local re-runs on a new clone typically vary within `~88%–92%` accuracy depending on head initialization and the active feedback batch.

## Edge <-> Cloud Integration & QA Checklist
- [x] **Automated Test Suite (`pytest -v`):** 14/14 tests passing across Cloud API endpoints (`/health`, `/feedback`, `/model/latest`, `/model/download`), local Edge image and video-frame inference, offline fallback resilience, and model download verification.
- [x] **Edge Local Inference & Hot-Reload Verified:** Verified offline CPU inference (`16.33 ms` avg latency on `v2.0.0`) and seamless `v1.0.0 -> v2.0.0` model hot-reload in the Streamlit UI (`edge_app/app.py`).
- [x] **Retraining Loop (`training/train_update.py`) Evaluated:** Updated `load_feedback()` to ingest app-submitted corrections from `feedback_data/records.jsonl` alongside legacy class subfolders, enforced test-set leakage checks, and benchmarked `v2.0.0` on the locked 300-image test split.