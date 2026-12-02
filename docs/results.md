# Model Evaluation & System Results

## Dataset & Split Summary
- **Dataset:** TrashNet (4-class subset: `cardboard`, `paper`, `plastic`, `glass`)
- **Split Strategy:** 70% Train / 15% Validation / 15% Test (seed = `42`, locked in `docs/split_manifest.json`)
- **Total Samples:** 1,980 (`train`: 1,384 | `val`: 296 | `test`: 300)

## Baseline Model (`v1.0.0`)
- **Architecture:** MobileNetV2 (ImageNet pretrained, frozen feature extractor, linear classifier head)
- **Training Config:** 5 epochs, Adam (`lr=1e-3`), batch size 32, Cross-Entropy Loss
- **Artifact:** `artifacts/model_v1.pt`

| Metric | Baseline (`v1.0.0`) | Updated (`v2.0.0`) | Delta |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | `0.8967` (89.67%) | _TBD_ | _TBD_ |
| **Test Macro-F1** | `0.8959` (89.59%) | _TBD_ | _TBD_ |
| **Avg Edge CPU Latency (ms)** | _TBD_ | _TBD_ | _TBD_ |

## Edge <-> Cloud Integration Checklist
- [x] Cloud API endpoints (`/health`, `/feedback`, `/model/latest`, `/model/download`) verified via `pytest`
- [ ] Edge local inference & offline fallback verified once `edge_app/` is implemented
- [ ] Retraining loop (`training/train_update.py`) evaluated on locked test split