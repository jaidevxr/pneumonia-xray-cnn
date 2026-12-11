# Pneumonia Detection from Chest X-Ray Images Using CNN

**Live Web App:** https://pneumonia-xray-cnn.onrender.com/  
**Full Scientific Report:** [docs/SCIENTIFIC_REPORT.md](docs/SCIENTIFIC_REPORT.md)

A scientifically rigorous, calibrated, and explainable deep learning system for pediatric **Pneumonia Detection** from Chest X-Ray radiographs, built on the real **Kermany et al. (*Cell*, 2018)** dataset.

---

## Key Verified Results (Untouched 582-Image Test Set)

| Model | Threshold | Accuracy (95% CI) | ROC-AUC (95% CI) | PR-AUC (95% CI) | Sensitivity (Recall) | Specificity | Brier Score | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet-18 (Calibrated, Clinical Th)** | `0.46` | **97.25%** `[0.9588, 0.9845]` | **0.9929** `[0.9864, 0.9972]` | **0.9970** `[0.9940, 0.9989]` | **98.05%** | **95.32%** | **0.0246** | **0.0132** |
| **ResNet-18 (Calibrated, Default Th)** | `0.50` | **97.08%** `[0.9570, 0.9829]` | **0.9929** `[0.9864, 0.9972]` | **0.9970** `[0.9940, 0.9989]` | **97.81%** | **95.32%** | **0.0246** | **0.0132** |
| **CustomResidualSECNN (From Scratch)** | `0.50` | 93.81% `[0.9175, 0.9570]` | 0.9863 `[0.9783, 0.9927]` | 0.9941 `[0.9904, 0.9970]` | 93.92% | 93.57% | 0.0450 | 0.0418 |

- **McNemar's Exact Test** (`ResNet-18` vs `CustomResidualSECNN`): `p = 0.000311` (`23` vs `4` discordant pairs) — statistically significant improvement at $\alpha = 0.05$.
- **Generalization Check (No Overfitting / No Underfitting):**
  - `ResNet-18` Epoch 3 (selected checkpoint): `train_acc = 97.13%`, `val_acc = 97.85%`, `test_acc = 97.08%` (`97.25%` at clinical threshold `0.46`).
- **Dataset MD5 Deduplication Audit:**
  - `train`: `4,077` images (`2,973` Pneumonia, `1,104` Normal)
  - `valid`: `1,165` images (`861` Pneumonia, `304` Normal)
  - `test`: `582` images (`411` Pneumonia, `171` Normal)
  - Cross-split / intra-split duplicates detected: `0`

---

## Scientific Methodology

1. **Zero Data Leakage:** Every radiograph is MD5-hashed before training (`src/pneumonia_cnn/data.py`), enforcing strict hash disjointness across `test > valid > train`.
2. **Clinically Valid Augmentations:** Training applies only `RandomHorizontalFlip(0.5)`, `RandomRotation(7°)`, and `ColorJitter(0.10, 0.10)`—avoiding clinically invalid vertical flips.
3. **Imbalance & Regularization:** Class-weighted `BCEWithLogitsLoss` (`pos_weight = 0.3713`), `AdamW` (`weight_decay=1e-4`), Dropout (`0.30`–`0.35`), gradient clipping (`max_norm=2.0`), `CosineAnnealingLR`, and early stopping on `val_auc`.
4. **Post-Hoc Probability Calibration:** Temperature Scaling ($T = 0.8590$) fitted on validation logits minimizes NLL and achieves `ECE = 0.0132` and `Brier = 0.0246`.
5. **Visual Explainability (Grad-CAM):** Forward/backward hooks on `layer4[-1]` (`src/pneumonia_cnn/gradcam.py`) localize lung opacities and consolidation regions driving each prediction.

---

## Project Structure

```text
├── api/main.py                      # FastAPI REST API (/health, /model-info, /predict)
├── app/streamlit_app.py             # Clean medical-scan Streamlit UI + Grad-CAM
├── artifacts/
│   ├── best_pneumonia_cnn.pt        # Trained ResNet-18 weights + temperature + threshold
│   ├── metrics_report.json          # Full audit, CIs, McNemar's test, epoch histories
│   └── plots/                       # training_curves, roc_pr_curves, calibration_curve, confusion_matrix, gradcam_gallery
├── data/chest_xray/                 # Kermany et al. (2018) train / valid / test radiographs
├── src/pneumonia_cnn/
│   ├── config.py                    # Constants & verified dataset URLs
│   ├── data.py                      # Downloader, MD5 deduplication, DataLoaders
│   ├── models.py                    # CustomResidualSECNN + ResNet-18 + DenseNet-121
│   ├── evaluate.py                  # Temperature Scaling, Bootstrap CIs, McNemar's test, plots
│   ├── gradcam.py                   # Grad-CAM heatmap & overlay generator
│   ├── train.py                     # End-to-end training & evaluation CLI
│   └── predict.py                   # Single-image inference & risk tiering
└── tests/                           # Pytest suite (data, pipeline, API)
```

---

## Quickstart

### 1. Run the React + Tailwind + FastAPI Full-Stack App (Recommended)
`uvicorn` serves both the built React + Tailwind UI (`frontend/dist`) and the ML API on port `8000`:
```bash
uvicorn api.main:app --reload --port 8000
```
Open `http://localhost:8000`.

For frontend development with hot reload:
```bash
cd frontend && npm install && npm run dev
```

### 2. Run the Streamlit UI (Alternative)
```bash
streamlit run app/streamlit_app.py
```

### 3. Run the Test Suite
```bash
pytest -v
```

### 4. Re-run Training & Evaluation
```bash
python -u -m src.pneumonia_cnn.train --epochs-custom 3 --epochs-transfer 4 --batch-size 64
```
