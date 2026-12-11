# Scientific & Technical Report: Calibrated Deep Learning for Pediatric Chest X-Ray Pneumonia Detection with Grad-CAM Explainability

**Repository:** https://github.com/jaidevxr/pneumonia-xray-cnn  
**Live Deployment:** https://pneumonia-xray-cnn.onrender.com/  
**Report Date (UTC):** 2026-12-11  

---

## Abstract

We present an end-to-end, leakage-free deep learning system for automated screening of pediatric pneumonia from frontal chest radiographs. Evaluated on the **Kermany et al. (*Cell*, 2018)** dataset (`5,824` real radiographs), we enforce strict MD5 cryptographic hash deduplication across `train` (`4,077`), `valid` (`1,165`), and `test` (`582`) partitions (`0` cross-split leaks). We benchmark a from-scratch 4-stage Residual Squeeze-and-Excitation CNN (`CustomResidualSECNN`) against an ImageNet-pretrained `ResNet-18` backbone fine-tuned with frozen early layers (`layer1–layer3`), class-weighted binary cross-entropy, `AdamW`, and cosine annealing. Post-hoc **Temperature Scaling** ($T = 0.8590$) is fitted on validation logits to calibrate predicted probabilities, and a clinical screening threshold ($\tau = 0.46$) is selected to prioritize sensitivity. On the untouched `582`-image test set, the calibrated `ResNet-18` achieves **97.25% accuracy** (95% CI: `[95.88%, 98.45%]`), **0.9929 ROC-AUC** (95% CI: `[0.9864, 0.9972]`), **0.9970 PR-AUC** (95% CI: `[0.9940, 0.9989]`), **98.05% sensitivity**, **95.32% specificity**, **0.0246 Brier score**, and **0.0132 Expected Calibration Error (ECE)**. McNemar's exact paired test confirms statistically significant superiority over the from-scratch baseline ($p = 0.000311$). Gradient-weighted Class Activation Mapping (**Grad-CAM**) on `layer4[-1]` provides visual verification of pulmonary opacity localization.

---

## 1. Clinical Motivation & Problem Formulation

Pneumonia remains a leading cause of pediatric morbidity and mortality worldwide. Frontal chest radiography (CXR) is the primary imaging modality for confirming pulmonary consolidation and infiltrates, yet rapid expert radiological interpretation is often constrained in resource-limited or high-volume clinical settings.

From a clinical decision-support perspective, **false negatives** (missed pneumonia cases) carry higher immediate clinical risk than **false positives** (which trigger confirmatory physician/radiologist review). Accordingly, our modeling and evaluation framework optimizes:
1. **Discrimination:** High ROC-AUC and Precision-Recall AUC.
2. **Calibration:** Reliable probability estimates (low Brier score and ECE) so reported confidence reflects true empirical risk.
3. **High Clinical Sensitivity:** Threshold optimization on validation data targeting $\ge 95\%$ recall without sacrificing specificity.
4. **Visual Transparency:** Spatial attribution via Grad-CAM to verify that predictions rely on lung parenchyma rather than radiographic borders or text markers.

We encode the binary classification task following clinical convention:
- $y = 1$: **PNEUMONIA** (positive class)
- $y = 0$: **NORMAL** (negative class)

---

## 2. Dataset Provenance & Zero-Leakage Audit

### 2.1 Source Dataset
All experiments use the real **Kermany et al. (*Cell*, 2018)** pediatric chest X-ray dataset (`5,824` JPEG/PNG radiographs).

### 2.2 Cryptographic MD5 Deduplication
Medical imaging datasets frequently contain duplicate or near-duplicate scans across splits, which artificially inflates validation and test metrics. In [src/pneumonia_cnn/data.py](../src/pneumonia_cnn/data.py), every image file is hashed with **MD5** prior to splitting, enforcing strict hash disjointness with priority `test > valid > train`.

| Split | Raw Images | Duplicates / Leaks Removed | Clean Total | Pneumonia ($y=1$) | Normal ($y=0$) | Prevalence |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | 4,077 | 0 | **4,077** | 2,973 | 1,104 | 72.92% |
| **Validation** | 1,165 | 0 | **1,165** | 861 | 304 | 73.91% |
| **Test (Untouched)** | 582 | 0 | **582** | 411 | 171 | 70.62% |
| **Total** | **5,824** | **0** | **5,824** | **4,245** | **1,579** | **72.89%** |

Automated unit tests ([tests/test_data.py](../tests/test_data.py)) verify `train_hashes ∩ valid_hashes = ∅`, `train_hashes ∩ test_hashes = ∅`, and `valid_hashes ∩ test_hashes = ∅`.

---

## 3. Preprocessing, Augmentation & Class Imbalance

### 3.1 Input Normalization
All radiographs are converted to 3-channel RGB, resized to `160 × 160` pixels (bilinear resampling), scaled to $[0, 1]$, and standardized using ImageNet channel statistics:
$$\mu = (0.485, 0.456, 0.406), \quad \sigma = (0.229, 0.224, 0.225)$$

### 3.2 Clinically Valid Data Augmentation
Training-set augmentations ([src/pneumonia_cnn/data.py](../src/pneumonia_cnn/data.py)) are restricted to transformations that preserve thoracic anatomy:
- `RandomHorizontalFlip(p=0.5)`
- `RandomRotation(degrees=7)` (simulating minor patient positioning tilt)
- `ColorJitter(brightness=0.10, contrast=0.10)` (simulating radiographic exposure variation)

**Anatomical Exclusion:** Vertical flips and extreme geometric warps are explicitly excluded because inverted diaphragms/apices are anatomically invalid. Validation and test sets use deterministic resizing and normalization only.

### 3.3 Class-Weighted Loss Function
To prevent majority-class bias (`2,973` Pneumonia vs `1,104` Normal in `train`), we use class-weighted `BCEWithLogitsLoss` with positive-class weight computed strictly from the training split:
$$w_{\text{pos}} = \frac{N_{\text{normal, train}}}{N_{\text{pneumonia, train}}} = \frac{1104}{2973} = 0.3713$$

$$\mathcal{L}(z, y) = -\left[ w_{\text{pos}} \cdot y \log \sigma(z) + (1 - y) \log (1 - \sigma(z)) \right]$$

---

## 4. Model Architectures & Optimization

We benchmark two distinct convolutional architectures ([src/pneumonia_cnn/models.py](../src/pneumonia_cnn/models.py)) under identical data splits, batch size (`64`), `AdamW` weight decay (`1e-4`), gradient norm clipping (`max_norm=2.0`), and `CosineAnnealingLR` scheduling:

### 4.1 Baseline: `CustomResidualSECNN` (Trained from Scratch)
A 4-stage residual convolutional network incorporating **Squeeze-and-Excitation (SE)** channel attention (*Hu et al., CVPR 2018*):
- **Stem:** `Conv2d(3 → 16, k=3, s=2)` + `BatchNorm2d` + `ReLU`
- **Stages 1–4:** `ResidualSEBlock` with channel progression `16 → 32 → 64 → 128 → 128`, each with two $3\times 3$ convolutions, residual skip connection, and SE channel recalibration (`reduction=8`)
- **Head:** `AdaptiveAvgPool2d(1)` → `Dropout(0.35)` → `Linear(128, 1)`
- **Optimizer:** `AdamW(lr=6e-4, weight_decay=1e-4)` for `3` epochs

### 4.2 Transfer Learning: `ResNet-18` (Frozen Early Backbone)
ImageNet-pretrained `ResNet-18` (*He et al., CVPR 2016*) adapted for medical transfer learning:
- **Frozen Layers:** `conv1`, `bn1`, `layer1`, `layer2`, `layer3` are frozen (`requires_grad=False`) to retain general low-level edge/texture filters and prevent overfitting on 4,077 radiographs.
- **Trainable Layers:** `layer4` and a regularized classification head `Dropout(0.30) → Linear(512, 1)` are fine-tuned with `AdamW(lr=2e-4, weight_decay=1e-4)` for `4` epochs, restoring the checkpoint with highest validation ROC-AUC.

---

## 5. Training Dynamics & Generalization Audit (Overfitting / Underfitting Check)

All epoch-level metrics recorded in [artifacts/metrics_report.json](../artifacts/metrics_report.json):

| Model | Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val ROC-AUC | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `custom_se_cnn` | 1 | 0.1760 | 85.85% | 0.1134 | 90.39% | 0.9793 | 206.5 |
| `custom_se_cnn` | 2 | 0.1217 | 90.56% | 0.0884 | 92.02% | 0.9854 | 221.9 |
| `custom_se_cnn` | 3 | 0.1049 | 92.03% | 0.0736 | 95.28% | 0.9890 | 234.5 |
| `resnet18` | 1 | 0.1041 | 92.52% | 0.0679 | 94.76% | 0.9924 | 284.8 |
| `resnet18` | 2 | 0.0670 | 95.24% | 0.0717 | 93.73% | 0.9953 | 321.1 |
| **`resnet18` (Selected)** | **3** | **0.0481** | **97.13%** | **0.0394** | **97.85%** | **0.9969** | 321.9 |
| `resnet18` | 4 | 0.0352 | 97.72% | 0.0385 | 97.25% | 0.9968 | 328.8 |

### Generalization Gap Analysis
At the selected `ResNet-18` checkpoint (Epoch 3, `val_auc = 0.9969`):
- `Train Accuracy` = **97.13%**
- `Validation Accuracy` = **97.85%**
- `Test Accuracy` = **97.08%** (default $\tau=0.50$) / **97.25%** (clinical $\tau=0.46$)

The train–validation–test spread is $< 0.8\%$, confirming **neither overfitting nor underfitting**.

![Training Curves](../artifacts/plots/training_curves.png)

---

## 6. Post-Hoc Probability Calibration & Clinical Thresholding

### 6.1 Temperature Scaling
Deep neural networks are often miscalibrated on out-of-sample data. Following *Guo et al. (ICML, 2017)*, we fit a single scalar temperature $T > 0$ on validation logits $z_i$ via bounded scalar minimization (`scipy.optimize.minimize_scalar`) of Negative Log-Likelihood:
$$\hat{p}_i = \sigma\!\left(\frac{z_i}{T}\right), \quad T^* = 0.8590$$

On the untouched test set, the calibrated `ResNet-18` achieves:
- **Brier Score:** `0.0246` (vs `0.0450` for `CustomResidualSECNN`)
- **Expected Calibration Error (ECE, 10 bins):** `0.0132` (vs `0.0418` for `CustomResidualSECNN`)

![Calibration Curve](../artifacts/plots/calibration_curve.png)

### 6.2 Clinical Screening Threshold Optimization
Searching thresholds $\tau \in [0.10, 0.90]$ on calibrated validation probabilities to satisfy $\text{Sensitivity} \ge 0.95$ while maximizing accuracy and $F_2$-score yielded:
- **Optimal Clinical Threshold:** $\tau^* = 0.4600$
- **Validation Performance at $\tau^*$:** Sensitivity = `98.37%`, Accuracy = `97.94%`, $F_2 = 0.9847$

---

## 7. Untouched Test-Set Results & Statistical Significance

All confidence intervals are computed via **1,000-resample stratified bootstrap** ([src/pneumonia_cnn/evaluate.py](../src/pneumonia_cnn/evaluate.py)).

### 7.1 Quantitative Performance Comparison ($N = 582$)

| Metric | `ResNet-18` ($\tau = 0.46$, Clinical) | `ResNet-18` ($\tau = 0.50$, Default) | `CustomResidualSECNN` ($\tau = 0.50$) |
|---|---:|---:|---:|
| **Accuracy (95% CI)** | **97.25%** `[0.9588, 0.9845]` | 97.08% `[0.9570, 0.9829]` | 93.81% `[0.9175, 0.9570]` |
| **ROC-AUC (95% CI)** | **0.9929** `[0.9864, 0.9972]` | 0.9929 `[0.9864, 0.9972]` | 0.9863 `[0.9783, 0.9927]` |
| **PR-AUC (95% CI)** | **0.9970** `[0.9940, 0.9989]` | 0.9970 `[0.9940, 0.9989]` | 0.9941 `[0.9904, 0.9970]` |
| **Sensitivity (Recall)** | **98.05%** | 97.81% | 93.92% |
| **Specificity** | **95.32%** | 95.32% | 93.57% |
| **Precision (PPV)** | **98.05%** | 98.05% | 97.23% |
| **NPV** | **95.32%** | 94.77% | 86.49% |
| **$F_1$-Score** | **0.9805** | 0.9793 | 0.9554 |
| **$F_2$-Score** | **0.9805** | 0.9786 | 0.9456 |
| **Brier Score** | **0.0246** | 0.0246 | 0.0450 |
| **ECE** | **0.0132** | 0.0132 | 0.0418 |

### 7.2 Confusion Matrices ($N = 582$: 411 Pneumonia, 171 Normal)
- **`ResNet-18` (Clinical $\tau = 0.46$):** `TN = 163`, `FP = 8`, `FN = 8`, `TP = 403`
- **`ResNet-18` (Default $\tau = 0.50$):** `TN = 163`, `FP = 8`, `FN = 9`, `TP = 402`
- **`CustomResidualSECNN` ($\tau = 0.50$):** `TN = 160`, `FP = 11`, `FN = 25`, `TP = 386`

![ROC and PR Curves](../artifacts/plots/roc_pr_curves.png)
![Confusion Matrices](../artifacts/plots/confusion_matrix.png)

### 7.3 McNemar's Exact Paired Test
Comparing `ResNet-18` vs `CustomResidualSECNN` on the identical 582 test radiographs:
- Cases where only `ResNet-18` was correct ($n_{10}$): **23**
- Cases where only `CustomResidualSECNN` was correct ($n_{01}$): **4**
- Total discordant pairs: **27**
- Exact binomial two-sided $p$-value: **$p = 0.000311$** ($< 0.05$, statistically significant)

---

## 8. Visual Explainability (Grad-CAM)

In [src/pneumonia_cnn/gradcam.py](../src/pneumonia_cnn/gradcam.py), Grad-CAM (*Selvaraju et al., ICCV 2017*) hooks the final convolutional block (`layer4[-1]` in `ResNet-18`) to compute channel importance weights via global average pooling of gradients:
$$\alpha_k = \frac{1}{Z} \sum_i \sum_j \frac{\partial z}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}} = \text{ReLU}\!\left(\sum_k \alpha_k A^k\right)$$

The upsampled $[0, 1]$ heatmap is blended onto the original radiograph using a pure-NumPy Jet colormap ($\alpha = 0.42$), enabling rapid verification that high-risk predictions localize to pulmonary consolidation and infiltrates.

![Grad-CAM Gallery](../artifacts/plots/gradcam_gallery.png)

---

## 9. Production Architecture & Memory Optimization

To deploy PyTorch + Grad-CAM + FastAPI + React/Tailwind reliably within a **512 MB RAM** container ([Dockerfile](../Dockerfile)):
1. **Zero Heavy Plotting Libraries in Inference:** Removed `matplotlib`, `scipy`, and `scikit-learn` from [src/pneumonia_cnn/predict.py](../src/pneumonia_cnn/predict.py) and runtime Grad-CAM blending, replacing them with a pure-NumPy Jet colormap and scalar sigmoid.
2. **Thread & Image Bounds:** Configured `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`, and early downsampling of oversized uploads (`max_dim <= 512`) before tensor conversion.
3. **Automated Verification:** All 5 integration and unit tests in [tests/](../tests/) (`test_data.py`, `test_pipeline.py`, `test_api.py`) pass (`5 passed in 10.37s`), and live `/predict?include_gradcam=true` requests on `https://pneumonia-xray-cnn.onrender.com` return `200 OK`.

---

## 10. Limitations & Clinical Safety

1. **Pediatric Cohort Specificity:** The Kermany et al. (2018) dataset primarily comprises pediatric patients (ages 1–5) from Guangzhou Women and Children's Medical Center; performance on adult or geriatric cohorts requires external domain validation.
2. **Binary Formulation:** The model classifies `NORMAL` vs `PNEUMONIA` and does not differentiate bacterial vs. viral etiology, pleural effusion, tuberculosis, or pneumothorax.
3. **Intended Use:** Strictly for educational and research triage support—not a standalone diagnostic medical device.

---

## References

1. Kermany DS, Goldbaum M, Cai W, et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* **Cell**, 172(5):1122–1131, 2018.
2. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition.* **CVPR**, 2016.
3. Hu J, Shen L, Sun G. *Squeeze-and-Excitation Networks.* **CVPR**, 2018.
4. Guo C, Pleiss G, Sun Y, Weinberger KQ. *On Calibration of Modern Neural Networks.* **ICML**, 2017.
5. Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* **ICCV**, 2017.
6. McNemar Q. *Note on the sampling error of the difference between correlated proportions or percentages.* **Psychometrika**, 12(2):153–157, 1947.
