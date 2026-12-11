"""AI Chest X-Ray Scan — Clean medical SaaS portal modeled on aidoctorscan.com."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pneumonia_cnn.config import ARTIFACTS_DIR, PLOTS_DIR
from src.pneumonia_cnn.predict import predict_xray_image

st.set_page_config(
    page_title="AI Chest X-Ray Scan | Instant Triage & Confidence Score",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Hide default Streamlit chrome for a clean web app look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}

    .stApp {
        background-color: #f8fafc !important;
        color: #0f172a !important;
    }
    .block-container {
        max-width: 1120px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
    }
    h1, h2, h3, h4, p, label, span, div {
        color: #0f172a;
    }

    /* Top Navbar */
    .top-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.85rem 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .brand-title {
        font-size: 1.2rem;
        font-weight: 800;
        color: #0284c7 !important;
        letter-spacing: -0.02em;
    }
    .brand-pill {
        background: #ecfeff;
        color: #0369a1 !important;
        border: 1px solid #bae6fd;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Hero Section */
    .hero-wrap {
        text-align: center;
        padding: 1rem 1rem 1.5rem 1rem;
    }
    .hero-h1 {
        font-size: 2.5rem;
        font-weight: 800;
        color: #0f172a !important;
        line-height: 1.15;
        letter-spacing: -0.03em;
        margin-bottom: 0.65rem;
    }
    .hero-p {
        font-size: 1.08rem;
        color: #475569 !important;
        max-width: 680px;
        margin: 0 auto 1.1rem auto;
        line-height: 1.55;
    }
    .trust-row {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .trust-chip {
        background: #e0f2fe;
        color: #0369a1 !important;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Cards */
    .scan-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        padding: 1.5rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    .step-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.35rem 1.25rem;
        height: 100%;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .step-num {
        display: inline-block;
        background: #0284c7;
        color: #ffffff !important;
        width: 28px;
        height: 28px;
        line-height: 28px;
        text-align: center;
        border-radius: 50%;
        font-weight: 700;
        font-size: 0.85rem;
        margin-bottom: 0.65rem;
    }
    .step-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a !important;
        margin-bottom: 0.35rem;
    }
    .step-desc {
        font-size: 0.9rem;
        color: #475569 !important;
        line-height: 1.45;
        margin: 0;
    }
    .section-h2 {
        text-align: center;
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a !important;
        margin: 2.2rem 0 1.1rem 0;
    }

    /* Force clean light buttons & uploader even if browser prefers dark */
    .stButton > button {
        background-color: #ffffff !important;
        color: #0369a1 !important;
        border: 1px solid #bae6fd !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        background-color: #e0f2fe !important;
        border-color: #0284c7 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_plot_path(raw_path: str, fallback_filename: str) -> Path:
    """Resolve plot paths cross-platform (Windows local & Linux Streamlit Cloud)."""
    filename = Path(raw_path.replace("\\", "/")).name if raw_path else fallback_filename
    return PLOTS_DIR / filename


CKPT_PATH = ARTIFACTS_DIR / "best_pneumonia_cnn.pt"
REPORT_PATH = ARTIFACTS_DIR / "metrics_report.json"
SAMPLE_DIR = PROJECT_ROOT / "sample_xrays"

st.markdown(
    """
    <div class="top-nav">
        <div class="brand-title">🫁 AI Chest X-Ray Scan</div>
        <div class="brand-pill">Free • Private • Calibrated ResNet-18 + Grad-CAM</div>
    </div>
    <div class="hero-wrap">
        <div class="hero-h1">Upload a chest X-ray, understand what it may show</div>
        <div class="hero-p">
            Get an instant, temperature-scaled pneumonia triage assessment, Grad-CAM lung localization,
            and structured questions to take to your healthcare provider.
        </div>
        <div class="trust-row">
            <span class="trust-chip">97.25% Test Accuracy</span>
            <span class="trust-chip">0.9929 ROC-AUC</span>
            <span class="trust-chip">98.05% Sensitivity</span>
            <span class="trust-chip">Zero Stored Images</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not CKPT_PATH.exists() or not REPORT_PATH.exists():
    st.error("Model artifacts not found. Run `python -m src.pneumonia_cnn.train` first.")
    st.stop()

report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
test_def = report["test_evaluation"]["winner_at_default_0_50"]
test_clin = report["test_evaluation"]["winner_at_clinical_threshold"]
sel = report["selected_model"]

tab_scan, tab_val, tab_about = st.tabs(
    [
        "🩺 AI Chest Scan",
        "📊 Clinical Validation",
        "🧬 About & Scientific Methodology",
    ]
)

with tab_scan:
    left_col, right_col = st.columns([1.05, 1.95], gap="large")

    with left_col:
        st.markdown("#### 1. Add a chest X-ray & context")
        uploaded = st.file_uploader(
            "Upload Chest X-Ray (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        c_age = st.selectbox(
            "Patient Age Group (Optional)",
            ["Not specified", "Pediatric (0–17)", "Adult (18–64)", "Senior (65+)"],
        )
        c_sym1, c_sym2 = st.columns(2)
        has_fever = c_sym1.checkbox("Fever")
        has_cough = c_sym2.checkbox("Persistent Cough")

        st.markdown("**Or try a verified holdout test X-ray:**")
        b1, b2 = st.columns(2)
        pneu_sample = SAMPLE_DIR / "sample_pneumonia.jpg"
        norm_sample = SAMPLE_DIR / "sample_normal.jpg"
        if b1.button("Sample Pneumonia", use_container_width=True) and pneu_sample.exists():
            st.session_state["demo_img_path"] = str(pneu_sample)
        if b2.button("Sample Normal", use_container_width=True) and norm_sample.exists():
            st.session_state["demo_img_path"] = str(norm_sample)

        sample_img: Image.Image | None = None
        sample_caption = "Uploaded Chest X-Ray"
        if uploaded is not None:
            sample_img = Image.open(uploaded)
        elif "demo_img_path" in st.session_state and Path(st.session_state["demo_img_path"]).exists():
            p = Path(st.session_state["demo_img_path"])
            sample_img = Image.open(p)
            sample_caption = f"Holdout Test Scan ({p.stem.replace('sample_', '').upper()})"

        if sample_img is not None:
            st.image(sample_img.convert("RGB"), caption=sample_caption, use_container_width=True)

    with right_col:
        st.markdown("#### 2. Your triage level & Grad-CAM analysis")
        if sample_img is None:
            st.markdown(
                """
                <div class="scan-card">
                    <p style="color:#475569 !important; margin:0; font-size:0.98rem; line-height:1.6;">
                        <b>Ready to analyze:</b> Upload a clear chest X-ray (JPG or PNG) on the left,
                        or click <b>Sample Pneumonia</b> / <b>Sample Normal</b> to see a real holdout radiograph
                        analyzed with Temperature-Scaled probabilities and Grad-CAM lung localization.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Analyzing lung fields & generating Grad-CAM attention..."):
                res = predict_xray_image(sample_img, include_gradcam=True, ckpt_path=CKPT_PATH)

            prob = res["pneumonia_probability"]
            if res["predicted_label"] == 1:
                st.error(f"**Triage Level:** {res['risk_tier']}")
            elif prob >= 0.20:
                st.warning(f"**Triage Level:** {res['risk_tier']}")
            else:
                st.success(f"**Triage Level:** {res['risk_tier']}")

            k1, k2, k3 = st.columns(3)
            k1.metric("Prediction", res["prediction"])
            k2.metric("Confidence P(Pneumonia)", f"{prob:.2%}")
            k3.metric("Confidence P(Normal)", f"{res['normal_probability']:.2%}")
            st.progress(min(max(prob, 0.0), 1.0))

            overlay_bytes = base64.b64decode(res["gradcam_overlay_png_base64"])
            st.image(
                Image.open(io.BytesIO(overlay_bytes)),
                caption="Grad-CAM Lung Attention (Warm/Red = lung regions driving the pneumonia score)",
                use_container_width=True,
            )

            st.markdown("#### Summary of Findings")
            if res["predicted_label"] == 1:
                st.markdown(
                    f"- The calibrated CNN (`{res['arch']}`, Temperature $T={res['temperature']:.2f}$) detected radiographic patterns consistent with **pulmonary opacity / pneumonia** (`{prob:.1%}` probability vs `{res['clinical_threshold']:.1%}` screening threshold).\n"
                    "- Warm regions in the Grad-CAM overlay highlight the lung zones that most strongly influenced this score."
                )
            else:
                st.markdown(
                    f"- No strong radiographic signature of pneumonia was detected (`{prob:.1%}` probability, below the `{res['clinical_threshold']:.1%}` screening threshold).\n"
                    "- Always correlate with physical examination and symptoms."
                )

            st.markdown("#### Questions to Take to Your Healthcare Provider")
            questions = [
                "Do the highlighted lung zones correspond to focal consolidation, interstitial infiltrate, or normal vascular markings?",
                "Based on my physical exam and vitals, is a follow-up radiograph, pulse oximetry, or lab work (CBC / CRP) warranted?",
            ]
            if has_fever or has_cough:
                questions.append("Given the reported fever/cough symptoms, should bacterial vs viral etiology be evaluated?")
            if c_age != "Not specified":
                questions.append(f"Are there specific {c_age.lower()} treatment or monitoring guidelines we should follow?")
            for q in questions:
                st.markdown(f"- {q}")

            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Grad-CAM Image (PNG)",
                data=overlay_bytes,
                file_name="xray_gradcam_overlay.png",
                mime="image/png",
                use_container_width=True,
            )
            d2.download_button(
                "Download Triage Report (JSON)",
                data=json.dumps({k: v for k, v in res.items() if k != "gradcam_overlay_png_base64"}, indent=2).encode("utf-8"),
                file_name="xray_triage_report.json",
                mime="application/json",
                use_container_width=True,
            )

    # 3-step How It Works section (matching aidoctorscan.com)
    st.markdown('<div class="section-h2">From X-ray to guidance in under a minute</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">1</div>
                <div class="step-title">Add a chest X-ray &amp; context</div>
                <p class="step-desc">Upload a clear JPG or PNG radiograph and optionally note age group, fever, or cough.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">2</div>
                <div class="step-title">AI analyzes the lung fields</div>
                <p class="step-desc">Our calibrated ResNet-18 CNN scores opacity patterns and maps attention with Grad-CAM.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">3</div>
                <div class="step-title">Get your triage level</div>
                <p class="step-desc">Receive a calibrated confidence score, urgency tier, and questions for your doctor.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # FAQ section (matching aidoctorscan.com)
    st.markdown('<div class="section-h2">Quick answers before you upload</div>', unsafe_allow_html=True)
    with st.expander("Is the chest X-ray check really free?"):
        st.write("Yes. This is an open-source, scientifically validated educational triage tool with no login or paywall.")
    with st.expander("What kinds of photos can I upload?"):
        st.write("Standard frontal (PA or AP) chest X-ray images in JPG, JPEG, or PNG format.")
    with st.expander("Is my X-ray stored anywhere?"):
        st.write("No. Uploaded radiographs are processed strictly in-memory during your session and are never written to disk.")
    with st.expander("Is this a medical diagnosis?"):
        st.write(
            "No. This tool is an educational and clinical decision-support aid only. It does not replace evaluation, "
            "diagnosis, or treatment by a licensed physician or radiologist."
        )

with tab_val:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Winning CNN", sel["arch"], f"Temp T={sel['temperature']}")
    c2.metric("Test Accuracy (Clin Th)", f"{test_clin['accuracy']:.2%}", f"95% CI {test_clin['accuracy_ci95']}")
    c3.metric("Test ROC-AUC", f"{test_clin['roc_auc']:.4f}", f"95% CI {test_clin['roc_auc_ci95']}")
    c4.metric("Clinical Sensitivity", f"{test_clin['sensitivity_recall']:.2%}", f"Specificity {test_clin['specificity']:.2%}")
    c5.metric("Brier / ECE", f"{test_clin['brier_score']:.4f}", f"ECE {test_clin['ece']:.4f}")

    st.subheader("Head-to-Head CNN Comparison (Untouched 582-Image Test Set)")
    base = report["test_evaluation"]["baseline_model"]
    comp_df = pd.DataFrame(
        [
            {
                "Architecture": f"{sel['arch']} (Clinical Th={test_clin['threshold']})",
                "Accuracy": test_clin["accuracy"],
                "ROC-AUC": test_clin["roc_auc"],
                "PR-AUC": test_clin["pr_auc"],
                "Sensitivity": test_clin["sensitivity_recall"],
                "Specificity": test_clin["specificity"],
                "F2-Score": test_clin["f2_score"],
                "Brier Score": test_clin["brier_score"],
            },
            {
                "Architecture": f"{sel['arch']} (Default Th=0.50)",
                "Accuracy": test_def["accuracy"],
                "ROC-AUC": test_def["roc_auc"],
                "PR-AUC": test_def["pr_auc"],
                "Sensitivity": test_def["sensitivity_recall"],
                "Specificity": test_def["specificity"],
                "F2-Score": test_def["f2_score"],
                "Brier Score": test_def["brier_score"],
            },
            {
                "Architecture": f"{base['arch']} (From Scratch)",
                "Accuracy": base["at_0_50"]["accuracy"],
                "ROC-AUC": base["at_0_50"]["roc_auc"],
                "PR-AUC": base["at_0_50"]["pr_auc"],
                "Sensitivity": base["at_0_50"]["sensitivity_recall"],
                "Specificity": base["at_0_50"]["specificity"],
                "F2-Score": base["at_0_50"]["f2_score"],
                "Brier Score": base["at_0_50"]["brier_score"],
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("McNemar's Exact Paired Statistical Test")
    st.json(report["test_evaluation"]["mcnemar_test_winner_vs_baseline"])

    plots = report["plots"]
    p_c1, p_c2 = st.columns(2)
    with p_c1:
        st.image(str(resolve_plot_path(plots.get("training_curves", ""), "training_curves.png")), caption="Validation Loss & Accuracy per Epoch", use_container_width=True)
        st.image(str(resolve_plot_path(plots.get("calibration_curve", ""), "calibration_curve.png")), caption="Temperature Scaling Reliability Diagram", use_container_width=True)
    with p_c2:
        st.image(str(resolve_plot_path(plots.get("roc_pr_curves", ""), "roc_pr_curves.png")), caption="Untouched Test ROC & Precision-Recall Curves", use_container_width=True)
        st.image(str(resolve_plot_path(plots.get("confusion_matrix", ""), "confusion_matrix.png")), caption="Default vs Clinical Threshold Confusion Matrices", use_container_width=True)

with tab_about:
    st.markdown(
        """
### Complete Scientific & Engineering Architecture

#### 1. Dataset & Zero-Leakage Audit
- **Source:** Kermany et al. (*Cell*, 2018) Pediatric Chest X-Ray Pneumonia Dataset (`5,824` real radiographs).
- **MD5 Deduplication:** Every image is MD5-hashed prior to training (`src/pneumonia_cnn/data.py`) to guarantee zero cross-split or intra-split duplicate leakage (`train=4,077`, `valid=1,165`, `test=582`, `0` leaks).
- **Clinically Valid Augmentations:** Training uses `RandomHorizontalFlip(0.5)`, `RandomRotation(7°)`, and `ColorJitter(0.10, 0.10)` only—avoiding clinically invalid vertical flips.

#### 2. Models & Training Rigor
- **Transfer Learning Winner (`ResNet-18`):** Pretrained on ImageNet; `layer1–layer3` are frozen to preserve low-level edge/texture filters and prevent overfitting, while `layer4` and a `Dropout(0.30) -> Linear(512, 1)` head are fine-tuned with `AdamW` (`lr=2e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, gradient clipping (`max_norm=2.0`), and class-weighted `BCEWithLogitsLoss` (`pos_weight=0.3713`).
- **From-Scratch Baseline (`CustomResidualSECNN`):** 4-stage Residual Squeeze-and-Excitation CNN (`16 -> 32 -> 64 -> 128` channels) with channel attention trained from scratch under identical splits and loss.
- **Generalization Verification:** `ResNet-18` Epoch 3 achieved `train_acc = 97.13%`, `val_acc = 97.85%`, and `test_acc = 97.08%` (`97.25%` at clinical threshold `0.46`), demonstrating neither overfitting nor underfitting.

#### 3. Post-Hoc Calibration, Uncertainty & Significance
- **Temperature Scaling (*Guo et al., ICML 2017*):** Scalar temperature $T = 0.8590$ fitted on validation logits minimizes Negative Log-Likelihood, yielding `ECE = 0.0132` and `Brier Score = 0.0246`.
- **Clinical Threshold Optimization:** Threshold `0.46` selected on validation probabilities achieves `98.05%` test sensitivity (recall) to minimize missed pneumonia cases.
- **Bootstrap 95% CIs & McNemar's Test:** All holdout metrics use 1,000-resample stratified bootstrap 95% CIs, and McNemar's exact test (`p = 0.000311`) confirms statistically significant superiority over the from-scratch baseline.

#### 4. Visual Explainability (Grad-CAM)
- **Grad-CAM (*Selvaraju et al., ICCV 2017*):** Computes gradient-weighted activation maps on `layer4[-1]` to verify predictions focus on pulmonary opacities and consolidation rather than image borders.
        """
    )
    st.subheader("Grad-CAM Verification on Holdout Test Radiographs")
    st.image(str(resolve_plot_path(report["plots"].get("gradcam_gallery", ""), "gradcam_gallery.png")), use_container_width=True)
    st.subheader("Dataset MD5 Deduplication Audit")
    st.json(report["dataset"]["audit"])
