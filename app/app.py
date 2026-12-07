"""RetinaInsight - Transfer Learning for Explainable Diabetic Retinopathy Screening.

Interactive Streamlit research screening-support application.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure local Keras cache is set before TensorFlow loads
_LOCAL_KERAS_CACHE = PROJECT_ROOT / ".keras"
if _LOCAL_KERAS_CACHE.is_dir() and "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(_LOCAL_KERAS_CACHE)

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

from configs.training_config import config
from src.database.db_manager import DatabaseManager
from src.evaluation.compare_models import collect_model_benchmarks
from src.explainability.gradcam import explain_prediction, overlay_heatmap_on_image

# Page configuration
st.set_page_config(
    page_title="RetinaInsight | DR Screening Support",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color and severity mappings
SEVERITY_COLORS = {
    0: "#28a745",  # Green - No DR
    1: "#17a2b8",  # Cyan - Mild
    2: "#ffc107",  # Yellow - Moderate
    3: "#fd7e14",  # Orange - Severe
    4: "#dc3545",  # Red - Proliferative DR
}

CLINICAL_RECOMMENDATIONS = {
    0: "Routine annual screening recommended. No active retinopathy signs detected.",
    1: "Re-screen within 6–12 months. Mild microaneurysms may be present; blood glucose control advised.",
    2: "Referral to an ophthalmologist recommended within 3–6 months for complete dilated exam.",
    3: "Urgent referral to a retinal specialist recommended within 2–4 weeks. High risk of progression.",
    4: "Immediate referral to a vitreoretinal specialist. Neovascularization poses imminent risk of vision loss.",
}

ARCH_LABELS = {
    "mobilenetv2": "MobileNetV2 (Fast, Lightweight)",
    "efficientnetb0": "EfficientNetB0 (Compound Scaling)",
    "resnet50": "ResNet50 (Deep Residual Network)",
}


@st.cache_resource
def get_db_manager() -> DatabaseManager:
    """Cached singleton database manager."""
    return DatabaseManager()


def get_model_status(architecture: str) -> tuple[bool, str, Path | None]:
    """Check whether trained weights or checkpoints exist for a given architecture."""
    arch = architecture.strip().lower()
    final_path = config.SAVED_MODELS_DIR / f"{arch}_final.keras"
    if final_path.is_file():
        return True, "Trained (final weights)", final_path

    stage2_ckpt = config.CHECKPOINTS_DIR / f"{arch}_stage2_best.keras"
    if stage2_ckpt.is_file():
        return True, "Trained (stage 2 checkpoint)", stage2_ckpt

    stage1_ckpt = config.CHECKPOINTS_DIR / f"{arch}_stage1_best.keras"
    if stage1_ckpt.is_file():
        return True, "Trained (stage 1 checkpoint)", stage1_ckpt

    return False, "Not trained yet", None


@st.cache_resource
def load_screening_model(model_path_str: str) -> tf.keras.Model:
    """Load trained Keras model from verified path."""
    return tf.keras.models.load_model(model_path_str)


def render_header() -> None:
    st.markdown(
        """
        <div style="background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%); padding: 1.5rem; border-radius: 10px; color: white; margin-bottom: 1.5rem;">
            <h1 style="margin: 0; font-size: 2.2rem;">👁️ RetinaInsight</h1>
            <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
                Transfer Learning for Explainable Diabetic Retinopathy Screening Support (SIH26038)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, float]:
    st.sidebar.header("⚙️ Configuration")

    # Default selection to the first trained architecture if available
    supported = list(config.SUPPORTED_ARCHITECTURES)
    default_idx = 0
    for idx, arch in enumerate(supported):
        is_ready, _, _ = get_model_status(arch)
        if is_ready:
            default_idx = idx
            break

    architecture = st.sidebar.selectbox(
        "Model Architecture",
        options=supported,
        index=default_idx,
        format_func=lambda x: ARCH_LABELS.get(x, x),
    )

    is_ready, status_label, _ = get_model_status(architecture)
    if is_ready:
        st.sidebar.success(f"Status: {status_label}")
    else:
        st.sidebar.warning(f"Status: {status_label}")

    cam_alpha = st.sidebar.slider(
        "Grad-CAM Heatmap Intensity",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05,
        help="Adjust the transparency of the saliency overlay on the fundus photograph.",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📦 Model Availability")
    for arch in supported:
        ready, label, _ = get_model_status(arch)
        icon = "✅" if ready else "⏳"
        st.sidebar.markdown(f"- {icon} **{arch}**: {label}")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        ### ℹ️ Research Notice
        This tool is an **exploratory screening-support application** developed for academic research.
        It is **not** an FDA-cleared diagnostic medical device. All outputs require clinical adjudication by a licensed ophthalmologist.
        """
    )
    return architecture, cam_alpha


def run_screening_tab(architecture: str, cam_alpha: float) -> None:
    st.subheader("🔬 Fundus Image Screening & Explainable AI")

    is_ready, status_label, model_path = get_model_status(architecture)
    if not is_ready or model_path is None:
        st.warning(
            f"**{architecture.upper()}** has not been trained yet (`{status_label}`). "
            "Untrained weights cannot produce meaningful screening predictions or Grad-CAM explanations."
        )
        st.info("Run the training pipeline in your PowerShell terminal to train and evaluate this architecture:")
        st.code(f"python -m src.training.train --architecture {architecture}", language="powershell")
        st.markdown("Or select a trained architecture (marked with ✅) in the **Configuration** sidebar.")
        return

    col_input, _ = st.columns([2, 1])

    with col_input:
        input_mode = st.radio(
            "Select Image Source:",
            options=["Upload Image File", "Select Labeled Test Sample"],
            horizontal=True,
        )

        selected_image_path: Path | None = None

        if input_mode == "Upload Image File":
            uploaded_file = st.file_uploader(
                "Upload a retinal fundus photograph (PNG, JPG, JPEG):",
                type=["png", "jpg", "jpeg"],
            )
            if uploaded_file is not None:
                temp_upload_dir = config.PREDICTIONS_DIR / "uploads"
                temp_upload_dir.mkdir(parents=True, exist_ok=True)
                temp_path = temp_upload_dir / uploaded_file.name
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                selected_image_path = temp_path
        else:
            test_meta_path = config.TEST_METADATA_PATH
            if test_meta_path.is_file():
                test_df = pd.read_csv(test_meta_path)
                sample_options = {}
                for _, row in test_df.head(20).iterrows():
                    label = f"ID: {row['image_id']} — Actual: Grade {row['diagnosis']} ({row['diagnosis_name']})"
                    sample_options[label] = Path(row["image_path"])

                selected_label = st.selectbox("Choose a validated test image:", options=list(sample_options.keys()))
                if selected_label:
                    selected_image_path = sample_options[selected_label]

    if selected_image_path is None or not selected_image_path.is_file():
        st.info("👈 Please upload a fundus photograph or choose a sample to begin screening.")
        return

    # Deduplicate inference & SQLite logging across slider-triggered reruns
    file_stat = selected_image_path.stat()
    cache_key = f"{architecture}|{selected_image_path}|{file_stat.st_size}|{file_stat.st_mtime_ns}"

    force_rerun = st.button("🔄 Re-run Screening & Log New Entry")

    if force_rerun or st.session_state.get("last_screening_key") != cache_key:
        with st.spinner(f"Running {architecture.upper()} inference and computing Grad-CAM saliency..."):
            model = load_screening_model(str(model_path))
            start_time = time.perf_counter()
            explanation = explain_prediction(
                model=model,
                image_path=selected_image_path,
                architecture=architecture,
                alpha=cam_alpha,
            )
            duration_ms = round((time.perf_counter() - start_time) * 1000.0, 1)

        overlay_filename = f"pred_{selected_image_path.stem}_{architecture}_{int(time.time())}.png"
        overlay_path = config.PREDICTIONS_DIR / overlay_filename
        Image.fromarray(explanation["overlay_image"]).save(overlay_path)

        db = get_db_manager()
        db.log_prediction(
            image_name=selected_image_path.name,
            image_path=str(selected_image_path),
            model_name=architecture,
            predicted_grade=explanation["predicted_grade"],
            predicted_severity=explanation["predicted_name"],
            confidence=explanation["confidence"],
            probabilities=explanation["probabilities"],
            overlay_path=str(overlay_path),
            execution_time_ms=duration_ms,
        )

        st.session_state["last_screening_key"] = cache_key
        st.session_state["last_screening_result"] = {
            "explanation": explanation,
            "duration_ms": duration_ms,
        }

    cached = st.session_state["last_screening_result"]
    explanation = cached["explanation"]
    duration_ms = cached["duration_ms"]

    # Re-blend overlay interactively if slider changes without re-running model or duplicating DB log
    dynamic_overlay = overlay_heatmap_on_image(
        original_image=explanation["original_resized"],
        heatmap=explanation["heatmap"],
        alpha=cam_alpha,
    )

    st.markdown("---")
    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        st.markdown("#### 📷 Fundus Photograph Input")
        st.image(explanation["original_resized"], caption="Original Image (224×224 RGB)", width="stretch")

    with res_col2:
        st.markdown("#### 🔍 Grad-CAM Visual Explanation")
        st.image(
            dynamic_overlay,
            caption=f"Grad-CAM Heatmap ({architecture.upper()} Saliency, α={cam_alpha:.2f})",
            width="stretch",
        )

    grade = explanation["predicted_grade"]
    severity_name = explanation["predicted_name"]
    color = SEVERITY_COLORS.get(grade, "#333333")

    st.markdown(
        f"""
        <div style="background-color: {color}20; border-left: 6px solid {color}; padding: 1.2rem; border-radius: 6px; margin: 1.5rem 0;">
            <h3 style="margin: 0; color: {color};">Screening Result: Grade {grade} — {severity_name}</h3>
            <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem;">
                <b>Confidence:</b> {explanation['confidence'] * 100:.2f}% | <b>Inference Latency:</b> {duration_ms} ms | <b>Model:</b> {architecture.upper()} ({status_label})
            </p>
            <p style="margin: 0.5rem 0 0 0; font-style: italic;">
                <b>Clinical Protocol Suggestion:</b> {CLINICAL_RECOMMENDATIONS.get(grade, '')}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 📊 Predicted Class Probability Distribution")
    probs_df = pd.DataFrame({
        "Grade": [f"Grade {i}: {config.CLASS_NAMES[i]}" for i in range(5)],
        "Probability": explanation["probabilities"],
    })

    chart = (
        alt.Chart(probs_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Grade:N", sort=None, title="Diabetic Retinopathy Severity Grade"),
            y=alt.Y("Probability:Q", title="Predicted Probability", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Grade:N", legend=None),
            tooltip=["Grade", alt.Tooltip("Probability:Q", format=".2%")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")


def run_history_tab() -> None:
    st.subheader("📋 Screening Inference History")
    db = get_db_manager()
    df = db.get_recent_predictions(limit=100)

    if df.empty:
        st.info("No predictions recorded yet. Run a screening to log inference history.")
        return

    st.dataframe(
        df[["prediction_uid", "timestamp", "image_name", "model_name", "predicted_grade", "predicted_severity", "confidence", "execution_time_ms"]],
        width="stretch",
    )

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download History as CSV",
        data=csv_data,
        file_name="retinainsight_prediction_history.csv",
        mime="text/csv",
    )


def run_analytics_tab() -> None:
    st.subheader("📈 Screening Analytics & Model Usage Dashboard")
    db = get_db_manager()
    summary = db.get_analytics_summary()

    total = summary["total_predictions"]
    if total == 0:
        st.info("No screening analytics recorded yet. Perform image screenings to populate the dashboard.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Screenings Completed", total)
    m2.metric("Mean Prediction Confidence", f"{summary['avg_confidence'] * 100:.1f}%")

    high_risk_count = summary["grade_counts"].get("Severe", 0) + summary["grade_counts"].get("Proliferative DR", 0)
    high_risk_pct = (high_risk_count / total) * 100 if total > 0 else 0
    m3.metric("High-Risk Cases (Grade 3/4)", f"{high_risk_pct:.1f}%")

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("##### Diagnosis Severity Breakdown")
        grade_df = pd.DataFrame(
            list(summary["grade_counts"].items()),
            columns=["Severity", "Count"],
        )
        chart_grades = (
            alt.Chart(grade_df)
            .mark_bar()
            .encode(
                x=alt.X("Severity:N", sort=None),
                y=alt.Y("Count:Q"),
                color=alt.Color("Severity:N", legend=None),
            )
            .properties(height=260)
        )
        st.altair_chart(chart_grades, width="stretch")

    with col_chart2:
        st.markdown("##### Model Architecture Utilization")
        model_df = pd.DataFrame(
            list(summary["model_usage"].items()),
            columns=["Architecture", "Inferences"],
        )
        chart_models = (
            alt.Chart(model_df)
            .mark_bar(color="#1f77b4")
            .encode(
                x=alt.X("Architecture:N"),
                y=alt.Y("Inferences:Q"),
            )
            .properties(height=260)
        )
        st.altair_chart(chart_models, width="stretch")


def run_benchmark_tab() -> None:
    st.subheader("📊 Transfer Learning Model Comparison")

    st.markdown(
        """
        All three transfer learning architectures (**EfficientNetB0**, **ResNet50**, and **MobileNetV2**) are evaluated
        on the stratified validation split ($N = 540$) using clinical and classification metrics.
        """
    )

    # Show status across all 3 supported architectures
    status_rows = []
    missing_archs = []
    for arch in config.SUPPORTED_ARCHITECTURES:
        is_ready, weight_status, _ = get_model_status(arch)
        val_file = config.REPORTS_DIR / f"{arch}_validation_metrics.json"
        test_file = config.REPORTS_DIR / f"{arch}_test_metrics.json"
        if not val_file.is_file():
            missing_archs.append(arch)
        status_rows.append({
            "Architecture": arch,
            "Weights Status": weight_status if is_ready else "Not trained yet",
            "Validation Evaluation": "Evaluated" if val_file.is_file() else "Pending",
            "Test Evaluation": "Evaluated" if test_file.is_file() else "Pending",
        })

    st.markdown("##### Architecture Readiness")
    st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

    if missing_archs:
        st.info(
            "Some architectures have not been trained and evaluated yet: "
            + ", ".join(f"`{a}`" for a in missing_archs)
            + ". Run the commands below to populate their benchmarks:"
        )
        cmds = "\n".join(f"python -m src.training.train --architecture {a}" for a in missing_archs)
        st.code(cmds + "\npython -m src.evaluation.compare_models", language="powershell")

    comp_df = collect_model_benchmarks(reports_dir=config.REPORTS_DIR, split="validation")

    if not comp_df.empty:
        st.markdown("##### Validation Performance Metrics")
        st.dataframe(comp_df, width="stretch", hide_index=True)

        # Multi-metric comparison charts
        melted = comp_df.melt(
            id_vars=["architecture"],
            value_vars=["quadratic_weighted_kappa", "macro_f1", "accuracy", "roc_auc_macro"],
            var_name="Metric",
            value_name="Score",
        )
        chart_comp = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("Metric:N", title="Evaluation Metric"),
                y=alt.Y("Score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("architecture:N", title="Architecture"),
                xOffset="architecture:N",
                tooltip=["architecture", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart_comp, width="stretch")

        # Per-class metric inspection
        evaluated_archs = comp_df["architecture"].tolist()
        selected_detail_arch = st.selectbox(
            "Inspect Per-Class Validation Breakdown:",
            options=evaluated_archs,
        )
        detail_file = config.REPORTS_DIR / f"{selected_detail_arch}_validation_metrics.json"
        if detail_file.is_file():
            with open(detail_file, "r", encoding="utf-8") as f:
                detail_data = json.load(f)
            per_class_rows = [
                {"Diagnosis": name, **vals}
                for name, vals in detail_data.get("per_class", {}).items()
            ]
            if per_class_rows:
                st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)
    else:
        st.info("No saved model evaluation benchmarks found yet under `outputs/reports/`.")

    # Show saved training curves & confusion matrices for validation
    figures_dir = config.FIGURES_DIR
    cm_images = sorted(figures_dir.glob("*_validation_confusion_matrix.png"))
    curve_images = sorted(figures_dir.glob("*_training_curves.png"))

    if curve_images:
        st.markdown("##### Training & Validation Learning Curves")
        cols = st.columns(len(curve_images))
        for col, img_path in zip(cols, curve_images):
            col.image(str(img_path), caption=img_path.name, width="stretch")

    if cm_images:
        st.markdown("##### Validation Confusion Matrices")
        cols = st.columns(len(cm_images))
        for col, img_path in zip(cols, cm_images):
            col.image(str(img_path), caption=img_path.name, width="stretch")

    # Separate section for untouched test split results
    test_df = collect_model_benchmarks(reports_dir=config.REPORTS_DIR, split="test")
    if not test_df.empty:
        st.markdown("---")
        st.markdown("##### Final Untouched Test Split Evaluation")
        st.dataframe(test_df, width="stretch", hide_index=True)
        test_cms = sorted(figures_dir.glob("*_test_confusion_matrix.png"))
        if test_cms:
            cols = st.columns(len(test_cms))
            for col, img_path in zip(cols, test_cms):
                col.image(str(img_path), caption=img_path.name, width="stretch")


def run_ethics_tab() -> None:
    st.subheader("⚖️ Scientific Rigor, Ethical Considerations & Clinical Limitations")
    st.markdown(
        """
        ### 1. Research Scope and Regulatory Status
        - **RetinaInsight** is an experimental academic prototype engineered to explore transfer learning and Explainable AI (Grad-CAM) on retinal photography.
        - It is **not clinically certified** or validated for independent diagnostic deployment.
        - **Never base medical treatment, surgical intervention, or medication changes** on the outputs of this software without formal assessment by a board-certified ophthalmologist or optometrist.

        ### 2. Dataset Specifics and Generalization Bounds
        - Models are trained on the **APTOS 2019 Blindness Detection** dataset (rural India fundus photographs).
        - Variations in retinal cameras (Topcon, Zeiss, Canon), pupil dilation states, lighting artifacts, and patient demographics can impact generalization performance on independent clinical populations.
        - External validation across diverse clinical cohorts (e.g., Messidor-2, EyePACS) is required before drawing real-world conclusions.

        ### 3. Explainability Interpretability Caveat
        - Grad-CAM highlights convolutional feature map activations that correlate mathematically with the classification decision.
        - Saliency heatmaps indicate **influential pixel regions**, but do not constitute medical evidence or prove biological causality.
        """
    )


def main() -> None:
    render_header()
    arch, cam_alpha = render_sidebar()

    tabs = st.tabs([
        "🔬 Screening & Grad-CAM",
        "📋 Screening History",
        "📈 Analytics Dashboard",
        "📊 Model Comparison",
        "⚖️ Ethics & Limitations",
    ])

    with tabs[0]:
        run_screening_tab(architecture=arch, cam_alpha=cam_alpha)
    with tabs[1]:
        run_history_tab()
    with tabs[2]:
        run_analytics_tab()
    with tabs[3]:
        run_benchmark_tab()
    with tabs[4]:
        run_ethics_tab()


if __name__ == "__main__":
    main()
