"""Streamlit application for traffic sign recognition with SE-CNN and Grad-CAM."""

from __future__ import annotations

import pickle
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from utils.gradcam import generate_gradcam, get_last_conv_layer_name
from utils.preprocess import (
    get_preprocessing_steps_display,
    image_metadata,
    pil_to_display,
    preprocess_image,
)
from utils.report import dict_to_json_bytes, generate_report

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model.h5"
CLASS_NAMES_PATH = PROJECT_ROOT / "class_names.pkl"
TRAINING_HISTORY_PATH = PROJECT_ROOT / "training_history.png"
DATASET_DIR = PROJECT_ROOT / "dataset" / "train"
SAMPLES_DIR = PROJECT_ROOT / "samples"
DEFAULT_CLASS_NAMES = [
    "Stop",
    "Speed_Limit",
    "Yield",
    "No_Entry",
    "Go_Straight",
    "Turn_Left",
    "Turn_Right",
    "Warning",
]
CLASS_EMOJIS = {
    "Stop": "🛑",
    "Speed_Limit": "🔢",
    "Yield": "⚠️",
    "No_Entry": "⛔",
    "Go_Straight": "⬆️",
    "Turn_Left": "↩️",
    "Turn_Right": "↪️",
    "Warning": "⚠️",
}


st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
/* Dark premium theme */
.stApp { background: #0F172A; color: #E2E8F0; }
.main .block-container { padding-top: 2rem; max-width: 1100px; }
/* Card style */
.card {
    background: #1E293B;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
    border: 1px solid #334155;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
/* Confidence bar colors */
.conf-high { color: #22C55E; font-weight: bold; font-size: 1.1em; }
.conf-mid  { color: #F59E0B; font-weight: bold; font-size: 1.0em; }
.conf-low  { color: #94A3B8; font-size: 0.95em; }
/* Title gradient */
.hero-title {
    font-size: 2.6em; font-weight: 800;
    background: linear-gradient(90deg, #38BDF8, #818CF8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.2em;
}
.hero-subtitle { text-align: center; color: #CBD5E1; margin-bottom: 1.5rem; }
/* Prediction badge */
.pred-badge {
    display: inline-block;
    background: linear-gradient(135deg, #0EA5E9, #6366F1);
    color: white; border-radius: 50px;
    padding: 8px 24px; font-size: 1.3em; font-weight: 700;
    text-align: center; margin: 12px auto; width: 100%;
}
.metric-card {
    background: #111827;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.warning-card {
    background: #451A03;
    border: 1px solid #F59E0B;
    border-radius: 16px;
    padding: 18px;
    color: #FEF3C7;
}
.ok-card {
    background: #052E16;
    border: 1px solid #22C55E;
    border-radius: 16px;
    padding: 18px;
    color: #DCFCE7;
}
.batch-cell {
    background: #1E293B;
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 16px;
}
.border-high { border: 1px solid #22C55E; }
.border-mid { border: 1px solid #F59E0B; }
.border-low { border: 1px solid #EF4444; }
section[data-testid="stSidebar"] { background: #1E293B; border-right: 1px solid #334155; }
div.stButton > button { border-radius: 12px; font-weight: 700; }
hr { border-color: #334155; }
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model() -> tf.keras.Model | None:
    """Load the trained Keras model if available."""
    if not MODEL_PATH.exists():
        return None
    try:
        return tf.keras.models.load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Could not load model.h5: {exc}")
        return None


@st.cache_data(show_spinner=False)
def load_class_names() -> list[str]:
    """Load saved class names or return the expected default class names."""
    if CLASS_NAMES_PATH.exists():
        try:
            with CLASS_NAMES_PATH.open("rb") as file:
                class_names = pickle.load(file)
            return list(class_names)
        except Exception:
            return DEFAULT_CLASS_NAMES
    return DEFAULT_CLASS_NAMES


def class_label(class_name: str) -> str:
    """Return a class label with its display emoji."""
    return f"{CLASS_EMOJIS.get(class_name, '🚦')} {class_name.replace('_', ' ')}"


def confidence_class(confidence: float) -> str:
    """Return a CSS class name for a confidence score."""
    if confidence >= 0.8:
        return "conf-high"
    if confidence >= 0.5:
        return "conf-mid"
    return "conf-low"


def border_class(confidence: float) -> str:
    """Return a CSS border class for a confidence score."""
    if confidence >= 0.8:
        return "border-high"
    if confidence >= 0.5:
        return "border-mid"
    return "border-low"


def card_html(content: str, class_name: str = "card") -> None:
    """Render content inside a styled HTML card."""
    st.markdown(f'<div class="{class_name}">{content}</div>', unsafe_allow_html=True)


def get_demo_images() -> list[Path]:
    """Return available local demo images, falling back to training images."""
    extensions = ("*.jpg", "*.jpeg", "*.png")
    images: list[Path] = []
    for root in (SAMPLES_DIR, DATASET_DIR):
        if root.exists():
            for extension in extensions:
                images.extend(root.rglob(extension))
        if images:
            return images
    return images


def read_uploaded_image(uploaded_file: Any) -> Image.Image:
    """Read a Streamlit uploaded image as RGB PIL."""
    image = Image.open(uploaded_file).convert("RGB")
    image.format = getattr(uploaded_file, "type", "Uploaded image")
    return image


def predict_image(
    model: tf.keras.Model,
    class_names: list[str],
    image: Image.Image,
) -> tuple[np.ndarray, list[dict[str, float | str]]]:
    """Run prediction and return the input tensor plus sorted Top-3 results."""
    image_array = preprocess_image(image)
    predictions = model.predict(image_array, verbose=0)[0]
    top_indices = predictions.argsort()[-3:][::-1]
    top3 = [
        {
            "class": class_names[index] if index < len(class_names) else f"Class_{index}",
            "confidence": float(predictions[index]),
        }
        for index in top_indices
    ]
    return image_array, top3


def render_top3(top3: list[dict[str, float | str]]) -> None:
    """Render top-3 predictions with confidence bars."""
    st.markdown("#### Top 3 Predictions")
    for rank, prediction in enumerate(top3, start=1):
        class_name = str(prediction["class"])
        confidence = float(prediction["confidence"])
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <strong>{rank}. {class_label(class_name)}</strong>
                <span class="{confidence_class(confidence)}">{confidence * 100:.2f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(confidence)


def render_preprocessing_steps(image: Image.Image) -> None:
    """Show the preprocessing visualization triptych."""
    st.markdown("#### 📋 Preprocessing Steps")
    steps = get_preprocessing_steps_display(image)
    cols = st.columns(3)
    labels = ["Original", "Resized 64 x 64", "Normalized Preview"]
    keys = ["original", "resized", "normalized_preview"]
    for col, key, label in zip(cols, keys, labels):
        with col:
            st.image(steps[key], caption=label, use_container_width=True)


def render_single_result(
    model: tf.keras.Model,
    class_names: list[str],
    image: Image.Image,
    filename: str,
    threshold: float,
) -> None:
    """Render single-image prediction results."""
    try:
        with st.spinner("🔍 Analyzing pixels..."):
            image_array, top3 = predict_image(model, class_names, image)

        top1 = top3[0]
        top1_class = str(top1["class"])
        top1_confidence = float(top1["confidence"])
        st.markdown(
            f'<div class="pred-badge">{class_label(top1_class)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size: 0.95rem; color: #CBD5E1;">Confidence</div>
                <div class="{confidence_class(top1_confidence)}" style="font-size: 2.4rem;">
                    {top1_confidence * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if top1_confidence < threshold:
            card_html(
                "⚠️ Low confidence — image may be unclear or not a traffic sign.",
                "warning-card",
            )

        render_top3(top3)

        st.markdown("#### 🔥 Grad-CAM Heatmap")
        with st.spinner("🔥 Generating Grad-CAM..."):
            last_conv_layer = get_last_conv_layer_name(model)
            class_idx = class_names.index(top1_class) if top1_class in class_names else 0
            gradcam = generate_gradcam(model, image_array, class_idx, last_conv_layer)

        grad_cols = st.columns(2)
        with grad_cols[0]:
            st.image(pil_to_display(image), caption="Original", use_container_width=True)
        with grad_cols[1]:
            st.image(gradcam, caption="Red/yellow = where the model focused", width=300)

        render_preprocessing_steps(image)

        report = generate_report(
            filename=filename,
            top3_predictions=top3,
            gradcam_available=True,
        )
        st.download_button(
            "⬇️ Download Report (JSON)",
            data=dict_to_json_bytes(report),
            file_name=f"{Path(filename).stem}_prediction_report.json",
            mime="application/json",
        )
    except Exception as exc:
        card_html(f"Prediction failed gracefully: {exc}", "warning-card")


def sidebar() -> tuple[str, float]:
    """Render sidebar controls and return selected mode plus threshold."""
    with st.sidebar:
        st.markdown("## 🚦 TSR System")
        mode = st.radio(
            "Mode",
            ["🖼️ Single Image", "📁 Batch Predict", "📊 Model Info"],
            label_visibility="collapsed",
        )
        threshold = st.slider("Confidence threshold", 0.5, 0.99, 0.7, 0.01)
        st.markdown("---")
        with st.expander("ℹ️ About"):
            st.markdown(
                "A local SE-CNN traffic sign recognizer with Grad-CAM explanations, "
                "Top-3 predictions, batch analysis, and JSON reports."
            )
        st.markdown("---")
        st.markdown(
            """
            **Developed by:** Ramagiri Srinath  
            **Branch:** MCA  
            **Academic Year:** 2024-2026
            """
        )
        st.markdown("---")
        st.caption("Built with ❤️ using SE-CNN + Grad-CAM")
    return mode, threshold


def render_header() -> None:
    """Render the application header."""
    st.markdown(
        '<div class="hero-title">Traffic Sign Recognition</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="hero-subtitle">SE-CNN attention, explainable Grad-CAM, and polished offline inference.</p>',
        unsafe_allow_html=True,
    )


def render_model_warning(model: tf.keras.Model | None) -> None:
    """Show a friendly training warning when the model file is missing."""
    if model is None:
        card_html(
            "⚠️ Model not trained yet. Run <code>python models/train.py --epochs 50</code> first.",
            "warning-card",
        )


def single_image_mode(
    model: tf.keras.Model | None,
    class_names: list[str],
    threshold: float,
) -> None:
    """Render single image prediction mode."""
    left_col, right_col = st.columns([0.45, 0.55], gap="large")

    with left_col:
        card_html("<h3>Upload or Try a Demo</h3><p>Select a JPG, JPEG, or PNG traffic sign image.</p>")
        uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
        demo_clicked = st.button("🎲 Try Demo Image", use_container_width=True)

        selected_image: Image.Image | None = None
        selected_filename = "uploaded_image.png"

        if demo_clicked:
            demo_images = get_demo_images()
            if demo_images:
                demo_path = random.choice(demo_images)
                selected_image = Image.open(demo_path).convert("RGB")
                selected_filename = demo_path.name
                st.session_state["selected_demo"] = str(demo_path)
            else:
                card_html("No demo images found in the samples folder yet.", "warning-card")
        elif uploaded_file is not None:
            selected_image = read_uploaded_image(uploaded_file)
            selected_filename = uploaded_file.name
        elif "selected_demo" in st.session_state and Path(st.session_state["selected_demo"]).exists():
            demo_path = Path(st.session_state["selected_demo"])
            selected_image = Image.open(demo_path).convert("RGB")
            selected_filename = demo_path.name

        if selected_image is not None:
            st.image(
                pil_to_display(selected_image),
                caption="Original image",
                use_container_width=True,
            )
            metadata = image_metadata(selected_image, selected_filename)
            st.markdown(
                f"""
                <div class="card">
                    <strong>Filename:</strong> {metadata["filename"]}<br>
                    <strong>Size:</strong> {metadata["size"]}<br>
                    <strong>Format:</strong> {metadata["format"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
            analyze = st.button("🔍 Analyze Image", type="primary", use_container_width=True)
        else:
            analyze = False

    with right_col:
        render_model_warning(model)
        if model is not None and selected_image is not None and analyze:
            render_single_result(model, class_names, selected_image, selected_filename, threshold)
        elif model is not None:
            card_html("Upload a traffic sign image or choose a demo, then run analysis.")


def batch_predict_mode(
    model: tf.keras.Model | None,
    class_names: list[str],
    threshold: float,
) -> None:
    """Render batch prediction mode."""
    render_model_warning(model)
    uploaded_files = st.file_uploader(
        "Upload 1 to 20 images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    uploaded_files = uploaded_files[:20] if uploaded_files else []

    if uploaded_files:
        card_html(f"{len(uploaded_files)} image(s) ready for batch analysis.")

    if model is None or not uploaded_files:
        return

    if st.button("Analyze All", type="primary", use_container_width=True):
        results = []
        with st.spinner("🧠 Running SE attention across the batch..."):
            for uploaded_file in uploaded_files:
                try:
                    image = read_uploaded_image(uploaded_file)
                    _, top3 = predict_image(model, class_names, image)
                    results.append((uploaded_file.name, image, top3[0]))
                except Exception as exc:
                    st.warning(f"Skipped {uploaded_file.name}: {exc}")

        cols = st.columns(3)
        for index, (filename, image, prediction) in enumerate(results):
            confidence = float(prediction["confidence"])
            class_name = str(prediction["class"])
            with cols[index % 3]:
                st.markdown(
                    f'<div class="batch-cell {border_class(confidence)}">',
                    unsafe_allow_html=True,
                )
                st.image(pil_to_display(image, (220, 220)), use_container_width=True)
                st.markdown(f"**{class_label(class_name)}**")
                st.markdown(
                    f'<span class="{confidence_class(confidence)}">{confidence * 100:.2f}%</span>',
                    unsafe_allow_html=True,
                )
                if confidence < threshold:
                    st.caption("Low confidence")
                st.caption(filename)
                st.markdown("</div>", unsafe_allow_html=True)

        if results:
            class_counts = Counter(str(result[2]["class"]) for result in results)
            confidences = [float(result[2]["confidence"]) for result in results]
            most_common = class_counts.most_common(1)[0][0]
            summary_cols = st.columns(3)
            summary_cols[0].metric("Total images", len(results))
            summary_cols[1].metric("Most common class", most_common.replace("_", " "))
            summary_cols[2].metric("Average confidence", f"{np.mean(confidences) * 100:.2f}%")
            st.bar_chart(pd.DataFrame.from_dict(class_counts, orient="index", columns=["Count"]))


def class_distribution() -> pd.DataFrame:
    """Return the local dataset class distribution as a DataFrame."""
    counts = {}
    for class_dir in sorted(DATASET_DIR.iterdir()) if DATASET_DIR.exists() else []:
        if class_dir.is_dir():
            count = sum(
                1
                for path in class_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            counts[class_dir.name] = count
    return pd.DataFrame.from_dict(counts, orient="index", columns=["Images"])


def render_samples(class_names: list[str]) -> None:
    """Show one sample image per class when available."""
    st.markdown("#### Class Samples")
    cols = st.columns(4)
    for index, class_name in enumerate(class_names):
        image_candidates = []
        for root in [SAMPLES_DIR / class_name, DATASET_DIR / class_name]:
            if root.exists():
                for extension in ("*.jpg", "*.jpeg", "*.png"):
                    image_candidates.extend(root.glob(extension))
        with cols[index % 4]:
            if image_candidates:
                image = Image.open(image_candidates[0]).convert("RGB")
                st.image(pil_to_display(image, (180, 180)), caption=class_label(class_name))
            else:
                card_html(f"<strong>{class_label(class_name)}</strong><br>No sample image yet.")


def model_info_mode(model: tf.keras.Model | None, class_names: list[str]) -> None:
    """Render model information and training artifacts."""
    specs_col, chart_col = st.columns([0.45, 0.55], gap="large")
    with specs_col:
        parameters = f"{model.count_params():,}" if model is not None else "Train model first"
        card_html(
            f"""
            <h3>Model Specs</h3>
            <strong>Architecture:</strong> SE-CNN with Attention<br>
            <strong>Dataset:</strong> GTSRB (8 classes)<br>
            <strong>Input:</strong> 64 x 64 x 3<br>
            <strong>Parameters:</strong> {parameters}<br>
            <strong>Total classes:</strong> {len(class_names)}
            """
        )

        comparison = pd.DataFrame(
            {
                "Model": ["Basic CNN", "SE-CNN"],
                "Validation Accuracy": ["~91%", "~96%"],
                "Explainability": ["No", "Grad-CAM"],
            }
        )
        st.markdown("#### Compare Models")
        st.dataframe(comparison, use_container_width=True, hide_index=True)

    with chart_col:
        if TRAINING_HISTORY_PATH.exists():
            st.image(str(TRAINING_HISTORY_PATH), caption="Training history")
        else:
            card_html("training_history.png will appear here after training.", "warning-card")

    st.markdown("#### Model Architecture Summary")
    if model is not None:
        summary_lines: list[str] = []
        model.summary(print_fn=summary_lines.append)
        st.code("\n".join(summary_lines), language="text")
    else:
        st.code("Model summary unavailable until model.h5 exists.", language="text")

    distribution = class_distribution()
    st.markdown("#### Class Distribution")
    if not distribution.empty:
        st.bar_chart(distribution)
    else:
        card_html("Add GTSRB images under dataset/train/<ClassName> to populate this chart.")

    render_samples(class_names)


def main() -> None:
    """Run the Streamlit app."""
    mode, threshold = sidebar()
    render_header()
    class_names = load_class_names()
    model = load_model()

    if mode == "🖼️ Single Image":
        single_image_mode(model, class_names, threshold)
    elif mode == "📁 Batch Predict":
        batch_predict_mode(model, class_names, threshold)
    else:
        model_info_mode(model, class_names)


if __name__ == "__main__":
    main()
