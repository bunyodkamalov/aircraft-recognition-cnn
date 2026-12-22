"""
Aircraft Recognition – Streamlit web app (Team Pioneers, Pattern Recognition Phase 2)

Pick a sample satellite crop (or upload your own) and the app classifies the
aircraft as small, medium or large civil with one of two models trained in the
Kaggle notebook:
  * EfficientNetB0 (ImageNet transfer learning, fine-tuned)
  * Custom CNN (trained from scratch)

Run locally from the repository root:
    pip install -r app/requirements.txt
    streamlit run app/app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import keras
import tensorflow as tf
from PIL import Image

# ---------------------------------------------------------------------------
# Settings (must match the training notebook)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
FIGURES_DIR = REPO_ROOT / "figures"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

IMG_SIZE = 128
# Same order as CLASS_NAMES in the notebook: index 0, 1, 2 of the softmax output
CLASS_NAMES = ["small_civil", "medium_civil", "large_civil"]
CLASS_INFO = {
    "small_civil": ("Small civil aircraft", "e.g. light aircraft, business jets", "🛩️"),
    "medium_civil": ("Medium civil aircraft", "e.g. regional jets, narrow-body airliners", "✈️"),
    "large_civil": ("Large civil aircraft", "e.g. wide-body airliners", "🛫"),
}

MODELS = {
    "EfficientNetB0": {
        "file": "efficientnetb0.keras",
        "desc": "Transfer learning from ImageNet, fine-tuned · 83.5% test accuracy",
    },
    "Custom CNN": {
        "file": "custom_cnn.keras",
        "desc": "4-block CNN trained from scratch · 63.5% test accuracy",
    },
}

# Saved Kaggle run (real RarePlanes test set)
RESULTS = pd.DataFrame(
    {
        "Model": ["Custom CNN", "EfficientNetB0 (TL)", "EfficientNetB0 (synthetic only)"],
        "Test accuracy": ["63.5%", "83.5%", "65.1%"],
        "Macro-F1": [0.57, 0.77, 0.60],
        "Parameters (M)": [1.21, 4.05, 4.05],
    }
)

# ---------------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Aircraft Recognition CNN", page_icon="✈️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
      .block-container {max-width: 1150px; padding-top: 2rem; padding-bottom: 3rem;}
      [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}
      .hero {background: #2563eb;
             color: white; border-radius: 18px; padding: 2rem 2.2rem; margin-bottom: 1.4rem;}
      .hero h1 {color: white; font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0;}
      .hero p {color: #e0f2fe; font-size: 1.05rem; margin: 0;}
      .chips {margin-top: 1.1rem; display: flex; gap: .6rem; flex-wrap: wrap;}
      .chip {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
             border-radius: 999px; padding: .3rem .85rem; font-size: .9rem; color: white;}
      .step {font-weight: 700; font-size: 1.15rem; margin: .2rem 0 .6rem 0;}
      .step span {display: inline-block; background: #2563eb; color: white; border-radius: 50%;
                  width: 1.7rem; height: 1.7rem; text-align: center; line-height: 1.7rem;
                  margin-right: .5rem; font-size: .95rem;}
      .pred-label {font-size: 1.6rem; font-weight: 800; margin: 0;}
      .pred-sub {color: #64748b; margin: .1rem 0 .8rem 0;}
      .badge {display: inline-block; border-radius: 999px; padding: .25rem .8rem;
              font-weight: 600; font-size: .9rem; margin-bottom: .8rem;}
      .ok {background: #dcfce7; color: #166534;} .bad {background: #fee2e2; color: #991b1b;}
      .bar-row {margin: .55rem 0;}
      .bar-top {display: flex; justify-content: space-between; font-size: .95rem;}
      .bar-bg {background: #e2e8f0; border-radius: 8px; height: 12px; overflow: hidden;}
      .bar-fill {height: 12px; border-radius: 8px;}
      .footer {text-align: center; color: #64748b; font-size: .9rem; margin-top: 2.5rem;}
      .footer a {color: #2563eb; text-decoration: none;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model loading and prediction
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model(file_name: str):
    """Load a trained Keras model once and keep it in memory."""
    return keras.models.load_model(MODELS_DIR / file_name, compile=False)


def preprocess(image: Image.Image) -> np.ndarray:
    """Turn a PIL image into the input the models were trained on.

    Training used image_dataset_from_directory: RGB, bilinear resize to
    128x128, float pixels in the 0-255 range. No division by 255 here:
    the custom CNN has a Rescaling(1/255) layer inside the model and
    EfficientNetB0 normalizes its input internally.
    """
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    array = tf.image.resize(array, (IMG_SIZE, IMG_SIZE), method="bilinear").numpy()
    return np.expand_dims(array, axis=0)  # shape (1, 128, 128, 3)


def predict(model, image: Image.Image) -> np.ndarray:
    """Return the softmax probabilities for the three classes."""
    return model.predict(preprocess(image), verbose=0)[0]


def probability_bars(probs: np.ndarray, best: int) -> str:
    """HTML for one horizontal bar per class; the predicted class is highlighted."""
    rows = []
    for i, cls in enumerate(CLASS_NAMES):
        name, _, icon = CLASS_INFO[cls]
        color = "#2563eb" if i == best else "#94a3b8"
        pct = probs[i] * 100
        rows.append(
            f'<div class="bar-row"><div class="bar-top"><span>{icon} {name}</span>'
            f"<b>{pct:.1f}%</b></div>"
            f'<div class="bar-bg"><div class="bar-fill" style="width:{pct:.1f}%;'
            f'background:{color};"></div></div></div>'
        )
    return "".join(rows)


# ---------------------------------------------------------------------------
# State: which sample is selected, and a key to reset the uploader
# ---------------------------------------------------------------------------
samples = sorted(SAMPLES_DIR.glob("*.jpg"))
if "sample" not in st.session_state:
    st.session_state.sample = samples[0].name if samples else None
if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0


def choose_sample(name: str):
    st.session_state.sample = name
    st.session_state.upload_key += 1  # clears any uploaded file


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>✈️ Aircraft Recognition from Satellite Imagery</h1>
      <p>Pick a satellite image of an aircraft and a CNN tells you whether it is a
         small, medium or large civil aircraft.</p>
      <div class="chips">
        <span class="chip">🏆 83.5% test accuracy (EfficientNetB0)</span>
        <span class="chip">🛰️ RarePlanes dataset</span>
        <span class="chip">🧠 2 models: Custom CNN &amp; transfer learning</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_classify, tab_about = st.tabs(["🔍  Classify an image", "📊  How the models perform"])

# ---------------------------------------------------------------------------
# Tab 1: classify
# ---------------------------------------------------------------------------
with tab_classify:
    left, right = st.columns([1.05, 1], gap="large")

    # --- Steps 1 and 2: model and image --------------------------------------
    with left:
        st.markdown('<div class="step"><span>1</span>Choose a model</div>', unsafe_allow_html=True)
        model_name = st.radio("Model", list(MODELS.keys()), horizontal=True,
                              label_visibility="collapsed")
        st.caption(MODELS[model_name]["desc"])

        st.markdown('<div class="step"><span>2</span>Choose an image</div>', unsafe_allow_html=True)
        st.caption("Click a sample from the real test set …")
        per_row = 5
        for row_start in range(0, len(samples), per_row):
            cols = st.columns(per_row)
            for col, path in zip(cols, samples[row_start:row_start + per_row]):
                with col:
                    st.image(str(path), width="stretch")
                    selected = st.session_state.sample == path.name
                    st.button("✓" if selected else "Use",
                              key=f"btn_{path.name}",
                              type="primary" if selected else "secondary",
                              on_click=choose_sample, args=(path.name,),
                              width="stretch")

        uploaded = st.file_uploader("… or upload your own image (JPG or PNG)",
                                    type=["jpg", "jpeg", "png"],
                                    key=f"upload_{st.session_state.upload_key}")

    # Decide which image to classify: an upload wins over the selected sample
    image, true_label, image_name = None, None, ""
    if uploaded is not None:
        image, image_name = Image.open(uploaded), uploaded.name
    elif st.session_state.sample:
        image_name = st.session_state.sample
        image = Image.open(SAMPLES_DIR / image_name)
        # Sample file names start with the true class, e.g. large_civil_1.jpg
        true_label = next((c for c in CLASS_NAMES if image_name.startswith(c)), None)

    # --- Step 3: result -------------------------------------------------------
    with right:
        st.markdown('<div class="step"><span>3</span>Result</div>', unsafe_allow_html=True)
        with st.container(border=True):
            model_file = MODELS[model_name]["file"]
            if image is None:
                st.info("Choose a sample or upload an image to see a prediction.")
            elif not (MODELS_DIR / model_file).exists():
                st.error(f"Model file models/{model_file} is missing.")
            else:
                probs = predict(load_model(model_file), image)
                best = int(np.argmax(probs))
                name, example, icon = CLASS_INFO[CLASS_NAMES[best]]

                img_col, txt_col = st.columns([1, 1.4])
                with img_col:
                    st.image(image, caption=image_name, width="stretch")
                with txt_col:
                    st.markdown(f'<p class="pred-label">{icon} {name}</p>'
                                f'<p class="pred-sub">{example}<br>'
                                f"Confidence: <b>{probs[best] * 100:.1f}%</b></p>",
                                unsafe_allow_html=True)
                    if true_label:
                        if CLASS_NAMES[best] == true_label:
                            st.markdown('<span class="badge ok">✓ Correct</span>',
                                        unsafe_allow_html=True)
                        else:
                            st.markdown(f'<span class="badge bad">✗ Wrong · true class: '
                                        f"{CLASS_INFO[true_label][0]}</span>",
                                        unsafe_allow_html=True)

                st.markdown("**Probability for each class**")
                st.markdown(probability_bars(probs, best), unsafe_allow_html=True)
                st.caption(f"Model: {model_name}. Input resized to {IMG_SIZE}×{IMG_SIZE} px.")

        st.caption("💡 Works best on top-down satellite crops with one aircraft in the centre, "
                   "like the samples.")

# ---------------------------------------------------------------------------
# Tab 2: results and figures
# ---------------------------------------------------------------------------
with tab_about:
    summary = [
        ("EfficientNetB0 (transfer learning)", "83.5%", "macro-F1 0.77"),
        ("Custom CNN (from scratch)", "63.5%", "macro-F1 0.57"),
        ("Trained on synthetic only", "65.1%", "macro-F1 0.60"),
    ]
    for col, (label, acc, f1) in zip(st.columns(3), summary):
        with col:
            with st.container(border=True):
                st.metric(label, acc)
                st.caption(f"Test accuracy · {f1}")

    st.markdown("#### Results on the real RarePlanes test set")
    st.dataframe(RESULTS, hide_index=True, width="stretch")
    st.markdown(
        "- **Custom CNN:** 4 convolutional blocks (Conv–BN–ReLU ×2, max pooling), "
        "global average pooling, dropout and a dense softmax head.\n"
        "- **EfficientNetB0:** ImageNet weights, head trained with a frozen backbone, "
        "then the top 40 layers fine-tuned with a small learning rate.\n"
        "- **Synthetic only:** EfficientNetB0 trained on synthetic RarePlanes images "
        "and tested on real ones (the synthetic-to-real gap)."
    )

    figures = [
        ("efficientnetb0_confusion_matrix.png", "EfficientNetB0 – confusion matrix"),
        ("custom_cnn_confusion_matrix.png", "Custom CNN – confusion matrix"),
        ("efficientnetb0_curves.png", "EfficientNetB0 – accuracy and loss"),
        ("custom_cnn_curves.png", "Custom CNN – accuracy and loss"),
        ("roc_curves.png", "ROC curves"),
        ("error_analysis.png", "Misclassified examples (EfficientNetB0)"),
    ]
    st.markdown("#### Figures")
    cols = st.columns(2)
    for i, (file_name, caption) in enumerate(figures):
        path = FIGURES_DIR / file_name
        if path.exists():
            with cols[i % 2]:
                with st.container(border=True):
                    st.image(str(path), caption=caption, width="stretch")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer">Team Pioneers · Pattern Recognition Phase 2 · '
    '<a href="https://github.com/bunyodkamalov/aircraft-recognition-cnn">GitHub</a> · '
    '<a href="https://www.kaggle.com/code/bunyodkamalov1/aircraft-recognition-cnn-rareplanes">Kaggle notebook</a> · '
    '<a href="https://doi.org/10.5281/zenodo.25463969">DOI 10.5281/zenodo.25463969</a></div>',
    unsafe_allow_html=True,
)
