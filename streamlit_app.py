"""
Plant Leaf Disease Classification — Streamlit app (card-free hosting)
Model: MobileNetV2 + SE attention + GAP/GMP, 7 classes, v3 fine-tuned
  Test accuracy 82.47%, Macro F1 82.22%, disease sensitivity 98.15%
Deploy: Streamlit Community Cloud (free, no card needed) from GitHub.


Repo layout (root of the new GitHub repo):
  streamlit_app.py
  requirements.txt
  models/mobilenetv2_phase2_finetuned.keras   <- download from Drive:
     MyDrive/Plant_Disease_Research/mobilenetv2_phase2_finetuned.keras

The model file is too large for GitHub's web upload (25 MB limit), so
it is NOT committed to the repo. If it is missing at startup, the app
downloads it from Google Drive (link-shared file, see DRIVE_FILE_ID).


IMPORTANT — preprocessing: the saved .keras model already contains
MobileNetV2 preprocess_input inside it (see notebook Cell 8), so this
app feeds RAW 0-255 RGB pixels. Do NOT apply preprocess_input again.
Augmentation layers inside the model are inactive at inference time.
"""
import os
import time


import numpy as np
from PIL import Image
import streamlit as st


CLASS_NAMES = [
    "Bacteria",
    "Fungi",
    "Healthy",
    "Nematode",
    "Pest",
    "Phytopthora",  # folder spelling; the paper writes "Phytophthora"
    "Virus",
]


# Friendly display names + what each class means (paper wording)
CLASS_INFO = {
    "Bacteria": "Bacterial leaf disease",
    "Fungi": "Fungal leaf disease",
    "Healthy": "Healthy leaf — no disease found",
    "Nematode": "Nematode damage",
    "Pest": "Pest damage",
    "Phytopthora": "Phytophthora disease",
    "Virus": "Viral leaf disease",
}


MODEL_CANDIDATES = [
    "models/mobilenetv2_phase2_finetuned.keras",
    "mobilenetv2_phase2_finetuned.keras",
    "models/mobilenetv2_finetuned.keras",
]


# Google Drive file ID of mobilenetv2_phase2_finetuned.keras
# (link-shared: Anyone with the link can view).
DRIVE_FILE_ID = "1wvmAt7YUBkkvjms0mBkZRXsOpM7Tn173"


def find_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def ensure_model():
    """Return a local model path, downloading it from Drive if needed."""
    path = find_model()
    if path:
        return path
    target = "models/mobilenetv2_phase2_finetuned.keras"
    os.makedirs("models", exist_ok=True)
    import gdown

    gdown.download(id=DRIVE_FILE_ID, output=target, quiet=False)
    return target if os.path.exists(target) else None


@st.cache_resource
def load_model():
    path = ensure_model()
    if not path:
        return None, None
    import tensorflow as tf
    model = tf.keras.models.load_model(path)
    return model, path


def predict(model, image: Image.Image):
    # Raw 0-255 RGB, 224x224 — preprocessing is inside the saved model.
    image = image.convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
    t0 = time.time()
    probs = model.predict(arr, verbose=0)[0].astype(float)
    inference_ms = (time.time() - t0) * 1000
    probs = probs / probs.sum()
    order = np.argsort(probs)[::-1]
    top3 = [(CLASS_NAMES[int(i)], float(probs[int(i)])) for i in order[:3]]
    return top3, inference_ms


st.set_page_config(
    page_title="Plant Leaf Disease Classification",
    page_icon="🌿",
    layout="centered",
)


st.title("🌿 Plant Leaf Disease Classification")
st.write(
    "Upload a photo of a plant leaf. The trained MobileNetV2 model "
    "will identify the disease — or tell you the leaf is **Healthy**."
)


model, model_path = load_model()
if model is None:
    st.error(
        "Model file not found. Please add "
        "`models/mobilenetv2_phase2_finetuned.keras` to the repo."
    )
    st.stop()


uploaded = st.file_uploader(
    "Choose a leaf image", type=["jpg", "jpeg", "png"]
)


if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    if st.button("Check Disease", type="primary", use_container_width=True):
        with st.spinner("Checking..."):
            top3, inference_ms = predict(model, image)
        best_name, best_conf = top3[0]
        if best_name == "Healthy":
            st.success(f"## Healthy ✓ — {best_conf * 100:.1f}%")
        else:
            st.error(f"## {best_name} — {best_conf * 100:.1f}%")
        st.write(
            f"**What it means:** {CLASS_INFO[best_name]} &nbsp;|&nbsp; "
            f"**Inference:** {inference_ms:.0f} ms"
        )
        st.subheader("Top 3 predictions")
        for name, conf in top3:
            st.write(f"{name}: {conf * 100:.1f}%")
            st.progress(min(max(conf, 0.0), 1.0))


st.caption(
    "Daniyal Saeed, Tajamul Shahzad, Abdul Manan Kaleem · "
    "Faculty of Computing, Riphah International University, Islamabad"
)


with st.expander("About the model — from the research paper"):
    st.write(
        "MobileNetV2 (ImageNet pretrained) + squeeze-and-excitation attention "
        "(reduction 16) + GAP/GMP fusion + Dropout 0.4 + Dense 256 + Dropout 0.3. "
        "Two-phase fine-tuning: Phase 1 — head only, 15 epochs, LR 1e-3; "
        "Phase 2 — top 40 layers, 20 epochs, LR 1e-4; label smoothing 0.05; "
        "class weights disabled. Input 224 × 224, batch 32, seed 42."
    )
    st.write(
        "**Dataset:** 3,076 images, 7 classes — Bacteria 569, Fungi 748, "
        "Healthy 201, Nematode 68, Pest 611, Phytopthora 347, Virus 532. "
        "Split 70/15/15: train 2,153 / validation 461 / test 462."
    )
    st.write(
        "**Test results (MobileNetV2 v3):** 82.47% accuracy (381 / 462), "
        "macro F1 82.22%, disease sensitivity 98.15% (only 8 of 432 diseased "
        "leaves predicted Healthy). EfficientNetB0 on the same setup also "
        "reached 82.47% test accuracy with macro F1 83.99%."
    )
    st.write(
        "**Ablation (MobileNetV2):** label smoothing matters most "
        "(without it: 79.44%); SE attention helps (+1.08%); GAP alone "
        "beat GAP+GMP (83.55% vs 82.47%); augmentation helps (+0.65%)."
    )
    st.write("**Classes:** " + ", ".join(CLASS_NAMES))
