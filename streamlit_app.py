"""
Plant Leaf Disease Classification — Streamlit app (card-free hosting)
Model: MobileNetV2 + SE attention + GAP/GMP, 7 classes, v3 fine-tuned
  Test accuracy 82.47%, Macro F1 82.22%, disease sensitivity 98.15%
Deploy: Streamlit Community Cloud (free, no card needed) from GitHub.

Repo layout (root of the new GitHub repo):
  streamlit_app.py
  requirements.txt
  models/  (created automatically at startup if missing)

Model download (Option B, 2026-12-09): the 31.8 MB .keras file is too big
for GitHub web upload (25 MB limit), so it is NOT stored in the repo.
Instead the app downloads it at startup from Google Drive
(file ID 1wvmAt7YUBkkvjms0mBkZRXsOpM7Tn173, sharing "Anyone with
the link") using gdown, and caches it in models/ on the Streamlit server.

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

# HEIC support (iPhone photos): pillow-heif registers a HEIF opener so
# Image.open() can read .heic / .heif files just like JPEG/PNG.
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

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

# Confidence bands. The model only knows 7 leaf classes, so without
# these checks it would happily label any photo (a chair, a wall, a
# hand) as one of them. A real leaf that looks different from the
# training photos can also score low, so low scores get a warning
# instead of a confident label:
#   below 0.50 -> probably not a leaf: no diagnosis, ask for a new photo
#   0.50-0.70  -> show the best guess, but warn it may be wrong
#   0.70+      -> normal confident diagnosis
CONFIDENCE_THRESHOLD = 0.70
LOW_CONFIDENCE = 0.50

MODEL_CANDIDATES = [
    "models/mobilenetv2_phase2_finetuned.keras",
    "mobilenetv2_phase2_finetuned.keras",
    "models/mobilenetv2_finetuned.keras",
]

# Google Drive file ID for mobilenetv2_phase2_finetuned.keras
# (MyDrive/Plant_Disease_Research, sharing "Anyone with the link").
DRIVE_FILE_ID = "1wvmAt7YUBkkvjms0mBkZRXsOpM7Tn173"
DRIVE_MODEL_PATH = "models/mobilenetv2_phase2_finetuned.keras"


def ensure_model():
    """Download the model from Google Drive on first startup if needed."""
    path = find_model()
    if path:
        return path
    os.makedirs("models", exist_ok=True)
    import gdown

    url = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
    gdown.download(url, DRIVE_MODEL_PATH, quiet=False)
    return DRIVE_MODEL_PATH if os.path.exists(DRIVE_MODEL_PATH) else None


def find_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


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
    "Upload a photo of a plant leaf, or take one with your camera. "
    "The trained MobileNetV2 model will identify the disease — or tell "
    "you the leaf is **Healthy**. JPG, PNG and iPhone HEIC photos work."
)
st.info(
    "Please upload a clear photo of a leaf only. The model knows just 7 "
    "leaf classes, so a photo of anything else (a chair, a wall, a hand) "
    "can still get a wrong label."
)

model, model_path = load_model()
if model is None:
    st.error(
        "Model file not found and could not be downloaded from Google Drive. "
        "Please check the Drive link sharing is 'Anyone with the link'."
    )
    st.stop()

uploaded = None
image = None

input_method = st.radio(
    "How do you want to provide the leaf photo?",
    ["Upload Image", "Take Photo (Camera)"],
    horizontal=True,
)

if input_method == "Upload Image":
    uploaded = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png", "heic", "heif"],
        help="JPG, JPEG, PNG and iPhone HEIC photos are supported.",
    )
else:
    uploaded = st.camera_input(
        "Take a photo of the leaf",
        help="Allow camera access, then take a photo of the leaf.",
    )

if uploaded is not None:
    try:
        image = Image.open(uploaded)
    except Exception:
        st.error(
            "This image could not be read. Please try a JPG, PNG or "
            "HEIC photo of a leaf."
        )
        image = None
if image is not None:
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    if st.button("Check Disease", type="primary", use_container_width=True):
        with st.spinner("Checking..."):
            top3, inference_ms = predict(model, image)
        best_name, best_conf = top3[0]
        if best_conf < LOW_CONFIDENCE:
            st.warning(
                f"## Not sure this is a leaf ({best_conf * 100:.1f}%)"
            )
            st.write(
                "The model's confidence is very low, so this photo probably "
                "does not show a leaf clearly. Please upload a clear, "
                "close-up photo of a single leaf and try again."
            )
        else:
            if best_conf < CONFIDENCE_THRESHOLD:
                st.warning(
                    f"Low confidence ({best_conf * 100:.1f}%) — this "
                    "prediction may be wrong. This leaf looks different "
                    "from the photos the model was trained on."
                )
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
