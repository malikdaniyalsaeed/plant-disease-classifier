# Plant Disease — Streamlit Deploy (card-free)

Model: MobileNetV2 + SE + GAP/GMP, v3 fine-tuned
Test: 82.47% accuracy, Macro F1 82.22%, sensitivity 98.15%
Paper: IEEE, 5 pages — `workspace/your_files/plant-disease-revised-paper/plant-disease-revised-paper.docx`

## Files in this folder
- `streamlit_app.py` — the Streamlit app (upload to repo root)
- `requirements.txt` — Streamlit Cloud installs from this file
- `models/` — put `mobilenetv2_phase2_finetuned.keras` here
  (download it from Google Drive: `MyDrive/Plant_Disease_Research/mobilenetv2_phase2_finetuned.keras`,
  about 31.8 MB — do NOT commit any other model file)

## Deploy — step by step (Roman Urdu)

### Step 1 — GitHub repo banao
1. GitHub kholo, **New repository** dabao.
2. Name: `plant-disease-classifier`
3. Public rakho, **Create repository** dabao.

### Step 2 — Model file Drive se download karo
1. Google Drive kholo → `MyDrive / Plant_Disease_Research`
2. `mobilenetv2_phase2_finetuned.keras` par right-click → **Download**.
3. File ~31.8 MB hai — GitHub website se upload nahi hogi (25 MB limit),
   is liye **Step 3 me git se upload karni hai**.

### Step 3 — Files GitHub par upload karo (git se)
Apne computer par, us folder me jahan ye files hain:
```
git init
git add streamlit_app.py requirements.txt models/mobilenetv2_phase2_finetuned.keras
git commit -m "Add Plant Disease Streamlit app"
git branch -M main
git remote add origin https://github.com/<tumhara-username>/plant-disease-classifier.git
git push -u origin main
```
Agar git nahi hai to GitHub Desktop use karo — us me 31 MB file araam se upload ho jati hai.

### Step 4 — Streamlit Cloud par deploy karo
1. https://share.streamlit.io kholo → **Sign in with GitHub**.
2. **Create app** dabao.
3. Repository: `<tumhara-username>/plant-disease-classifier`
4. Branch: `main`, Main file path: `streamlit_app.py`
5. **Deploy** dabao — pehli baar TensorFlow install hone me 5–10 minute lag sakte hain.
6. App ka link milega, jaise: `https://plant-disease-classifier.streamlit.app`

### Step 5 — Test karo
- Ek leaf photo upload karo → **Check Disease** dabao.
- Healthy leaf par "Healthy ✓" aana chahiye, diseased par disease ka naam + confidence.
- Pehli prediction slow ho sakti hai (model load hota hai) — dobara tez hogi.

## Notes
- Card kahin nahi chahiye: GitHub free + Streamlit Community Cloud free.
- EfficientNetB0 model (41.75 MB, Macro F1 83.99%) bhi use kar sakte ho,
  lekin MobileNetV2 tez aur halka hai — is liye wahi deploy kiya gaya hai.
- Model ke andar preprocessing pehle se hai — app raw 0–255 pixels bhejti hai,
  dobara preprocess mat karna.
- Agar Streamlit Cloud par memory error aaye to batana — phir model ko
  TFLite me convert karke halka version banayenge (jaise fruit-veg me kiya tha).
