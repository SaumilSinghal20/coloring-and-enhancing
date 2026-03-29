# ⚙️ Setup & Run Commands
### CSE3010 BYOP — Photo Restoration & Colorization

---

## ✅ Option A — One-Click Setup (Easiest)

```bash
python setup_and_run.py
```
This installs all dependencies, optionally downloads model weights, and launches the app automatically.

---

## 🐧 Option B — Manual Setup (Linux / macOS)

```bash
# Step 1: Unzip the project
unzip photo_restoration_byop.zip
cd photo_restoration

# Step 2: (Recommended) Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Step 3: Install all dependencies
pip install -r requirements.txt

# Step 4: Download pre-trained DNN model weights (optional but recommended)
python download_models.py

# Step 5: Launch the web app
streamlit run app.py

# ── OR run the Jupyter notebook instead ─────────────────
pip install jupyter
jupyter notebook notebook/photo_restoration_walkthrough.ipynb
```

---

## 🪟 Option C — Manual Setup (Windows)

```bat
REM Step 1: Unzip the project (right-click → Extract All, or use 7-Zip)
cd photo_restoration

REM Step 2: (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate

REM Step 3: Install all dependencies
pip install -r requirements.txt

REM Step 4: Download pre-trained DNN model weights (optional)
python download_models.py

REM Step 5: Launch the web app
streamlit run app.py

REM ── OR run the Jupyter notebook instead ─────────────────
pip install jupyter
jupyter notebook notebook\photo_restoration_walkthrough.ipynb
```

---

## 📦 What Gets Installed

| Package | Version | Purpose |
|---|---|---|
| streamlit | ≥1.32 | Web UI framework |
| opencv-python | ≥4.9 | Core CV operations |
| opencv-contrib-python | ≥4.9 | DNN super-resolution |
| numpy | ≥1.24 | Array operations |
| Pillow | ≥10.0 | Image I/O |
| scipy | ≥1.11 | Wiener filter |
| matplotlib | ≥3.7 | Notebook visualizations |
| scikit-image | ≥0.21 | Additional image utilities |

---

## 🌐 Accessing the App

After running `streamlit run app.py`, open your browser at:
```
http://localhost:8501
```

---

## 🗂️ Project File Structure

```
photo_restoration/
├── app.py                        ← Main Streamlit web app
├── setup_and_run.py              ← One-click setup script
├── download_models.py            ← Downloads DNN weights
├── requirements.txt              ← Python dependencies
├── README.md                     ← Project overview
├── REPORT.md                     ← Full project report (submit this)
├── SETUP_COMMANDS.md             ← This file
│
├── modules/
│   ├── restoration.py            ← Scratch removal, NLM, Wiener, CLAHE
│   ├── colorization.py           ← LAB statistical + Zhang CNN colorization
│   ├── super_resolution.py       ← Bicubic + Laplacian / EDSR DNN
│   └── evaluation.py             ← PSNR, SSIM, Colorfulness, Entropy
│
├── utils/
│   └── helpers.py                ← PIL ↔ OpenCV conversions
│
├── notebook/
│   └── photo_restoration_walkthrough.ipynb  ← Step-by-step Jupyter demo
│
├── models/                       ← DNN weights go here (auto-downloaded)
├── sample_images/                ← Place your test photos here
└── assets/                       ← Pipeline output images saved here
```

---

## ❓ Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: streamlit` | Run `pip install -r requirements.txt` again |
| `streamlit: command not found` | Use `python -m streamlit run app.py` |
| App opens but colorization is dull | Run `python download_models.py` to get DNN weights |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502` |
| Slow processing on large images | Resize input to ≤ 1000px before uploading |

---

*Python 3.8+ required · No GPU needed · All processing runs on CPU*
