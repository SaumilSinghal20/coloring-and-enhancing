# 🖼️ Automated Photo Restoration & Colorization
### CSE3010 Computer Vision — BYOP Capstone Project

A complete end-to-end pipeline that transforms degraded black-and-white photographs
into restored, colorized, high-resolution images — with an interactive Streamlit web UI.

---

## 📁 Project Structure

```
photo_restoration/
├── app.py                          ← Streamlit web app (main entry point)
├── download_models.py              ← Downloads pre-trained DNN weights
├── requirements.txt
├── REPORT.md                       ← Full project report (submit this)
│
├── modules/
│   ├── restoration.py              ← Scratch removal, NLM, Wiener, CLAHE
│   ├── colorization.py             ← LAB statistical + Zhang CNN colorization
│   ├── super_resolution.py         ← Bicubic + Laplacian / EDSR DNN
│   └── evaluation.py               ← PSNR, SSIM, Colorfulness, Entropy
│
├── utils/
│   └── helpers.py                  ← PIL ↔ OpenCV conversion utilities
│
├── models/                         ← Pre-trained weights (auto-downloaded)
│   ├── colorization_deploy_v2.prototxt
│   ├── colorization_release_v2.caffemodel
│   ├── pts_in_hull.npy
│   └── EDSR_x2.pb  (optional)
│
├── notebook/
│   └── photo_restoration_walkthrough.ipynb  ← Step-by-step Jupyter notebook
│
├── sample_images/                  ← Place test images here
└── assets/                         ← Pipeline overview output saved here
```

---

## 🚀 Quick Start

```bash
# 1. Clone / copy the project folder
cd photo_restoration

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download pre-trained model weights (recommended for best colorization)
python download_models.py

# 4. Launch the web app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🧪 Running the Notebook

```bash
pip install jupyter
jupyter notebook notebook/photo_restoration_walkthrough.ipynb
```

The notebook walks through every pipeline step with visualisations,
theory explanations, and quality metric plots.

---

## 🔬 Pipeline Stages & CSE3010 Concepts

| # | Stage | Technique | Module |
|---|---|---|---|
| 1 | Scratch removal | Morphological top-hat + Telea inpainting | Module 1, 3 |
| 2 | Noise reduction | Non-Local Means (NLM) | Module 1 |
| 3 | Deblurring | Wiener filter (Fourier domain) | Module 1 |
| 4 | Contrast enhancement | CLAHE (Adaptive Histogram EQ) | Module 1 |
| 5 | Colorization | LAB space statistical / Zhang CNN | Module 1, 4 |
| 6 | Super-resolution | Bicubic + Laplacian / EDSR DNN | Module 1, 4 |
| 7 | Quality evaluation | PSNR, SSIM, Colorfulness, Entropy | Module 1 |

---

## ⚙️ Sidebar Controls

| Control | Effect |
|---|---|
| Toggle checkboxes | Enable/disable individual pipeline stages |
| Scratch sensitivity | Morphological kernel size for scratch detection |
| NLM strength (h) | How aggressively noise is smoothed |
| CLAHE clip limit | Controls contrast amplification ceiling |
| Upscale factor | 2×, 3×, or 4× super-resolution |

---

## 📦 Dependencies

```
streamlit >= 1.32
opencv-python >= 4.9
opencv-contrib-python >= 4.9
numpy >= 1.24
Pillow >= 10.0
scipy >= 1.11
matplotlib >= 3.7
scikit-image >= 0.21
```

---

## 🧾 Notes

- The **DNN colorization** (Zhang et al. 2016) requires the model weights to be
  downloaded via `python download_models.py`. Without weights, the app automatically
  falls back to **statistical LAB colorization** which still produces good results.
- The **EDSR super-resolution** DNN is optional. Without it, classical bicubic
  upsampling + Laplacian sharpening is used.
- All processing runs on CPU — no GPU required.

---

*CSE3010 Computer Vision | VIT | Compiled by Dr. Soundarrajan*
