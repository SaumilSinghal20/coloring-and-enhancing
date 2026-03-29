"""
download_models.py
───────────────────
Downloads the pre-trained model files needed for:
  1. Zhang et al. (2016) Colorization CNN
  2. EDSR Super-Resolution (optional)

Run once before starting the app:
    python download_models.py

All files are saved to the `models/` directory.
"""

import urllib.request
import os
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ── Zhang Colorization model ──────────────────────────────────────────────────
COLORIZATION_FILES = {
    "colorization_deploy_v2.prototxt": (
        "https://raw.githubusercontent.com/richzhang/colorization/"
        "caffe/colorization/models/colorization_deploy_v2.prototxt"
    ),
    "colorization_release_v2.caffemodel": (
        "http://eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/"
        "files/demo_v2/colorization_release_v2.caffemodel"
    ),
    "pts_in_hull.npy": (
        "https://raw.githubusercontent.com/richzhang/colorization/"
        "caffe/colorization/resources/pts_in_hull.npy"
    ),
}

# ── EDSR Super-Resolution (x2) ────────────────────────────────────────────────
SR_FILES = {
    "EDSR_x2.pb": (
        "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x2.pb"
    ),
}


def download_file(url: str, dest: Path, label: str):
    if dest.exists():
        print(f"  ✓ {label} already exists, skipping.")
        return
    print(f"  ↓ Downloading {label}…", end=" ", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"done ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"FAILED — {e}")
        print(f"    Manual download URL: {url}")


if __name__ == "__main__":
    print("\n📦 Downloading colorization model weights…")
    for filename, url in COLORIZATION_FILES.items():
        download_file(url, MODELS_DIR / filename, filename)

    print("\n📦 Downloading super-resolution model weights (optional)…")
    for filename, url in SR_FILES.items():
        download_file(url, MODELS_DIR / filename, filename)

    print("\n✅ All models ready. Run: streamlit run app.py\n")
