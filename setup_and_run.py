#!/usr/bin/env python3
"""
setup_and_run.py
─────────────────
One-click setup script for the Photo Restoration & Colorization project.
Works on Windows, macOS, and Linux.

Usage:
    python setup_and_run.py
"""

import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).parent

def run(cmd, desc):
    print(f"\n{'─'*50}")
    print(f"▶  {desc}")
    print(f"{'─'*50}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"⚠️  Warning: command exited with code {result.returncode}")
    return result.returncode

def main():
    print("\n" + "="*50)
    print("  Photo Restoration & Colorization — Setup")
    print("  CSE3010 Computer Vision BYOP Project")
    print("="*50)

    # 1. Upgrade pip
    run(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip")

    # 2. Install requirements
    run(f"{sys.executable} -m pip install -r {ROOT / 'requirements.txt'}",
        "Installing Python dependencies")

    # 3. Download model weights
    ans = input("\n📦 Download pre-trained DNN model weights? (recommended) [y/N]: ").strip().lower()
    if ans == 'y':
        run(f"{sys.executable} {ROOT / 'download_models.py'}", "Downloading model weights")
    else:
        print("⏭  Skipped — statistical colorization will be used as fallback.")

    # 4. Launch app
    ans2 = input("\n🚀 Launch the Streamlit app now? [Y/n]: ").strip().lower()
    if ans2 != 'n':
        run(f"{sys.executable} -m streamlit run {ROOT / 'app.py'}", "Launching Streamlit app")
    else:
        print("\n✅ Setup complete!")
        print(f"\nTo run later:\n  streamlit run app.py")
        print(f"Or open the notebook:\n  jupyter notebook notebook/photo_restoration_walkthrough.ipynb\n")

if __name__ == "__main__":
    main()
