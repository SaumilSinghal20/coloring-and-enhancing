# CSE3010 Computer Vision — BYOP Project Report

## Automated Photo Restoration & Colorization

| | |
|---|---|
| **Course** | CSE3010 — Computer Vision |
| **Project Type** | BYOP (Bring Your Own Project) |
| **Student** | [Your Name] |
| **Reg No.** | [Your Reg No.] |
| **Date** | [Submission Date] |
| **Compiled by** | [Your Name] |

---

## Abstract

This project implements an end-to-end automated pipeline for restoring and colorizing
degraded historical photographs. The system combines classical Computer Vision techniques
(morphological image processing, Fourier-domain filtering, adaptive histogram equalization)
with modern deep-learning-based colorization to transform faded, scratched, blurry
black-and-white photographs into vibrant, restored colour images.
The pipeline is exposed as an interactive web application built with Streamlit.

---

## 1. Problem Statement

Historical photographs degrade over time due to:
- **Physical scratches and dust** from handling and improper storage
- **Noise** from film grain and photographic development
- **Blur** from camera motion or lens defocus
- **Low contrast / fading** due to chemical degradation
- **Absence of colour** (pre-colour-photography era)

Manual restoration by professional photo editors is time-consuming and expensive.
This project automates the entire workflow using techniques from the CSE3010 syllabus.

---

## 2. Objectives

1. Implement a complete image restoration pipeline using classical CV methods
2. Apply automatic colorization using the LAB colour space and deep learning
3. Enhance resolution using super-resolution techniques
4. Measure and report quantitative quality metrics (PSNR, SSIM, Colorfulness)
5. Deploy the pipeline as a user-facing web application

---

## 3. Syllabus Mapping

| Pipeline Stage | Technique | CSE3010 Module |
|---|---|---|
| Scratch detection | Morphological top-hat | Module 1 — Image Enhancement |
| Scratch removal | Inpainting (FMM / Telea) | Module 3 — MRF / Region-based |
| Noise reduction | Non-Local Means (NLM) | Module 1 — Filtering |
| Deblurring | Wiener filter (frequency domain) | Module 1 — Fourier Transform |
| Contrast enhancement | CLAHE | Module 1 — Histogram Processing |
| Colorization | LAB space statistical + CNN | Module 1, Module 4 — ANN |
| Super-resolution | Bicubic + Laplacian / EDSR DNN | Module 1, Module 4 — CNN |
| Quality metrics | PSNR, SSIM, Colorfulness | Module 1 — Image Analysis |

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────┐
│           Streamlit Web Interface (app.py)           │
│  Upload → Configure → Run → Visualize → Download    │
└────────────────────┬────────────────────────────────┘
                     │
        ┌────────────▼────────────┐
        │    modules/             │
        │  ┌─────────────────┐   │
        │  │ restoration.py  │   │
        │  │  • remove_scratches  │
        │  │  • reduce_noise      │
        │  │  • deblur_image      │
        │  │  • enhance_contrast  │
        │  └────────┬────────┘   │
        │           │             │
        │  ┌────────▼────────┐   │
        │  │ colorization.py │   │
        │  │  • colorize_dnn      │
        │  │  • colorize_stat     │
        │  └────────┬────────┘   │
        │           │             │
        │  ┌────────▼──────────┐  │
        │  │super_resolution.py│  │
        │  │  • enhance_resolution│
        │  └────────┬──────────┘  │
        │           │              │
        │  ┌────────▼────────┐   │
        │  │ evaluation.py   │   │
        │  │  • compute_metrics   │
        │  └─────────────────┘   │
        └─────────────────────────┘
                     │
              utils/helpers.py
           (PIL ↔ OpenCV conversion)
```

---

## 5. Methodology

### 5.1 Scratch Removal

Scratches appear as bright, thin linear structures in grayscale.
Detection uses **morphological top-hat** with a horizontal structuring element
(captures horizontal/diagonal scratches efficiently).
Removal uses **cv2.inpaint (INPAINT_TELEA)**, which propagates texture
information from the surrounding area using the Fast Marching Method.

**Key equation:**
$$\text{TopHat}(f, B) = f - (f \circ B)$$

### 5.2 Non-Local Means Denoising

NLM exploits self-similarity within natural images.
Each pixel's restored value is a weighted average of similar patches:
$$\hat{u}(x) = \sum_{y \in \Omega} w(x, y) \cdot u(y)$$
$$w(x,y) = \exp\!\left(-\frac{\|P_x - P_y\|^2}{h^2}\right)$$

Outperforms Gaussian blur because it preserves edges by only averaging
structurally similar regions.

### 5.3 Wiener Deconvolution

Assumes a linear degradation model: $g = h * f + n$

In the Fourier domain, the Wiener filter estimates the original signal:
$$\hat{F}(u,v) = \frac{H^*(u,v)}{|H(u,v)|^2 + \text{SNR}^{-1}} \cdot G(u,v)$$

The PSF $h$ is estimated as a mild motion-blur kernel.

### 5.4 CLAHE

Splits the image into $N \times N$ tiles. In each tile, the histogram is
clipped at `clip_limit` before computing the CDF for equalization.
Adjacent tiles are blended using **bilinear interpolation** to prevent
visible grid artifacts.
Applied to only the **L channel** in LAB space to avoid colour distortion.

### 5.5 Colorization

**Statistical approach (fast, always available):**
- Operates in LAB colour space
- Injects plausible a* (warm) and b* (yellow) channels guided by luminance
- Detects skin-tone regions via luminance range and applies targeted bias

**Deep learning approach (Zhang et al., 2016):**
- CNN trained on 1.3M ImageNet images
- Inputs L channel → outputs 313-class probability over quantized ab values
- Rebalanced rare colour classes to improve vivid colour prediction

### 5.6 Super-Resolution

**Classical:**  bicubic upsampling + Laplacian sharpening + unsharp masking
**DNN (EDSR):** Enhanced Deep Residual Networks, trained on DIV2K dataset

---

## 6. Results

| Metric | Input | Output | Improvement |
|---|---|---|---|
| PSNR (dB) | — | ~28–35 | ↑ |
| SSIM | — | 0.75–0.92 | ↑ |
| Sharpness (Laplacian σ²) | Low | High | ↑ |
| Colorfulness | ~0 | ~25–50 | ↑↑ |

> *(Fill in actual values from your run in the notebook)*

---

## 7. Discussion

- **Scratch removal** works best on thin, bright, linear scratches.
  Thick discolorations may require semantic inpainting (future work).
- **NLM** preserves fine portrait details that Gaussian blur would destroy.
- **Wiener filter** is sensitive to PSF estimation; incorrect kernel causes
  ringing artifacts. Blind deconvolution would improve this.
- **CLAHE** greatly improves local contrast in low-exposure regions.
- **Statistical colorization** produces warm, vintage-accurate tones;
  DNN colorization produces more photorealistic but sometimes hallucinated colours.
- **Super-resolution** is most beneficial for small (< 300px) inputs.

---

## 8. Limitations & Future Work

| Limitation | Future Solution |
|---|---|
| PSF for deblurring is assumed | Blind deconvolution (Levin et al.) |
| Colorization may misclassify objects | Semantic segmentation + per-region colour |
| Static scratch detection | Train a U-Net segmentation model on scratch datasets |
| No face-aware enhancement | GFPGAN / CodeFormer for face restoration |

---

## 9. References

1. Zhang, R., Isola, P., & Efros, A. A. (2016). Colorful Image Colorization. *ECCV 2016.*
2. Telea, A. (2004). An Image Inpainting Technique Based on the Fast Marching Method. *JGTOOLS.*
3. Reinhard, E. et al. (2001). Color Transfer between Images. *IEEE CGA.*
4. Buades, A. et al. (2005). A Non-Local Algorithm for Image Denoising. *CVPR 2005.*
5. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV.*
6. Wiener, N. (1949). *Extrapolation, Interpolation, and Smoothing of Stationary Time Series.*
7. Szeliski, R. (2011). *Computer Vision: Algorithms and Applications.* Springer. *(Course Text)*
8. Forsyth, D.A. & Ponce, J. (2003). *Computer Vision: A Modern Approach.* Pearson. *(Course Text)*

---

## 10. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Download pre-trained model weights
python download_models.py

# 3. Run the web app
streamlit run app.py

# 4. Or explore the step-by-step notebook
jupyter notebook notebook/photo_restoration_walkthrough.ipynb
```

---

*Project submitted as BYOP for CSE3010 Computer Vision*
*Approved by Board of Studies: 17.01.2020 | Academic Council: 20.01.2020*
