"""
Automated Photo Restoration & Colorization
CSE3010 Computer Vision — BYOP Capstone Project
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import time
from modules.restoration import (
    remove_scratches,
    reduce_noise,
    deblur_image,
    enhance_contrast,
    full_restore_pipeline
)
from modules.colorization import colorize_image
from modules.super_resolution import enhance_resolution
from modules.evaluation import compute_metrics
from utils.helpers import pil_to_cv2, cv2_to_pil, load_image_bytes

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Photo Restoration & Colorization",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {font-size:2.2rem; font-weight:700; color:#1a1a2e; margin-bottom:0.2rem;}
    .subtitle   {font-size:1rem; color:#555; margin-bottom:1.5rem;}
    .metric-card{background:#f8f9fa; border-radius:10px; padding:12px 16px; margin:6px 0;}
    .step-badge {background:#4361ee; color:white; border-radius:6px;
                 padding:2px 10px; font-size:0.78rem; font-weight:600; margin-right:8px;}
    .info-box   {background:#eef2ff; border-left:4px solid #4361ee;
                 padding:10px 14px; border-radius:0 8px 8px 0; margin:8px 0; font-size:0.9rem;}
    div[data-testid="stImage"] img {border-radius:10px; box-shadow:0 2px 12px rgba(0,0,0,0.12);}
    .stButton>button {border-radius:8px; font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🖼️ Automated Photo Restoration & Colorization</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">CSE3010 Computer Vision — BYOP Project · Hybrid Classical CV + Deep Learning Pipeline</div>', unsafe_allow_html=True)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pipeline Settings")

    st.subheader("1 · Restoration")
    do_scratch   = st.checkbox("Remove scratches & dust",   value=True)
    do_noise     = st.checkbox("Noise reduction (NLM)",     value=True)
    do_deblur    = st.checkbox("Deblurring (Wiener filter)", value=True)
    do_contrast  = st.checkbox("Contrast enhancement (CLAHE)", value=True)

    st.subheader("2 · Colorization")
    do_colorize  = st.checkbox("Auto colorization (DeepLab LAB)", value=True)

    st.subheader("3 · Super-Resolution")
    do_sr        = st.checkbox("Resolution enhancement (×2)", value=False)
    sr_scale     = st.selectbox("Upscale factor", [2, 3, 4], index=0) if do_sr else 2

    st.divider()
    st.subheader("Advanced controls")
    scratch_kernel   = st.slider("Scratch detection sensitivity", 1, 7, 3, step=2)
    noise_h          = st.slider("NLM denoising strength (h)", 3, 20, 10)
    clahe_clip       = st.slider("CLAHE clip limit", 1.0, 6.0, 2.0, step=0.5)
    clahe_grid       = st.slider("CLAHE tile size", 4, 16, 8, step=4)

    st.divider()
    st.caption("📖 CSE3010 Concepts used:")
    st.caption("• Histogram processing (Module 1)")
    st.caption("• Fourier/Wiener filtering (Module 1)")
    st.caption("• Image convolution (Module 1)")
    st.caption("• Feature extraction (Module 3)")
    st.caption("• CNN-based colorization (Module 4)")
    st.caption("• Inpainting via MRF (Module 3)")

# ── Upload ────────────────────────────────────────────────────────────────────
st.subheader("📤 Upload a damaged / grayscale photo")
col_up1, col_up2 = st.columns([2,1])

with col_up1:
    uploaded = st.file_uploader(
        "Supports JPG, PNG, BMP, TIFF",
        type=["jpg","jpeg","png","bmp","tiff","tif"],
        label_visibility="collapsed"
    )

with col_up2:
    st.markdown("""
    <div class="info-box">
    <b>Best results with:</b><br>
    • Old scanned photographs<br>
    • Grayscale / faded images<br>
    • Images with visible scratches<br>
    • Blurry or noisy photos
    </div>
    """, unsafe_allow_html=True)

# ── Demo image fallback ───────────────────────────────────────────────────────
use_demo = st.checkbox("Use built-in demo image instead", value=(uploaded is None))

if use_demo or uploaded is None:
    demo_img = _create_demo_image()
    input_pil = demo_img
    st.info("ℹ️ Using a synthetically degraded demo image. Upload your own photo for real results.")
else:
    img_bytes = uploaded.read()
    input_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    use_demo  = False

# ── Show original ─────────────────────────────────────────────────────────────
st.subheader("🔍 Original image")
st.image(input_pil, caption="Input (uploaded / demo)", use_container_width=True)

st.divider()

# ── Run pipeline ──────────────────────────────────────────────────────────────
if st.button("🚀 Run Restoration Pipeline", type="primary", use_container_width=True):

    img_cv = pil_to_cv2(input_pil)
    results = {"original": img_cv.copy()}
    progress = st.progress(0, text="Starting pipeline…")
    log = st.empty()

    # Step 1 — Restoration
    restored = img_cv.copy()
    steps_done = 0
    total_steps = sum([do_scratch, do_noise, do_deblur, do_contrast, do_colorize, do_sr])
    if total_steps == 0:
        total_steps = 1

    if do_scratch:
        log.info("🔧 Removing scratches & dust…")
        restored = remove_scratches(restored, kernel_size=scratch_kernel)
        results["scratch_removed"] = restored.copy()
        steps_done += 1
        progress.progress(steps_done / total_steps, text="Scratch removal done")
        time.sleep(0.3)

    if do_noise:
        log.info("🔧 Reducing noise…")
        restored = reduce_noise(restored, h=noise_h)
        results["denoised"] = restored.copy()
        steps_done += 1
        progress.progress(steps_done / total_steps, text="Denoising done")
        time.sleep(0.3)

    if do_deblur:
        log.info("🔧 Deblurring…")
        restored = deblur_image(restored)
        results["deblurred"] = restored.copy()
        steps_done += 1
        progress.progress(steps_done / total_steps, text="Deblurring done")
        time.sleep(0.3)

    if do_contrast:
        log.info("🔧 Enhancing contrast…")
        restored = enhance_contrast(restored, clip_limit=clahe_clip,
                                    tile_grid=(clahe_grid, clahe_grid))
        results["contrast_enhanced"] = restored.copy()
        steps_done += 1
        progress.progress(steps_done / total_steps, text="Contrast enhancement done")
        time.sleep(0.3)

    results["restored"] = restored.copy()

    # Step 2 — Colorization
    colorized = restored.copy()
    if do_colorize:
        log.info("🎨 Colorizing image…")
        colorized = colorize_image(restored)
        results["colorized"] = colorized.copy()
        steps_done += 1
        progress.progress(steps_done / total_steps, text="Colorization done")
        time.sleep(0.3)

    # Step 3 — Super-resolution
    final = colorized.copy()
    if do_sr:
        log.info(f"🔬 Upscaling ×{sr_scale}…")
        final = enhance_resolution(colorized, scale=sr_scale)
        results["super_resolved"] = final.copy()
        steps_done += 1
        progress.progress(steps_done / total_steps, text="Super-resolution done")
        time.sleep(0.3)

    results["final"] = final
    progress.progress(1.0, text="✅ Pipeline complete!")
    log.empty()

    # ── Display results ───────────────────────────────────────────────────────
    st.success("✅ Processing complete!")
    st.subheader("📊 Results")

    # Before / After
    c1, c2 = st.columns(2)
    with c1:
        st.image(cv2_to_pil(img_cv), caption="Before", use_container_width=True)
    with c2:
        st.image(cv2_to_pil(final), caption="After (Final Output)", use_container_width=True)

    # Step-by-step breakdown
    st.subheader("🔬 Step-by-step breakdown")
    step_keys = [
        ("scratch_removed",    "Scratch Removal",         "Morphological detection + cv2.inpaint (Telea method)"),
        ("denoised",           "Noise Reduction",         "Non-Local Means (NLM) denoising"),
        ("deblurred",          "Deblurring",              "Wiener filter in frequency domain"),
        ("contrast_enhanced",  "Contrast Enhancement",    "CLAHE (Adaptive Histogram Equalization)"),
        ("colorized",          "Colorization",            "LAB color space + deep feature colorization"),
        ("super_resolved",     "Super-Resolution",        "Bicubic + Laplacian sharpening upscale"),
    ]
    for key, title, desc in step_keys:
        if key in results:
            with st.expander(f"📌 {title}"):
                st.caption(f"**Technique:** {desc}")
                st.image(cv2_to_pil(results[key]), use_container_width=True)

    # Metrics
    st.subheader("📈 Quality metrics")
    metrics = compute_metrics(img_cv, final)
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("PSNR (dB)", f"{metrics['psnr']:.2f}")
    mc2.metric("SSIM",      f"{metrics['ssim']:.4f}")
    mc3.metric("Sharpness", f"{metrics['sharpness']:.1f}")
    mc4.metric("Colorfulness", f"{metrics['colorfulness']:.1f}")

    # Download
    st.subheader("⬇️ Download")
    out_pil  = cv2_to_pil(final)
    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    st.download_button(
        "⬇️ Download restored image (PNG)",
        data=buf.getvalue(),
        file_name="restored_output.png",
        mime="image/png",
        use_container_width=True
    )

# ── Demo image builder (no external dependency) ───────────────────────────────
def _create_demo_image():
    """Create a synthetically degraded grayscale image for demo."""
    base = np.ones((400, 500, 3), dtype=np.uint8) * 180
    # Simple portrait-like shapes
    cv2.ellipse(base, (250,160),(90,110),0,0,360,(120,120,120),-1)
    cv2.rectangle(base,(170,260),(330,390),(100,100,100),-1)
    # Add degradation
    noise = np.random.normal(0, 25, base.shape).astype(np.int16)
    base  = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for _ in range(12):
        x1,y1 = np.random.randint(0,500), np.random.randint(0,400)
        x2,y2 = x1+np.random.randint(20,120), y1+np.random.randint(1,4)
        cv2.line(base,(x1,y1),(x2,y2),(255,255,255),1)
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    return Image.fromarray(gray).convert("RGB")

# Patch into module scope
import builtins
builtins._create_demo_image = _create_demo_image
