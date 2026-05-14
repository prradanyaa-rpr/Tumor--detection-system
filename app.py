import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw
import io
import base64
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
from fpdf import FPDF
import tempfile
import os

from tensorflow.keras.models import load_model

# ── Load Model (ONLY ONCE) ─────────────────────────────────────────────
@st.cache_resource
def load_unet_model():
    model = load_model("unet_model.h5", compile=False)  # ← make sure file is in same folder
    return model

model = load_unet_model()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark background */
.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1629 !important;
    border-right: 1px solid #1e2a45;
}
[data-testid="stSidebar"] * {
    color: #94a3b8 !important;
}

/* Hide default streamlit header */
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Top banner */
.top-banner {
    background: linear-gradient(135deg, #0f1629 0%, #1a2342 50%, #0f2038 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 28px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.banner-title {
    font-size: 22px;
    font-weight: 600;
    color: #e2e8f0;
    letter-spacing: -0.5px;
}
.banner-sub {
    font-size: 12px;
    color: #64748b;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: 2px;
}
.badge {
    background: #1e3a5f;
    color: #60a5fa;
    font-size: 11px;
    font-family: 'IBM Plex Mono', monospace;
    padding: 4px 10px;
    border-radius: 5px;
    border: 1px solid #2563eb44;
}

/* Metric cards */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 20px;
}
.metric-card {
    background: #0f1629;
    border: 1px solid #1e2a45;
    border-radius: 10px;
    padding: 14px 16px;
}
.metric-label {
    font-size: 10px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 6px;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-value {
    font-size: 22px;
    font-weight: 600;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-sub {
    font-size: 10px;
    color: #475569;
    margin-top: 3px;
}
.blue { color: #60a5fa; }
.red  { color: #f87171; }
.green { color: #4ade80; }
.amber { color: #fbbf24; }

/* Status pill */
.status-detected {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #2d0f0f;
    border: 1px solid #f8514944;
    color: #f87171;
    font-size: 13px;
    font-weight: 500;
    padding: 6px 14px;
    border-radius: 6px;
    margin-bottom: 16px;
}
.status-safe {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #0f2d1a;
    border: 1px solid #4ade8044;
    color: #4ade80;
    font-size: 13px;
    font-weight: 500;
    padding: 6px 14px;
    border-radius: 6px;
    margin-bottom: 16px;
}
.dot-red   { width:8px; height:8px; border-radius:50%; background:#f87171; display:inline-block; }
.dot-green { width:8px; height:8px; border-radius:50%; background:#4ade80; display:inline-block; }

/* Panel cards */
.panel-card {
    background: #0f1629;
    border: 1px solid #1e2a45;
    border-radius: 12px;
    overflow: hidden;
}
.panel-header {
    padding: 10px 14px;
    border-bottom: 1px solid #1e2a45;
    font-size: 10px;
    font-family: 'IBM Plex Mono', monospace;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

/* Section headings in sidebar */
.sidebar-section {
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #334155 !important;
    font-family: 'IBM Plex Mono', monospace;
    margin: 16px 0 8px;
    padding-bottom: 4px;
    border-bottom: 1px solid #1e2a45;
}

/* History items */
.hist-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 10px;
    background: #0a0e1a;
    border: 1px solid #1e2a45;
    border-radius: 7px;
    margin-bottom: 6px;
    cursor: pointer;
}
.hist-dot-red   { width:7px; height:7px; border-radius:50%; background:#f87171; }
.hist-dot-green { width:7px; height:7px; border-radius:50%; background:#4ade80; }

/* Streamlit button overrides */
.stButton > button {
    background: #1e3a5f !important;
    color: #60a5fa !important;
    border: 1px solid #2563eb55 !important;
    border-radius: 7px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #2563eb !important;
    color: #fff !important;
    border-color: #2563eb !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #0f1629;
    border: 1.5px dashed #1e3a5f;
    border-radius: 10px;
    padding: 12px;
}

/* Slider */
[data-testid="stSlider"] > div > div > div {
    background: #2563eb !important;
}

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: #0f1629 !important;
    border-color: #1e2a45 !important;
    color: #94a3b8 !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: #0f1629;
    border: 1px solid #1e2a45;
    border-radius: 8px;
}

/* Divider */
hr { border-color: #1e2a45 !important; }

/* Image captions */
.img-caption {
    font-size: 10px;
    color: #475569;
    font-family: 'IBM Plex Mono', monospace;
    text-align: center;
    margin-top: 4px;
}

/* Download button */
.dl-btn {
    background: #0f2038 !important;
    border: 1px solid #2563eb55 !important;
}

/* Confidence bar */
.conf-bar-bg {
    background: #1e2a45;
    border-radius: 4px;
    height: 5px;
    margin-top: 6px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 5px;
    border-radius: 4px;
    background: linear-gradient(90deg, #2563eb, #60a5fa);
}
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "scan_count" not in st.session_state:
    st.session_state.scan_count = 0


# ── Helper functions ───────────────────────────────────────────────────────────

def preprocess_image(pil_img, brightness=1.0, contrast=1.0):
    """Apply brightness and contrast adjustments."""
    img = ImageEnhance.Brightness(pil_img).enhance(brightness)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    return img


def predict_mask(pil_img):
    """
    Placeholder segmentation — replace this with your actual model inference.
    Returns a binary mask (H×W numpy array, values 0 or 1).
    """
    # ── REPLACE THIS BLOCK with your model ──────────────────────────────
    # Example:
    #   from tensorflow.keras.models import load_model
    #   model = load_model("unet_model.h5")
    #   img_array = np.array(pil_img.resize((256, 256))) / 255.0
    #   pred = model.predict(img_array[np.newaxis, ...])[0, ..., 0]
    #   mask = (pred > 0.5).astype(np.uint8)
    #   return mask
    # ────────────────────────────────────────────────────────────────────
    img_gray = np.array(pil_img.convert("L").resize((256, 256))) / 255.0
    mask = ((img_gray > 0.55) & (img_gray < 0.85)).astype(np.uint8)
    # Simple morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Keep only largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest).astype(np.uint8)
    return mask


def compute_metrics(pred_mask, gt_mask=None):
    """Compute Dice, IoU, tumor area %, confidence."""
    pred_flat = pred_mask.flatten()
    tumor_pixels = int(pred_flat.sum())
    total_pixels = pred_flat.size
    tumor_area_pct = round((tumor_pixels / total_pixels) * 100, 2)

    dice, iou = None, None
    if gt_mask is not None:
        gt_flat = gt_mask.flatten()
        intersection = float((pred_flat * gt_flat).sum())
        dice = round((2 * intersection) / (pred_flat.sum() + gt_flat.sum() + 1e-7), 3)
        union = float(((pred_flat + gt_flat) > 0).sum())
        iou  = round(intersection / (union + 1e-7), 3)

    # Simulate confidence from mask density
    density = tumor_pixels / total_pixels
    confidence = round(min(0.60 + density * 12, 0.99) * 100, 1)
    tumor_detected = tumor_pixels > 200
    return {
        "dice": dice,
        "iou": iou,
        "tumor_area_pct": tumor_area_pct,
        "tumor_pixels": tumor_pixels,
        "confidence": confidence,
        "tumor_detected": tumor_detected,
    }


def estimate_location(mask):
    """Estimate anatomical region from mask centroid."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return "N/A"
    cx, cy = xs.mean() / mask.shape[1], ys.mean() / mask.shape[0]
    if cy < 0.4:
        region = "Frontal"
    elif cy > 0.6:
        region = "Occipital"
    else:
        region = "Parietal" if cy < 0.5 else "Temporal"
    side = "Left" if cx < 0.5 else "Right"
    return f"{side} {region}"


def make_overlay(pil_img, mask, mode="red", alpha=0.55):
    """Create overlay image based on selected mode."""
    base = np.array(pil_img.convert("RGB").resize((256, 256))).copy()
    mask_rs = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)

    if mode == "Red Highlight":
        overlay = base.copy()
        overlay[mask_rs > 0] = [220, 50, 50]
        result = cv2.addWeighted(base, 1 - alpha, overlay, alpha, 0)

    elif mode == "Heatmap":
        prob = cv2.GaussianBlur(mask_rs.astype(np.float32), (15, 15), 0)
        prob = (prob / (prob.max() + 1e-7) * 255).astype(np.uint8)
        heat = cv2.applyColorMap(prob, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        result = cv2.addWeighted(base, 0.55, heat_rgb, 0.45, 0)

    elif mode == "Contour":
        contours, _ = cv2.findContours(mask_rs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = base.copy()
        cv2.drawContours(result, contours, -1, (255, 80, 80), 2)
        # Add semi-transparent fill
        fill = base.copy()
        cv2.drawContours(fill, contours, -1, (255, 80, 80), cv2.FILLED)
        result = cv2.addWeighted(result, 0.75, fill, 0.25, 0)

    elif mode == "Grayscale + Mask":
        gray3 = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        colored = gray3.copy()
        colored[mask_rs > 0] = [255, 100, 100]
        result = colored

    else:
        result = base

    return Image.fromarray(result.astype(np.uint8))


def generate_pdf_report(filename, metrics, location, overlay_img, orig_img):
    """Generate a PDF report and return bytes."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(20, 20, 20)

    # Header
    pdf.set_fill_color(15, 22, 41)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "NeuroScan AI - Diagnostic Report", ln=True)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(150, 150, 170)
    pdf.cell(
        0,
        6,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | File: {filename}",
        ln=True
    )
    pdf.ln(6)

    pdf.set_draw_color(40, 80, 140)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(6)

    # ---- SAFE TEXT CLEANER (ADDED FIX) ----
    def clean(text):
        return (
            str(text)
            .replace("—", "-")
            .replace("–", "-")
            .replace("“", '"')
            .replace("”", '"')
            .replace("’", "'")
        )

    # Status
    pdf.set_font("Helvetica", "B", 13)
    if metrics["tumor_detected"]:
        pdf.set_text_color(248, 113, 113)
        pdf.cell(0, 8, clean("STATUS: TUMOR DETECTED"), ln=True)
    else:
        pdf.set_text_color(74, 222, 128)
        pdf.cell(0, 8, clean("STATUS: NO TUMOR DETECTED"), ln=True)

    pdf.ln(4)

    # Metrics table
    pdf.set_text_color(30, 30, 50)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(230, 238, 255)
    pdf.cell(0, 7, "Quantitative Metrics", ln=True, fill=True)
    pdf.ln(2)

    rows = [
        ("Confidence Score", f"{metrics['confidence']}%"),
        ("Tumor Area", f"{metrics['tumor_area_pct']}% of scan"),
        ("Tumor Pixels", str(metrics["tumor_pixels"])),
        ("Estimated Location", location),
        ("Dice Score (vs GT)", str(metrics["dice"]) if metrics["dice"] else "N/A"),
        ("IoU Score (vs GT)", str(metrics["iou"]) if metrics["iou"] else "N/A"),
    ]

    pdf.set_font("Helvetica", "", 10)
    for label, val in rows:
        pdf.set_text_color(80, 80, 100)
        pdf.cell(70, 7, clean(label))
        pdf.set_text_color(20, 20, 40)
        pdf.cell(0, 7, clean(val), ln=True)

    pdf.ln(6)

    # Images
    with tempfile.TemporaryDirectory() as tmp:
        orig_path = os.path.join(tmp, "orig.png")
        over_path = os.path.join(tmp, "overlay.png")

        orig_img.resize((256, 256)).save(orig_path)
        overlay_img.save(over_path)

        pdf.set_font("Helvetica", "B", 10)
        pdf.set_fill_color(230, 238, 255)
        pdf.cell(0, 7, "Scan Images", ln=True, fill=True)
        pdf.ln(3)

        x_start = 20
        pdf.image(orig_path, x=x_start, y=pdf.get_y(), w=80, h=80)
        pdf.image(over_path, x=x_start + 90, y=pdf.get_y(), w=80, h=80)

        pdf.ln(85)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(120, 120, 140)
        pdf.cell(85, 5, "Original MRI", align="C")
        pdf.cell(85, 5, "Segmentation Overlay", align="C", ln=True)

    # Footer
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(150, 150, 170)
    pdf.multi_cell(
        0,
        5,
        clean(
            "DISCLAIMER: This report is for research only. Not a clinical diagnosis tool."
        ),
    )

    # ---------------- IMPORTANT FIX ----------------
    # Instead of latin-1 crash:
    pdf_output = pdf.output(dest="S")

    # safe encoding handling
    if isinstance(pdf_output, str):
        return pdf_output.encode("latin-1", "ignore")
    else:
        return pdf_output


def pil_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── Top banner ─────────────────────────────────────────────────────────────────
scan_count = st.session_state.scan_count
st.markdown(f"""
<div class="top-banner">
  <div>
    <div class="banner-title">🧠 NeuroScan AI</div>
    <div class="banner-sub">Brain Tumor Detection &amp; Segmentation System</div>
  </div>
  <div style="display:flex;gap:8px;align-items:center;">
    <span class="badge">Model: U-Net</span>
    <span class="badge">Session scans: {scan_count}</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section">Upload MRI Scan</div>', unsafe_allow_html=True)
    uploaded_mri = st.file_uploader("MRI Image", type=["png", "jpg", "jpeg", "tif"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section">Ground Truth Mask (optional)</div>', unsafe_allow_html=True)
    uploaded_mask = st.file_uploader("Mask", type=["png", "jpg", "jpeg"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section">Image Controls</div>', unsafe_allow_html=True)
    brightness = st.slider("Brightness", 0.5, 2.0, 1.0, 0.05)
    contrast   = st.slider("Contrast",   0.5, 2.0, 1.0, 0.05)

    st.markdown('<div class="sidebar-section">Overlay Mode</div>', unsafe_allow_html=True)
    overlay_mode = st.selectbox(
        "Mode",
        ["Red Highlight", "Heatmap", "Contour", "Grayscale + Mask"],
        label_visibility="collapsed"
    )

    overlay_alpha = st.slider("Overlay opacity", 0.1, 1.0, 0.55, 0.05)

    st.markdown('<div class="sidebar-section">Segmentation threshold</div>', unsafe_allow_html=True)
    # Exposed for future model probability thresholding
    threshold = st.slider("Confidence threshold", 0.1, 0.9, 0.5, 0.05)

    st.markdown('<div class="sidebar-section">Scan History</div>', unsafe_allow_html=True)
    if st.session_state.history:
        for h in reversed(st.session_state.history[-5:]):
            dot = "hist-dot-red" if h["detected"] else "hist-dot-green"
            area = h["area"]
            ts   = h["time"]
            name = h["name"][:18] + "…" if len(h["name"]) > 18 else h["name"]
            st.markdown(f"""
            <div class="hist-item">
              <div class="{dot}"></div>
              <div style="flex:1;min-width:0;">
                <div style="font-size:11px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>
                <div style="font-size:10px;color:#475569;font-family:'IBM Plex Mono',monospace;">{area}% tumor · {ts}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:11px;color:#334155;font-family:\'IBM Plex Mono\',monospace;">No scans yet</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div style="font-size:10px;color:#334155;font-family:\'IBM Plex Mono\',monospace;line-height:1.6;">⚠ For research use only.<br>Not a clinical tool.</div>', unsafe_allow_html=True)


# ── Main area ──────────────────────────────────────────────────────────────────
if uploaded_mri is None:
    # Empty state
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                min-height:360px;border:1.5px dashed #1e3a5f;border-radius:14px;
                background:#0f1629;text-align:center;gap:12px;">
      <div style="font-size:40px;">🧠</div>
      <div style="font-size:16px;font-weight:500;color:#e2e8f0;">Upload an MRI scan to begin</div>
      <div style="font-size:12px;color:#475569;font-family:'IBM Plex Mono',monospace;">
        Supported formats: PNG, JPG, JPEG, TIF
      </div>
    </div>
    """, unsafe_allow_html=True)

else:
    # Load and preprocess image
    pil_original = Image.open(uploaded_mri).convert("RGB")
    pil_processed = preprocess_image(pil_original, brightness, contrast)

    # Load GT mask if provided
    gt_mask = None
    if uploaded_mask:
        gt_pil = Image.open(uploaded_mask).convert("L").resize((256, 256))
        gt_arr = np.array(gt_pil)

# Proper binarization (fix empty mask issue)
        gt_mask = (gt_arr > 10).astype(np.uint8)

    # Run prediction
    with st.spinner("Analyzing scan…"):
        pred_mask = predict_mask(pil_processed)
        # Apply user threshold (for models outputting probabilities this is meaningful)
        # Here we just use it as a no-op since predict_mask returns binary
        metrics  = compute_metrics(pred_mask, gt_mask)
        location = estimate_location(pred_mask)
        overlay  = make_overlay(pil_processed, pred_mask, overlay_mode, overlay_alpha)

    # Add to history
    st.session_state.scan_count += 1
    st.session_state.history.append({
        "name":     uploaded_mri.name,
        "detected": metrics["tumor_detected"],
        "area":     metrics["tumor_area_pct"],
        "time":     datetime.now().strftime("%H:%M"),
    })

    # ── Status ────────────────────────────────────────────────────────────────
    if metrics["tumor_detected"]:
        status_html = f"""
        <div class="status-detected">
          <span class="dot-red"></span>
          Tumor Detected &nbsp;·&nbsp; Confidence: {metrics['confidence']}%
          <div class="conf-bar-bg" style="width:120px;">
            <div class="conf-bar-fill" style="width:{metrics['confidence']}%;"></div>
          </div>
        </div>"""
    else:
        status_html = f"""
        <div class="status-safe">
          <span class="dot-green"></span>
          No Tumor Detected &nbsp;·&nbsp; Confidence: {metrics['confidence']}%
        </div>"""
    st.markdown(status_html, unsafe_allow_html=True)

    # ── Metric cards ──────────────────────────────────────────────────────────
    dice_str = str(metrics["dice"]) if metrics["dice"] is not None else "—"
    iou_str  = str(metrics["iou"])  if metrics["iou"]  is not None else "—"
    dice_color = "blue" if metrics["dice"] is not None else "amber"
    iou_color  = "blue" if metrics["iou"]  is not None else "amber"

    st.markdown(f"""
    <div class="metric-grid">
      <div class="metric-card">
        <div class="metric-label">Confidence</div>
        <div class="metric-value {'red' if metrics['tumor_detected'] else 'green'}">{metrics['confidence']}%</div>
        <div class="metric-sub">model certainty</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Tumor Area</div>
        <div class="metric-value {'red' if metrics['tumor_detected'] else 'green'}">{metrics['tumor_area_pct']}%</div>
        <div class="metric-sub">of total scan</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Dice Score</div>
        <div class="metric-value {dice_color}">{dice_str}</div>
        <div class="metric-sub">{'vs ground truth' if metrics['dice'] else 'upload mask for metric'}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">IoU Score</div>
        <div class="metric-value {iou_color}">{iou_str}</div>
        <div class="metric-sub">{'Jaccard index' if metrics['iou'] else 'upload mask for metric'}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Location</div>
        <div class="metric-value blue" style="font-size:16px;padding-top:2px;">{location}</div>
        <div class="metric-sub">estimated region</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Tumor Pixels</div>
        <div class="metric-value amber">{metrics['tumor_pixels']:,}</div>
        <div class="metric-sub">segmented area</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Overlay Mode</div>
        <div class="metric-value" style="font-size:13px;color:#94a3b8;padding-top:4px;">{overlay_mode}</div>
        <div class="metric-sub">active visualization</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Scan #</div>
        <div class="metric-value" style="color:#94a3b8;">{st.session_state.scan_count}</div>
        <div class="metric-sub">this session</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Image panels ──────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3, gap="small")

    orig_display = pil_processed.resize((256, 256))

    with col1:
        st.markdown('<div class="panel-header">ORIGINAL MRI</div>', unsafe_allow_html=True)
        st.image(orig_display, use_container_width=True)
        st.markdown('<div class="img-caption">Preprocessed · 256×256</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel-header">MASK — GROUND TRUTH</div>', unsafe_allow_html=True)
        if gt_mask is not None:
            gt_display = Image.fromarray((gt_mask * 255).astype(np.uint8))
            st.image(gt_display, use_container_width=True)
            st.markdown('<div class="img-caption">Ground truth annotation</div>', unsafe_allow_html=True)
        else:
            pred_display = Image.fromarray((pred_mask * 255).astype(np.uint8))
            st.image(pred_display, use_container_width=True)
            st.markdown('<div class="img-caption">Predicted mask (no GT uploaded)</div>', unsafe_allow_html=True)

    with col3:
        st.markdown(f'<div class="panel-header">RESULT — {overlay_mode.upper()}</div>', unsafe_allow_html=True)
        st.image(overlay, use_container_width=True)
        st.markdown('<div class="img-caption">Segmentation overlay</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Extra analysis expander ───────────────────────────────────────────────
    with st.expander("📊 Pixel Intensity Distribution", expanded=False):
        img_gray = np.array(pil_processed.convert("L"))
        fig, ax = plt.subplots(figsize=(8, 2.5))
        fig.patch.set_facecolor("#0f1629")
        ax.set_facecolor("#0a0e1a")
        ax.hist(img_gray.flatten(), bins=64, color="#2563eb", alpha=0.8, edgecolor="none")
        ax.set_xlabel("Pixel intensity", color="#64748b", fontsize=9)
        ax.set_ylabel("Count", color="#64748b", fontsize=9)
        ax.tick_params(colors="#475569", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2a45")
        ax.set_title("Grayscale intensity histogram", color="#94a3b8", fontsize=10, pad=8)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("🔬 Predicted Mask Details", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            # Zoomed tumor region
            ys, xs = np.where(pred_mask > 0)
            if len(xs) > 0:
                x1, x2 = max(0, xs.min()-10), min(256, xs.max()+10)
                y1, y2 = max(0, ys.min()-10), min(256, ys.max()+10)
                crop = overlay.crop((x1, y1, x2, y2)).resize((200, 200), Image.NEAREST)
                st.image(crop, caption="Zoomed tumor region", use_container_width=True)
            else:
                st.info("No tumor region to zoom.")
        with c2:
            # Mask contour stats
            contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            st.markdown(f"""
            <div style="font-family:'IBM Plex Mono',monospace;font-size:12px;color:#94a3b8;line-height:2;">
            Connected regions: <span style="color:#60a5fa">{len(contours)}</span><br>
            Tumor pixels: <span style="color:#f87171">{metrics['tumor_pixels']}</span><br>
            Tumor area %: <span style="color:#f87171">{metrics['tumor_area_pct']}%</span><br>
            Estimated location: <span style="color:#60a5fa">{location}</span><br>
            Overlay mode: <span style="color:#fbbf24">{overlay_mode}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Download row ──────────────────────────────────────────────────────────
    st.markdown("#### Download")
    dl1, dl2, dl3 = st.columns(3)

    with dl1:
        buf = io.BytesIO()
        overlay.save(buf, format="PNG")
        st.download_button(
            "⬇ Download Overlay Image",
            data=buf.getvalue(),
            file_name=f"overlay_{uploaded_mri.name}",
            mime="image/png",
            use_container_width=True,
        )

    with dl2:
        mask_buf = io.BytesIO()
        Image.fromarray((pred_mask * 255).astype(np.uint8)).save(mask_buf, format="PNG")
        st.download_button(
            "⬇ Download Predicted Mask",
            data=mask_buf.getvalue(),
            file_name=f"mask_{uploaded_mri.name}",
            mime="image/png",
            use_container_width=True,
        )

    with dl3:
        pdf_bytes = generate_pdf_report(
            uploaded_mri.name, metrics, location, overlay, pil_original
        )
        st.download_button(
            "⬇ Download PDF Report",
            data=pdf_bytes,
            file_name=f"neuroscan_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )





# import streamlit as st
# import numpy as np
# from PIL import Image, ImageEnhance
# import io
# import base64
# from datetime import datetime
# import matplotlib.pyplot as plt
# import cv2
# from fpdf import FPDF
# import tempfile
# import os

# # ══════════════════════════════════════════════════════════════════════════════
# #  HOW TO PLUG IN YOUR REAL MODEL
# #  ─────────────────────────────
# #  1. Put your .h5 / .pt model file next to this app.py
# #  2. Load it ONCE here at the top (outside functions):
# #
# #     from tensorflow.keras.models import load_model
# #     MODEL = load_model("unet_model.h5")          # Keras
# #
# #     --- OR ---
# #
# #     import torch
# #     from your_model_file import UNet
# #     MODEL = UNet()
# #     MODEL.load_state_dict(torch.load("unet.pth", map_location="cpu"))
# #     MODEL.eval()                                  # PyTorch
# #
# #  3. Replace the body of predict_mask() with your inference code.
# # ══════════════════════════════════════════════════════════════════════════════

# # ── Page config ────────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="NeuroScan AI",
#     page_icon="🧠",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# # ── Custom CSS ─────────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
# html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
# .stApp { background: #0a0e1a; color: #e2e8f0; }
# [data-testid="stSidebar"] { background: #0f1629 !important; border-right: 1px solid #1e2a45; }
# [data-testid="stSidebar"] * { color: #94a3b8 !important; }
# header[data-testid="stHeader"] { background: transparent; }
# #MainMenu, footer { visibility: hidden; }
# .top-banner {
#     background: linear-gradient(135deg, #0f1629 0%, #1a2342 50%, #0f2038 100%);
#     border: 1px solid #1e3a5f; border-radius: 12px;
#     padding: 20px 28px; margin-bottom: 20px;
#     display: flex; align-items: center; justify-content: space-between;
# }
# .banner-title { font-size: 22px; font-weight: 600; color: #e2e8f0; letter-spacing: -0.5px; }
# .banner-sub { font-size: 12px; color: #64748b; font-family: 'IBM Plex Mono', monospace; margin-top: 2px; }
# .badge { background: #1e3a5f; color: #60a5fa; font-size: 11px; font-family: 'IBM Plex Mono', monospace; padding: 4px 10px; border-radius: 5px; border: 1px solid #2563eb44; }
# .metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
# .metric-card { background: #0f1629; border: 1px solid #1e2a45; border-radius: 10px; padding: 14px 16px; }
# .metric-label { font-size: 10px; color: #64748b; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 6px; font-family: 'IBM Plex Mono', monospace; }
# .metric-value { font-size: 22px; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }
# .metric-sub { font-size: 10px; color: #475569; margin-top: 3px; }
# .blue { color: #60a5fa; } .red { color: #f87171; } .green { color: #4ade80; } .amber { color: #fbbf24; }
# .status-detected { display: inline-flex; align-items: center; gap: 7px; background: #2d0f0f; border: 1px solid #f8514944; color: #f87171; font-size: 13px; font-weight: 500; padding: 6px 14px; border-radius: 6px; margin-bottom: 16px; }
# .status-safe { display: inline-flex; align-items: center; gap: 7px; background: #0f2d1a; border: 1px solid #4ade8044; color: #4ade80; font-size: 13px; font-weight: 500; padding: 6px 14px; border-radius: 6px; margin-bottom: 16px; }
# .dot-red { width:8px; height:8px; border-radius:50%; background:#f87171; display:inline-block; }
# .dot-green { width:8px; height:8px; border-radius:50%; background:#4ade80; display:inline-block; }
# .panel-header { padding: 10px 14px; border-bottom: 1px solid #1e2a45; font-size: 10px; font-family: 'IBM Plex Mono', monospace; color: #64748b; text-transform: uppercase; letter-spacing: 0.8px; }
# .sidebar-section { font-size: 9px; text-transform: uppercase; letter-spacing: 1px; color: #334155 !important; font-family: 'IBM Plex Mono', monospace; margin: 16px 0 8px; padding-bottom: 4px; border-bottom: 1px solid #1e2a45; }
# .hist-item { display: flex; align-items: center; gap: 10px; padding: 8px 10px; background: #0a0e1a; border: 1px solid #1e2a45; border-radius: 7px; margin-bottom: 6px; }
# .hist-dot-red { width:7px; height:7px; border-radius:50%; background:#f87171; }
# .hist-dot-green { width:7px; height:7px; border-radius:50%; background:#4ade80; }
# .stButton > button { background: #1e3a5f !important; color: #60a5fa !important; border: 1px solid #2563eb55 !important; border-radius: 7px !important; font-family: 'IBM Plex Mono', monospace !important; font-size: 12px !important; font-weight: 500 !important; padding: 8px 16px !important; }
# .stButton > button:hover { background: #2563eb !important; color: #fff !important; }
# [data-testid="stFileUploader"] { background: #0f1629; border: 1.5px dashed #1e3a5f; border-radius: 10px; padding: 12px; }
# hr { border-color: #1e2a45 !important; }
# .img-caption { font-size: 10px; color: #475569; font-family: 'IBM Plex Mono', monospace; text-align: center; margin-top: 4px; }
# .conf-bar-bg { background: #1e2a45; border-radius: 4px; height: 5px; margin-top: 6px; overflow: hidden; }
# .conf-bar-fill { height: 5px; border-radius: 4px; background: linear-gradient(90deg, #2563eb, #60a5fa); }
# </style>
# """, unsafe_allow_html=True)

# # ── Session state ──────────────────────────────────────────────────────────────
# if "history" not in st.session_state:
#     st.session_state.history = []
# if "scan_count" not in st.session_state:
#     st.session_state.scan_count = 0
# if "cached_pred" not in st.session_state:
#     st.session_state.cached_pred = {}


# # ══════════════════════════════════════════════════════════════════════════════
# #  CORE FUNCTIONS
# # ══════════════════════════════════════════════════════════════════════════════

# def predict_mask(pil_img_raw):
#     """
#     INPUT : pil_img_raw — ORIGINAL uploaded PIL image (RGB), NO display
#             adjustments applied. Always feed your model the raw pixels.
#     OUTPUT: binary numpy array (H, W), values 0 or 1.

#     ── Replace the demo block below with your model ──────────────────────────

#     # TensorFlow / Keras:
#     img = np.array(pil_img_raw.resize((256, 256))) / 255.0
#     pred = MODEL.predict(img[np.newaxis, ...])[0, ..., 0]
#     return (pred > 0.5).astype(np.uint8)

#     # PyTorch:
#     import torch, torchvision.transforms as T
#     t = T.Compose([T.Resize((256,256)), T.ToTensor()])
#     x = t(pil_img_raw).unsqueeze(0)
#     with torch.no_grad():
#         pred = torch.sigmoid(MODEL(x))[0,0].numpy()
#     return (pred > 0.5).astype(np.uint8)
#     ──────────────────────────────────────────────────────────────────────────
#     """
#     # ── DEMO FALLBACK — delete everything below and add your model above ──────
#     img_array = np.array(pil_img_raw.convert("L").resize((256, 256)))
#     # Otsu threshold on raw image — does NOT depend on display sliders
#     _, mask = cv2.threshold(img_array, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     kernel = np.ones((3, 3), np.uint8)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
#     num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
#     if num_labels > 1:
#         largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
#         mask = (labels == largest).astype(np.uint8)
#     return mask
#     # ── END DEMO FALLBACK ─────────────────────────────────────────────────────


# def apply_display_adjustments(pil_img, brightness=1.0, contrast=1.0):
#     """
#     DISPLAY ONLY — never feed this into predict_mask().
#     Sliders change how the image looks on screen, nothing else.
#     """
#     img = ImageEnhance.Brightness(pil_img).enhance(brightness)
#     img = ImageEnhance.Contrast(img).enhance(contrast)
#     return img


# def load_gt_mask(uploaded_file):
#     """
#     GT mask is ALWAYS loaded raw from file.
#     It is NEVER passed through brightness/contrast adjustments.
#     """
#     uploaded_file.seek(0)
#     gt_pil = Image.open(uploaded_file).convert("L").resize((256, 256))
#     return (np.array(gt_pil) > 127).astype(np.uint8)


# def compute_metrics(pred_mask, gt_mask=None):
#     pred_flat = pred_mask.flatten()
#     tumor_pixels = int(pred_flat.sum())
#     total_pixels = pred_flat.size
#     tumor_area_pct = round((tumor_pixels / total_pixels) * 100, 2)
#     dice, iou = None, None
#     if gt_mask is not None:
#         gt_flat = gt_mask.flatten()
#         intersection = float((pred_flat * gt_flat).sum())
#         dice = round((2 * intersection) / (pred_flat.sum() + gt_flat.sum() + 1e-7), 3)
#         union = float(((pred_flat + gt_flat) > 0).sum())
#         iou  = round(intersection / (union + 1e-7), 3)
#     density = tumor_pixels / total_pixels
#     confidence = round(min(0.60 + density * 12, 0.99) * 100, 1)
#     return {
#         "dice": dice, "iou": iou,
#         "tumor_area_pct": tumor_area_pct,
#         "tumor_pixels": tumor_pixels,
#         "confidence": confidence,
#         "tumor_detected": tumor_pixels > 200,
#     }


# def estimate_location(mask):
#     ys, xs = np.where(mask > 0)
#     if len(xs) == 0:
#         return "N/A"
#     cx = xs.mean() / mask.shape[1]
#     cy = ys.mean() / mask.shape[0]
#     region = "Frontal" if cy < 0.4 else ("Occipital" if cy > 0.6 else ("Parietal" if cy < 0.5 else "Temporal"))
#     return f"{'Left' if cx < 0.5 else 'Right'} {region}"


# def make_overlay(pil_display, mask, mode="Red Highlight", alpha=0.55):
#     base     = np.array(pil_display.convert("RGB").resize((256, 256))).copy()
#     mask_rs  = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
#     if mode == "Red Highlight":
#         ov = base.copy(); ov[mask_rs > 0] = [220, 50, 50]
#         result = cv2.addWeighted(base, 1 - alpha, ov, alpha, 0)
#     elif mode == "Heatmap":
#         prob = cv2.GaussianBlur(mask_rs.astype(np.float32), (15, 15), 0)
#         prob = (prob / (prob.max() + 1e-7) * 255).astype(np.uint8)
#         heat = cv2.cvtColor(cv2.applyColorMap(prob, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
#         result = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
#     elif mode == "Contour":
#         contours, _ = cv2.findContours(mask_rs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         fill = base.copy()
#         cv2.drawContours(fill, contours, -1, (255, 80, 80), cv2.FILLED)
#         result = cv2.addWeighted(base, 0.75, fill, 0.25, 0)
#         cv2.drawContours(result, contours, -1, (255, 80, 80), 2)
#     elif mode == "Grayscale + Mask":
#         g = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
#         g[mask_rs > 0] = [255, 100, 100]; result = g
#     else:
#         result = base
#     return Image.fromarray(result.astype(np.uint8))


# def clean_text(t):
#     return str(t).replace("—", "-").replace("–", "-")


# def generate_pdf_report(filename, metrics, location, overlay_img, orig_img):
#     pdf = FPDF(); pdf.add_page(); pdf.set_margins(20, 20, 20)
#     pdf.set_font("Helvetica", "B", 18); pdf.set_text_color(30, 30, 50)
#     pdf.cell(0, 12, "NeuroScan AI - Diagnostic Report", ln=True)
#     pdf.set_font("Helvetica", "", 9); pdf.set_text_color(150, 150, 170)
#     pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | File: {filename}", ln=True)
#     pdf.ln(6); pdf.set_draw_color(40, 80, 140); pdf.line(20, pdf.get_y(), 190, pdf.get_y()); pdf.ln(6)
#     pdf.set_font("Helvetica", "B", 13)
#     if metrics["tumor_detected"]:
#         pdf.set_text_color(200, 60, 60); pdf.cell(0, 8, "STATUS: TUMOR DETECTED", ln=True)
#     else:
#         pdf.set_text_color(40, 160, 80); pdf.cell(0, 8, "STATUS: NO TUMOR DETECTED", ln=True)
#     pdf.ln(4)
#     pdf.set_text_color(30, 30, 50); pdf.set_font("Helvetica", "B", 10)
#     pdf.set_fill_color(230, 238, 255); pdf.cell(0, 7, "Quantitative Metrics", ln=True, fill=True); pdf.ln(2)
#     rows = [
#         ("Confidence Score", f"{metrics['confidence']}%"),
#         ("Tumor Area", f"{metrics['tumor_area_pct']}% of scan"),
#         ("Tumor Pixels", str(metrics["tumor_pixels"])),
#         ("Estimated Location", location),
#         ("Dice Score (vs GT)", str(metrics["dice"]) if metrics["dice"] else "N/A - no ground truth"),
#         ("IoU Score (vs GT)", str(metrics["iou"]) if metrics["iou"] else "N/A - no ground truth"),
#     ]
#     pdf.set_font("Helvetica", "", 10)
#     for label, val in rows:
#         pdf.set_text_color(80, 80, 100); pdf.cell(70, 7, clean_text(label))
#         pdf.set_text_color(20, 20, 40); pdf.cell(0, 7, clean_text(val), ln=True)
#     pdf.ln(6)
#     with tempfile.TemporaryDirectory() as tmp:
#         op = os.path.join(tmp, "orig.png"); ov = os.path.join(tmp, "over.png")
#         orig_img.resize((256, 256)).save(op); overlay_img.save(ov)
#         pdf.set_font("Helvetica", "B", 10); pdf.set_fill_color(230, 238, 255)
#         pdf.cell(0, 7, "Scan Images", ln=True, fill=True); pdf.ln(3)
#         y = pdf.get_y()
#         pdf.image(op, x=20, y=y, w=80, h=80); pdf.image(ov, x=110, y=y, w=80, h=80)
#         pdf.ln(85); pdf.set_font("Helvetica", "", 8); pdf.set_text_color(120, 120, 140)
#         pdf.cell(85, 5, "Original MRI", align="C"); pdf.cell(85, 5, "Segmentation Overlay", align="C", ln=True)
#     pdf.ln(10); pdf.set_font("Helvetica", "I", 8); pdf.set_text_color(150, 150, 170)
#     pdf.multi_cell(0, 5, "DISCLAIMER: For research/educational purposes only. Not a substitute for clinical diagnosis.")
#     out = pdf.output(dest="S")
#     return out.encode("latin-1", "ignore") if isinstance(out, str) else out


# # ══════════════════════════════════════════════════════════════════════════════
# #  UI
# # ══════════════════════════════════════════════════════════════════════════════

# scan_count = st.session_state.scan_count
# st.markdown(f"""
# <div class="top-banner">
#   <div>
#     <div class="banner-title">🧠 NeuroScan AI</div>
#     <div class="banner-sub">Brain Tumor Detection &amp; Segmentation System</div>
#   </div>
#   <div style="display:flex;gap:8px;align-items:center;">
#     <span class="badge">Model: U-Net</span>
#     <span class="badge">Session scans: {scan_count}</span>
#   </div>
# </div>
# """, unsafe_allow_html=True)

# # ── Sidebar ────────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown('<div class="sidebar-section">Upload MRI Scan</div>', unsafe_allow_html=True)
#     uploaded_mri = st.file_uploader("MRI Image", type=["png", "jpg", "jpeg", "tif"], label_visibility="collapsed")

#     st.markdown('<div class="sidebar-section">Ground Truth Mask (optional)</div>', unsafe_allow_html=True)
#     uploaded_mask = st.file_uploader("Mask", type=["png", "jpg", "jpeg", "tif"], label_visibility="collapsed")

#     st.markdown('<div class="sidebar-section">Display Controls (visual only)</div>', unsafe_allow_html=True)
#     st.caption("These only change how the image looks — not what the model predicts.")
#     brightness = st.slider("Brightness", 0.5, 2.0, 1.0, 0.05)
#     contrast   = st.slider("Contrast",   0.5, 2.0, 1.0, 0.05)

#     st.markdown('<div class="sidebar-section">Overlay Mode</div>', unsafe_allow_html=True)
#     overlay_mode  = st.selectbox("Mode", ["Red Highlight", "Heatmap", "Contour", "Grayscale + Mask"], label_visibility="collapsed")
#     overlay_alpha = st.slider("Overlay opacity", 0.1, 1.0, 0.55, 0.05)

#     st.markdown('<div class="sidebar-section">Scan History</div>', unsafe_allow_html=True)
#     if st.session_state.history:
#         for h in reversed(st.session_state.history[-5:]):
#             dot  = "hist-dot-red" if h["detected"] else "hist-dot-green"
#             name = (h["name"][:18] + "...") if len(h["name"]) > 18 else h["name"]
#             st.markdown(f"""
#             <div class="hist-item">
#               <div class="{dot}"></div>
#               <div style="flex:1;min-width:0;">
#                 <div style="font-size:11px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>
#                 <div style="font-size:10px;color:#475569;font-family:'IBM Plex Mono',monospace;">{h['area']}% tumor - {h['time']}</div>
#               </div>
#             </div>
#             """, unsafe_allow_html=True)
#     else:
#         st.markdown('<div style="font-size:11px;color:#334155;">No scans yet</div>', unsafe_allow_html=True)

#     st.markdown("---")
#     st.markdown('<div style="font-size:10px;color:#334155;line-height:1.6;">For research use only. Not a clinical tool.</div>', unsafe_allow_html=True)


# # ── Main ───────────────────────────────────────────────────────────────────────
# if uploaded_mri is None:
#     st.markdown("""
#     <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
#                 min-height:360px;border:1.5px dashed #1e3a5f;border-radius:14px;
#                 background:#0f1629;text-align:center;gap:12px;">
#       <div style="font-size:40px;">🧠</div>
#       <div style="font-size:16px;font-weight:500;color:#e2e8f0;">Upload an MRI scan to begin</div>
#       <div style="font-size:12px;color:#475569;font-family:'IBM Plex Mono',monospace;">PNG - JPG - JPEG - TIF</div>
#     </div>
#     """, unsafe_allow_html=True)

# else:
#     # ── STEP 1: Load raw image — MODEL INPUT ──────────────────────────────────
#     uploaded_mri.seek(0)
#     pil_raw = Image.open(uploaded_mri).convert("RGB")

#     # ── STEP 2: Load GT mask raw — NEVER adjust with sliders ─────────────────
#     gt_mask = None
#     if uploaded_mask:
#         gt_mask = load_gt_mask(uploaded_mask)

#     # ── STEP 3: Run model on RAW image, cache so sliders don't re-trigger it ──
#     cache_key = uploaded_mri.name
#     if cache_key not in st.session_state.cached_pred:
#         with st.spinner("Running model inference..."):
#             pred_mask = predict_mask(pil_raw)
#         st.session_state.cached_pred = {cache_key: pred_mask}
#     else:
#         pred_mask = st.session_state.cached_pred[cache_key]

#     # ── STEP 4: Compute metrics from prediction ───────────────────────────────
#     metrics  = compute_metrics(pred_mask, gt_mask)
#     location = estimate_location(pred_mask)

#     # ── STEP 5: Apply display adjustments for visual output ONLY ─────────────
#     pil_display = apply_display_adjustments(pil_raw, brightness, contrast)
#     overlay     = make_overlay(pil_display, pred_mask, overlay_mode, overlay_alpha)

#     # ── STEP 6: History (don't duplicate on slider change) ───────────────────
#     last = st.session_state.history[-1] if st.session_state.history else {}
#     if last.get("name") != uploaded_mri.name:
#         st.session_state.scan_count += 1
#         st.session_state.history.append({
#             "name": uploaded_mri.name,
#             "detected": metrics["tumor_detected"],
#             "area": metrics["tumor_area_pct"],
#             "time": datetime.now().strftime("%H:%M"),
#         })

#     # ── Status ────────────────────────────────────────────────────────────────
#     det = metrics["tumor_detected"]
#     if det:
#         st.markdown(f"""
#         <div class="status-detected">
#           <span class="dot-red"></span>
#           Tumor Detected &nbsp;·&nbsp; Confidence: {metrics['confidence']}%
#           <div class="conf-bar-bg" style="width:120px;">
#             <div class="conf-bar-fill" style="width:{metrics['confidence']}%;"></div>
#           </div>
#         </div>""", unsafe_allow_html=True)
#     else:
#         st.markdown(f"""
#         <div class="status-safe">
#           <span class="dot-green"></span>
#           No Tumor Detected &nbsp;·&nbsp; Confidence: {metrics['confidence']}%
#         </div>""", unsafe_allow_html=True)

#     # ── Metric cards ──────────────────────────────────────────────────────────
#     dice_str   = str(metrics["dice"]) if metrics["dice"] is not None else "-"
#     iou_str    = str(metrics["iou"])  if metrics["iou"]  is not None else "-"
#     dice_color = "blue" if metrics["dice"] is not None else "amber"
#     iou_color  = "blue" if metrics["iou"]  is not None else "amber"

#     st.markdown(f"""
#     <div class="metric-grid">
#       <div class="metric-card">
#         <div class="metric-label">Confidence</div>
#         <div class="metric-value {'red' if det else 'green'}">{metrics['confidence']}%</div>
#         <div class="metric-sub">model certainty</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">Tumor Area</div>
#         <div class="metric-value {'red' if det else 'green'}">{metrics['tumor_area_pct']}%</div>
#         <div class="metric-sub">of total scan</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">Dice Score</div>
#         <div class="metric-value {dice_color}">{dice_str}</div>
#         <div class="metric-sub">{'vs ground truth' if metrics['dice'] else 'upload mask for metric'}</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">IoU Score</div>
#         <div class="metric-value {iou_color}">{iou_str}</div>
#         <div class="metric-sub">{'Jaccard index' if metrics['iou'] else 'upload mask for metric'}</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">Location</div>
#         <div class="metric-value blue" style="font-size:15px;padding-top:3px;">{location}</div>
#         <div class="metric-sub">estimated region</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">Tumor Pixels</div>
#         <div class="metric-value amber">{metrics['tumor_pixels']:,}</div>
#         <div class="metric-sub">segmented area</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">Overlay Mode</div>
#         <div class="metric-value" style="font-size:12px;color:#94a3b8;padding-top:5px;">{overlay_mode}</div>
#         <div class="metric-sub">active view</div>
#       </div>
#       <div class="metric-card">
#         <div class="metric-label">Scan #</div>
#         <div class="metric-value" style="color:#94a3b8;">{st.session_state.scan_count}</div>
#         <div class="metric-sub">this session</div>
#       </div>
#     </div>
#     """, unsafe_allow_html=True)

#     # ── Image panels ──────────────────────────────────────────────────────────
#     col1, col2, col3 = st.columns(3, gap="small")
#     with col1:
#         st.markdown('<div class="panel-header">ORIGINAL MRI (display adjusted)</div>', unsafe_allow_html=True)
#         st.image(pil_display.resize((256, 256)), use_container_width=True)
#         st.markdown('<div class="img-caption">Visual only — model ran on raw upload</div>', unsafe_allow_html=True)
#     with col2:
#         st.markdown('<div class="panel-header">MASK — GROUND TRUTH</div>', unsafe_allow_html=True)
#         if gt_mask is not None:
#             st.image(Image.fromarray((gt_mask * 255).astype(np.uint8)), use_container_width=True)
#             st.markdown('<div class="img-caption">Raw annotation — unaffected by sliders</div>', unsafe_allow_html=True)
#         else:
#             st.image(Image.fromarray((pred_mask * 255).astype(np.uint8)), use_container_width=True)
#             st.markdown('<div class="img-caption">Predicted mask (upload GT mask to compare)</div>', unsafe_allow_html=True)
#     with col3:
#         st.markdown(f'<div class="panel-header">RESULT — {overlay_mode.upper()}</div>', unsafe_allow_html=True)
#         st.image(overlay, use_container_width=True)
#         st.markdown('<div class="img-caption">Prediction overlay on display image</div>', unsafe_allow_html=True)

#     st.markdown("---")

#     # ── Expanders ─────────────────────────────────────────────────────────────
#     with st.expander("Pixel Intensity Distribution", expanded=False):
#         img_gray = np.array(pil_raw.convert("L"))
#         fig, ax = plt.subplots(figsize=(8, 2.5))
#         fig.patch.set_facecolor("#0f1629"); ax.set_facecolor("#0a0e1a")
#         ax.hist(img_gray.flatten(), bins=64, color="#2563eb", alpha=0.8, edgecolor="none")
#         ax.set_xlabel("Pixel intensity", color="#64748b", fontsize=9)
#         ax.set_ylabel("Count", color="#64748b", fontsize=9)
#         ax.tick_params(colors="#475569", labelsize=8)
#         for spine in ax.spines.values(): spine.set_edgecolor("#1e2a45")
#         ax.set_title("Raw image grayscale histogram", color="#94a3b8", fontsize=10, pad=8)
#         st.pyplot(fig); plt.close(fig)

#     with st.expander("Predicted Mask Details", expanded=False):
#         c1, c2 = st.columns(2)
#         with c1:
#             ys, xs = np.where(pred_mask > 0)
#             if len(xs) > 0:
#                 x1, x2 = max(0, xs.min()-10), min(256, xs.max()+10)
#                 y1, y2 = max(0, ys.min()-10), min(256, ys.max()+10)
#                 crop = overlay.crop((x1, y1, x2, y2)).resize((200, 200), Image.NEAREST)
#                 st.image(crop, caption="Zoomed tumor region", use_container_width=True)
#             else:
#                 st.info("No tumor region to zoom.")
#         with c2:
#             contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             st.markdown(f"""
#             <div style="font-family:'IBM Plex Mono',monospace;font-size:12px;color:#94a3b8;line-height:2.2;">
#             Connected regions: <span style="color:#60a5fa">{len(contours)}</span><br>
#             Tumor pixels: <span style="color:#f87171">{metrics['tumor_pixels']}</span><br>
#             Tumor area: <span style="color:#f87171">{metrics['tumor_area_pct']}%</span><br>
#             Location: <span style="color:#60a5fa">{location}</span><br>
#             Overlay: <span style="color:#fbbf24">{overlay_mode}</span><br>
#             Model input: <span style="color:#4ade80">raw upload (no adjustments)</span>
#             </div>
#             """, unsafe_allow_html=True)

#     # ── Downloads ──────────────────────────────────────────────────────────────
#     st.markdown("#### Download")
#     dl1, dl2, dl3 = st.columns(3)
#     with dl1:
#         buf = io.BytesIO(); overlay.save(buf, format="PNG")
#         st.download_button("Download Overlay Image", data=buf.getvalue(),
#             file_name=f"overlay_{uploaded_mri.name}", mime="image/png", use_container_width=True)
#     with dl2:
#         mask_buf = io.BytesIO()
#         Image.fromarray((pred_mask * 255).astype(np.uint8)).save(mask_buf, format="PNG")
#         st.download_button("Download Predicted Mask", data=mask_buf.getvalue(),
#             file_name=f"mask_{uploaded_mri.name}", mime="image/png", use_container_width=True)
#     with dl3:
#         pdf_bytes = generate_pdf_report(uploaded_mri.name, metrics, location, overlay, pil_raw)
#         st.download_button("Download PDF Report", data=pdf_bytes,
#             file_name=f"neuroscan_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
#             mime="application/pdf", use_container_width=True)