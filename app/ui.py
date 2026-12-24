from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate_synthetic import render_synthetic_invoice
from data.stress_test import STRESS_TRANSFORMS
from src.pipeline import PatramShieldPipeline
from src.schemas import RoutingStatus

st.set_page_config(page_title="PatramShield | Zero Silent Errors", layout="wide")
st.title("PatramShield — Auditable Selective-Prediction & Forensics")

with st.sidebar:
    st.header("Conformal Risk & Ablation Controls")
    target_alpha = st.slider("Target Silent Error Rate (α)", min_value=0.01, max_value=0.15, value=0.02, step=0.01)
    enable_forensics = st.checkbox("Enable Pre-VLM Forensics", value=True)
    enable_diff = st.checkbox("Enable OCR 3.0 Differential Reader", value=True)
    enable_inv = st.checkbox("Enable Deterministic Invariants", value=True)
    enable_cal = st.checkbox("Enable Conformal Calibration", value=True)

    st.divider()
    st.subheader("Demo Input")
    uploaded = st.file_uploader("Upload Document Image", type=["png", "jpg", "jpeg"])
    stress_mode = st.selectbox("Or Generate Synthetic + Stress", list(STRESS_TRANSFORMS.keys()))
    corrupt_math = st.checkbox("Inject Math Error in Synthetic Invoice", value=False)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    mock_hint = None
else:
    base_img, gt = render_synthetic_invoice(doc_idx=7, corrupt_math=corrupt_math)
    image = STRESS_TRANSFORMS[stress_mode](base_img)
    mock_hint = gt

pipeline = PatramShieldPipeline(
    enable_forensics=enable_forensics,
    enable_differential_reader=enable_diff,
    enable_invariants=enable_inv,
    enable_calibration=enable_cal,
    target_alpha=target_alpha,
)
result = pipeline.verify_document(image=image, include_heatmap=True, mock_hint=mock_hint)

badge_colors = {
    RoutingStatus.ACCEPT: ("🟢 ACCEPT", "green"),
    RoutingStatus.SEND_FOR_REVIEW: ("🟠 SEND FOR REVIEW", "orange"),
    RoutingStatus.ABSTAIN: ("🔴 ABSTAIN", "red"),
}
label, color = badge_colors[result.overall_status]
st.markdown(f"### Decision: :{color}[{label}] — {result.summary_reason}")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original Document")
    st.image(image, use_container_width=True)

with col2:
    st.subheader("Forensic Heatmap Overlay (ELA + Stealth CLAHE)")
    if result.trace.forensics and result.trace.forensics.heatmap_base64:
        hm_bytes = base64.b64decode(result.trace.forensics.heatmap_base64)
        st.image(Image.open(io.BytesIO(hm_bytes)), use_container_width=True)
    else:
        st.info("Forensics disabled.")

st.subheader("Extracted Fields")
st.json({k: v.model_dump() for k, v in result.fields.items()})

with st.expander("Expandable Verification Trace", expanded=True):
    st.json(result.trace.model_dump(exclude={"forensics": {"heatmap_base64"}}))
