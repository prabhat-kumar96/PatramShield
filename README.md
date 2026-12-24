# PatramShield — Zero Silent Errors for Patram 1.5 (7B VLM)

**PatramShield** is an auditable selective-prediction and adversarial forensics engine built around **Patram 1.5 (7B VLM)** for the BharatGen Patram Hackathon (Track 3: Zero Silent Errors).

## Architecture

```
Document Image
   │
   ▼
[1. Pre-VLM Forensics] ──(ELA tampering / CLAHE stealth text / blur / skew)──► Risk & Heatmap
   │
   ▼
[2. OCR 3.0 Differential Reader] ──(Full-page VLM + Layout + 2x CLAHE Crop + Orthogonal OCR)
   │
   ▼
[3. Deterministic Invariants] ──(GSTIN Mod-36 Checksum, Subtotal+Tax==Total, PO Match)
   │
   ▼
[4. Conformal Risk Control] ──► accept | send_for_review | abstain  (bounded by target α)
```

## Setup

```bash
cd patramshield
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## One-Command Reproducible Evaluation

```bash
# Mock smoke test (default, CPU-only)
python eval.py

# Real Patram 1.5 (7B) + EasyOCR GPU run (20GB+ VRAM)
INFERENCE_BACKEND=vllm ORTHOGONAL_OCR_BACKEND=easyocr python eval.py
```

> **Note on Metrics:** Plots and ablation numbers generated with `INFERENCE_BACKEND=mock` are deterministic pipeline smoke-test metrics. Replace with `INFERENCE_BACKEND=vllm` (or `transformers`) and `ORTHOGONAL_OCR_BACKEND=easyocr` on GPU for final Patram 1.5 benchmark numbers.

This generates:
- `assets/ablation_table.png`
- `assets/risk_coverage_curve.png`
- `assets/adversarial_catch_rate.png`

## Run API & Streamlit UI

```bash
# Terminal 1: FastAPI
uvicorn app.api:app --host 0.0.0.0 --port 8080

# Terminal 2: Streamlit Demo UI
streamlit run app/ui.py
```
