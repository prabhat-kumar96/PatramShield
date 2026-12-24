from __future__ import annotations

import io
import json
import os
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image

from src.pipeline import PatramShieldPipeline
from src.schemas import DocumentVerificationResponse

app = FastAPI(
    title="PatramShield API",
    description="Auditable selective-prediction & adversarial forensics engine for Patram 1.5 (7B VLM)",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "backend": os.getenv("INFERENCE_BACKEND", "mock"),
        "model_id": os.getenv("PATRAM_MODEL_ID", "bharatgen/patram-1.5-7b"),
    }


@app.post("/verify", response_model=DocumentVerificationResponse)
async def verify_document(
    file: UploadFile = File(...),
    target_alpha: float = Form(0.02),
    enable_forensics: bool = Form(True),
    enable_differential_reader: bool = Form(True),
    enable_invariants: bool = Form(True),
    enable_calibration: bool = Form(True),
    po_context_json: Optional[str] = Form(None),
) -> DocumentVerificationResponse:
    raw_bytes = await file.read()
    image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    po_context = json.loads(po_context_json) if po_context_json else None

    pipeline = PatramShieldPipeline(
        enable_forensics=enable_forensics,
        enable_differential_reader=enable_differential_reader,
        enable_invariants=enable_invariants,
        enable_calibration=enable_calibration,
        target_alpha=target_alpha,
    )
    return pipeline.verify_document(
        image=image,
        document_id=file.filename or "uploaded_doc",
        po_context=po_context,
        include_heatmap=True,
    )
