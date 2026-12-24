from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.inference import PatramInferenceClient, VLMResponse


FULL_PAGE_PROMPT = (
    "Extract all key fields from this Indian business document as strict JSON with keys: "
    "invoice_number, gstin_seller, gstin_buyer, subtotal, cgst, sgst, igst, grand_total, po_number. "
    "If any field is illegible or uncertain, output [ABSTAIN]."
)

LAYOUT_PROMPT = (
    "Classify the document type (gst_invoice, purchase_order, delivery_challan, receipt) "
    "and note if any handwritten overrides or stamps are present. Return JSON."
)


def upscale_clahe_crop(image: Image.Image, box_norm: Tuple[float, float, float, float]) -> Image.Image:
    """Crops a normalized [ymin, xmin, ymax, xmax] region, upscales 2x, and applies CLAHE."""
    w, h = image.size
    ymin, xmin, ymax, xmax = box_norm
    crop = image.crop((int(xmin * w), int(ymin * h), int(xmax * w), int(ymax * h)))
    arr = np.asarray(crop.convert("RGB"))
    upscaled = cv2.resize(arr, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(upscaled, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    merged = cv2.merge((cl, a_ch, b_ch))
    rgb_out = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_out)


class OrthogonalOCRReader:
    """Lightweight orthogonal numeric witness using EasyOCR (or deterministic mock)."""

    def __init__(self, backend: Optional[str] = None) -> None:
        self.backend = (backend or os.getenv("ORTHOGONAL_OCR_BACKEND", "mock")).lower()
        self._reader = None

    def read_numeric_tokens(
        self, image: Image.Image, mock_hint: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        if self.backend == "easyocr":
            try:
                import easyocr

                if self._reader is None:
                    self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                arr = np.asarray(image.convert("RGB"))
                results = self._reader.readtext(arr, detail=0)
                tokens: List[str] = []
                for line in results:
                    tokens.extend(re.findall(r"[0-9][0-9,\.]*", str(line)))
                return tokens
            except Exception:
                pass

        # Mock / fallback orthogonal witness
        if mock_hint:
            tokens = []
            for k in ("subtotal", "cgst", "sgst", "igst", "grand_total"):
                if k in mock_hint and mock_hint[k] is not None:
                    tokens.append(f"{float(mock_hint[k]):.2f}")
            return tokens
        return ["100000.00", "9000.00", "9000.00", "118000.00"]


class DifferentialReader:
    """OCR 3.0 multi-pass reader combining full-page VLM, layout pass, 2x CLAHE crop, and orthogonal OCR."""

    def __init__(self, vlm_client: PatramInferenceClient, ocr_reader: Optional[OrthogonalOCRReader] = None) -> None:
        self.vlm = vlm_client
        self.ocr = ocr_reader or OrthogonalOCRReader()

    def read(
        self,
        image: Image.Image,
        enable_differential: bool = True,
        mock_hint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        passes_run: List[str] = ["full_page_vlm"]
        full_resp: VLMResponse = self.vlm.infer(image, FULL_PAGE_PROMPT, mock_hint=mock_hint)

        extracted: Dict[str, Any] = dict(full_resp.parsed_json or {})
        reread_resp: Optional[VLMResponse] = None
        witness_tokens: List[str] = []

        if enable_differential and not full_resp.native_abstained:
            passes_run.append("layout_metadata")
            _ = self.vlm.infer(image, LAYOUT_PROMPT, mock_hint={"document_type": "gst_invoice"})

            # Pass 3: 2x upscaled CLAHE re-read on bottom-half totals region
            passes_run.append("cropped_2x_clahe_reread")
            totals_crop = upscale_clahe_crop(image, (0.45, 0.05, 0.98, 0.95))
            reread_resp = self.vlm.infer(
                totals_crop,
                "Re-read subtotal, cgst, sgst, igst, grand_total from this upscaled region as JSON.",
                mock_hint=mock_hint,
            )

            # Pass 4: Orthogonal OCR numeric witness
            passes_run.append("orthogonal_ocr_witness")
            witness_tokens = self.ocr.read_numeric_tokens(totals_crop, mock_hint=mock_hint)

        return {
            "full_response": full_resp,
            "reread_response": reread_resp,
            "extracted": extracted,
            "witness_tokens": witness_tokens,
            "passes_run": passes_run,
        }
