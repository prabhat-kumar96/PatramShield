from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

from PIL import Image

from src.calibration import compute_composite_risk, route_decision
from src.differential_reader import DifferentialReader
from src.forensics import run_forensics
from src.inference import PatramInferenceClient
from src.invariants import normalize_indian_amount, run_invariants
from src.schemas import (
    DocumentType,
    DocumentVerificationResponse,
    FieldExtraction,
    RoutingStatus,
    VerificationTrace,
)


class PatramShieldPipeline:
    """
    End-to-end auditable selective-prediction pipeline with toggleable layers
    for ablation studies.
    """

    def __init__(
        self,
        enable_forensics: bool = True,
        enable_differential_reader: bool = True,
        enable_invariants: bool = True,
        enable_calibration: bool = True,
        target_alpha: float = 0.02,
        calibrated_threshold: float = 0.28,
        backend: Optional[str] = None,
    ) -> None:
        self.enable_forensics = enable_forensics
        self.enable_differential_reader = enable_differential_reader
        self.enable_invariants = enable_invariants
        self.enable_calibration = enable_calibration
        self.target_alpha = target_alpha
        self.calibrated_threshold = calibrated_threshold

        self.vlm_client = PatramInferenceClient(backend=backend)
        self.reader = DifferentialReader(self.vlm_client)

    def verify_document(
        self,
        image: Image.Image,
        document_id: Optional[str] = None,
        po_context: Optional[Dict[str, Any]] = None,
        include_heatmap: bool = True,
        mock_hint: Optional[Dict[str, Any]] = None,
    ) -> DocumentVerificationResponse:
        t0 = time.perf_counter()
        doc_id = document_id or f"doc-{uuid.uuid4().hex[:8]}"

        # 1. Pre-VLM Adversarial Forensics
        forensic_report = (
            run_forensics(image, include_heatmap=include_heatmap) if self.enable_forensics else None
        )
        forensic_risk = forensic_report.adversarial_risk_score if forensic_report else 0.0
        adversarial_detected = bool(
            forensic_report
            and (forensic_report.stealth_text_detected or forensic_report.ela_tampering_suspected)
        )

        # 2. OCR 3.0 Differential Reader
        read_out = self.reader.read(
            image,
            enable_differential=self.enable_differential_reader,
            mock_hint=mock_hint,
        )
        full_resp = read_out["full_response"]
        extracted: Dict[str, Any] = read_out["extracted"]
        witness_tokens = read_out["witness_tokens"]
        passes_run = read_out["passes_run"]

        # 3. Deterministic Invariants
        inv_results = (
            run_invariants(extracted, po_context=po_context)
            if (self.enable_invariants and not full_resp.native_abstained)
            else []
        )
        all_inv_passed = all(r.passed for r in inv_results) if inv_results else True

        # Witness agreement on numeric fields
        witness_agreement: Optional[float] = None
        if self.enable_differential_reader and witness_tokens and extracted:
            numeric_keys = ["subtotal", "cgst", "sgst", "igst", "grand_total"]
            matched = 0
            checked = 0
            witness_vals = [normalize_indian_amount(t) for t in witness_tokens]
            witness_vals = [v for v in witness_vals if v is not None]
            for k in numeric_keys:
                val = normalize_indian_amount(extracted.get(k))
                if val is not None and val > 0:
                    checked += 1
                    if any(abs(val - wv) <= 1.0 for wv in witness_vals):
                        matched += 1
            if checked > 0:
                witness_agreement = matched / checked

        # 4. Conformal Risk Control & Routing
        risk_score = compute_composite_risk(
            mean_logprob=full_resp.mean_logprob,
            forensic_risk=forensic_risk,
            all_invariants_passed=all_inv_passed,
            witness_agreement_rate=witness_agreement,
        )

        # Adjust effective threshold dynamically with target_alpha when calibration is enabled
        eff_threshold = (
            min(0.90, max(0.08, self.calibrated_threshold + (self.target_alpha - 0.02) * 1.5))
            if self.enable_calibration
            else 0.99
        )

        overall_status, summary_reason = route_decision(
            risk_score=risk_score,
            threshold=eff_threshold,
            native_abstained=full_resp.native_abstained,
            adversarial_detected=adversarial_detected,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        layer_trace: list[str] = []
        if forensic_report is not None:
            layer_trace.append("forensics_flagged" if adversarial_detected else "forensics_clean")
        layer_trace.append("vlm_abstain" if full_resp.native_abstained else "logprob_pass")
        if self.enable_invariants:
            layer_trace.append("invariants_pass" if all_inv_passed else "math_or_gstin_fail")
        if witness_agreement is not None:
            layer_trace.append("ocr_witness_pass" if witness_agreement >= 0.8 else "ocr_witness_mismatch")

        # Build per-field extraction objects
        fields_out: Dict[str, FieldExtraction] = {}
        for k, v in extracted.items():
            fields_out[k] = FieldExtraction(
                field=k,
                value=v,
                raw_text=str(v),
                confidence=round(max(0.0, min(1.0, 1.0 + full_resp.mean_logprob / 2.0)), 3),
                status=overall_status,
                reason=summary_reason,
                verification_trace=list(layer_trace),
                recovered=False,
                latency_ms=latency_ms,
                orthogonal_agrees=(witness_agreement == 1.0) if witness_agreement is not None else None,
            )

        trace = VerificationTrace(
            forensics=forensic_report,
            vlm_native_abstained=full_resp.native_abstained,
            differential_passes_run=passes_run,
            invariant_checks=inv_results,
            all_invariants_passed=all_inv_passed,
            risk_score=risk_score,
            calibrated_threshold=round(eff_threshold, 4),
            target_alpha=self.target_alpha,
            latency_ms=latency_ms,
        )

        return DocumentVerificationResponse(
            document_id=doc_id,
            document_type=DocumentType.GST_INVOICE,
            overall_status=overall_status,
            fields=fields_out,
            trace=trace,
            summary_reason=summary_reason,
        )
