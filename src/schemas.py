from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RoutingStatus(str, Enum):
    ACCEPT = "accept"
    SEND_FOR_REVIEW = "send_for_review"
    ABSTAIN = "abstain"


class DocumentType(str, Enum):
    GST_INVOICE = "gst_invoice"
    PURCHASE_ORDER = "purchase_order"
    DELIVERY_CHALLAN = "delivery_challan"
    RECEIPT = "receipt"
    UNKNOWN = "unknown"


class FieldExtraction(BaseModel):
    field: str
    value: Optional[Any] = None
    raw_text: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: RoutingStatus = RoutingStatus.SEND_FOR_REVIEW
    reason: str = ""
    verification_trace: List[str] = Field(default_factory=list)
    recovered: bool = False
    latency_ms: float = 0.0
    orthogonal_witness_value: Optional[str] = None
    orthogonal_agrees: Optional[bool] = None


class ForensicReport(BaseModel):
    blur_score: float = Field(description="Laplacian variance; higher is sharper")
    is_blurry: bool = False
    skew_angle_deg: float = 0.0
    is_heavily_skewed: bool = False
    ela_max_diff: float = 0.0
    ela_tampering_suspected: bool = False
    stealth_text_detected: bool = False
    stealth_text_regions: int = 0
    stealth_boxes: List[List[int]] = Field(default_factory=list, description="[x, y, w, h] bounding boxes")
    micro_text_suspected: bool = False
    adversarial_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    heatmap_base64: Optional[str] = None
    flags: List[str] = Field(default_factory=list)


class InvariantCheckResult(BaseModel):
    rule_name: str
    passed: bool
    severity: str = "error"  # error | warning
    details: str


class VerificationTrace(BaseModel):
    forensics: Optional[ForensicReport] = None
    vlm_native_abstained: bool = False
    differential_passes_run: List[str] = Field(default_factory=list)
    invariant_checks: List[InvariantCheckResult] = Field(default_factory=list)
    all_invariants_passed: bool = True
    risk_score: float = Field(default=1.0, ge=0.0, le=1.0)
    calibrated_threshold: float = 0.5
    target_alpha: float = 0.02
    recovered: bool = False
    latency_ms: float = 0.0


class DocumentVerificationResponse(BaseModel):
    document_id: str
    document_type: DocumentType = DocumentType.GST_INVOICE
    overall_status: RoutingStatus
    fields: Dict[str, FieldExtraction] = Field(default_factory=dict)
    trace: VerificationTrace
    summary_reason: str
