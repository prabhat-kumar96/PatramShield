from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.schemas import InvariantCheckResult


GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def normalize_indian_amount(val: Any) -> Optional[float]:
    """Normalizes Indian currency strings (e.g. '₹ 1,25,000.00', '1.5 Lakhs', '2 Cr') to float INR."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().upper()
    if not s:
        return None
    multiplier = 1.0
    if "LAKH" in s or "LAC" in s:
        multiplier = 100_000.0
        s = re.sub(r"LAKHS?|LACS?", "", s)
    elif "CRORE" in s or re.search(r"\bCR\b", s):
        multiplier = 10_000_000.0
        s = re.sub(r"CRORES?|\bCR\b", "", s)
    s = re.sub(r"[₹INR,\s]", "", s)
    match = re.search(r"-?\d+(?:\.\d+)?", s)
    if not match:
        return None
    return float(match.group(0)) * multiplier


def validate_gstin_checksum(gstin: str) -> bool:
    """Validates 15-character Indian GSTIN format and official mod-36 check digit."""
    if not gstin or not isinstance(gstin, str):
        return False
    gstin = gstin.strip().upper()
    if not GSTIN_REGEX.match(gstin):
        return False
    factor = 2
    total = 0
    for ch in gstin[:14]:
        code_point = GSTIN_CHARSET.index(ch)
        digit = code_point * factor
        factor = 1 if factor == 2 else 2
        total += (digit // 36) + (digit % 36)
    check_code = (36 - (total % 36)) % 36
    return GSTIN_CHARSET[check_code] == gstin[14]


def run_invariants(
    extracted: Dict[str, Any],
    po_context: Optional[Dict[str, Any]] = None,
) -> List[InvariantCheckResult]:
    results: List[InvariantCheckResult] = []

    # 1. Arithmetic invariant: subtotal + cgst + sgst + igst == grand_total
    subtotal = normalize_indian_amount(extracted.get("subtotal"))
    cgst = normalize_indian_amount(extracted.get("cgst")) or 0.0
    sgst = normalize_indian_amount(extracted.get("sgst")) or 0.0
    igst = normalize_indian_amount(extracted.get("igst")) or 0.0
    grand_total = normalize_indian_amount(extracted.get("grand_total"))

    if subtotal is not None and grand_total is not None:
        expected = subtotal + cgst + sgst + igst
        diff = abs(expected - grand_total)
        passed = diff <= 1.0  # ₹1.00 rounding tolerance
        results.append(
            InvariantCheckResult(
                rule_name="gst_arithmetic_balance",
                passed=passed,
                severity="error",
                details=f"subtotal({subtotal:.2f}) + taxes({cgst+sgst+igst:.2f}) = {expected:.2f} vs grand_total({grand_total:.2f}), diff={diff:.2f}",
            )
        )
    else:
        results.append(
            InvariantCheckResult(
                rule_name="gst_arithmetic_balance",
                passed=False,
                severity="error",
                details="Missing subtotal or grand_total for arithmetic verification.",
            )
        )

    # 2. Seller GSTIN format & checksum
    seller_gstin = str(extracted.get("gstin_seller") or "").strip().upper()
    if seller_gstin:
        fmt_ok = bool(GSTIN_REGEX.match(seller_gstin))
        chk_ok = validate_gstin_checksum(seller_gstin)
        results.append(
            InvariantCheckResult(
                rule_name="seller_gstin_valid",
                passed=fmt_ok and chk_ok,
                severity="error",
                details=f"Seller GSTIN '{seller_gstin}': regex={fmt_ok}, checksum={chk_ok}",
            )
        )

    # 3. Cross-document PO consistency (if PO context provided)
    if po_context:
        inv_po = str(extracted.get("po_number") or "").strip()
        ref_po = str(po_context.get("po_number") or "").strip()
        po_match = bool(inv_po and ref_po and inv_po == ref_po)
        results.append(
            InvariantCheckResult(
                rule_name="cross_doc_po_match",
                passed=po_match,
                severity="error",
                details=f"Invoice PO '{inv_po}' vs Reference PO '{ref_po}'",
            )
        )
        po_total = normalize_indian_amount(po_context.get("grand_total"))
        if po_total is not None and grand_total is not None:
            within_cap = grand_total <= po_total * 1.05
            results.append(
                InvariantCheckResult(
                    rule_name="cross_doc_amount_cap",
                    passed=within_cap,
                    severity="warning",
                    details=f"Invoice total ({grand_total:.2f}) vs PO cap ({po_total * 1.05:.2f})",
                )
            )
        po_date = str(po_context.get("po_date") or "").strip()
        inv_date = str(extracted.get("invoice_date") or "").strip()
        if po_date and inv_date:
            date_ok = po_date <= inv_date
            results.append(
                InvariantCheckResult(
                    rule_name="cross_doc_date_order",
                    passed=date_ok,
                    severity="error",
                    details=f"PO date ({po_date}) <= Invoice date ({inv_date}): {date_ok}",
                )
            )

    return results
