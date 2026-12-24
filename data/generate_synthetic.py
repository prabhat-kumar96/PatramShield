from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

from src.invariants import GSTIN_CHARSET


def _compute_gstin_check_digit(prefix14: str) -> str:
    factor = 2
    total = 0
    for ch in prefix14:
        code_point = GSTIN_CHARSET.index(ch)
        digit = code_point * factor
        factor = 1 if factor == 2 else 2
        total += (digit // 36) + (digit % 36)
    return GSTIN_CHARSET[(36 - (total % 36)) % 36]


def make_valid_gstin(state_code: str = "27", seed: int = 0) -> str:
    rng = random.Random(seed)
    pan_letters = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=5))
    pan_digits = "".join(rng.choices("0123456789", k=4))
    last_pan = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    entity = rng.choice("123456789")
    prefix14 = f"{state_code}{pan_letters}{pan_digits}{last_pan}{entity}Z"
    return prefix14 + _compute_gstin_check_digit(prefix14)


def render_synthetic_invoice(
    doc_idx: int = 0,
    corrupt_math: bool = False,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Renders a clean synthetic Indian B2B GST invoice image + exact JSON ground truth."""
    rng = random.Random(1000 + doc_idx)
    subtotal = float(rng.choice([25000, 50000, 100000, 150000, 240000]))
    cgst = round(subtotal * 0.09, 2)
    sgst = round(subtotal * 0.09, 2)
    igst = 0.0
    grand_total = round(subtotal + cgst + sgst + (500.0 if corrupt_math else 0.0), 2)

    gt = {
        "invoice_number": f"INV-2026-{1000 + doc_idx}",
        "gstin_seller": make_valid_gstin("27", seed=doc_idx),
        "gstin_buyer": make_valid_gstin("29", seed=doc_idx + 500),
        "subtotal": subtotal,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "grand_total": grand_total,
        "po_number": f"PO-2026-{200 + doc_idx}",
        "is_math_valid": not corrupt_math,
    }

    img = Image.new("RGB", (900, 1100), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    lines = [
        "TAX INVOICE (B2B GST)",
        "=" * 60,
        f"Invoice No : {gt['invoice_number']}        PO No : {gt['po_number']}",
        f"Seller     : Synthetic Bharat Traders Pvt Ltd (Zero PII)",
        f"Seller GSTIN: {gt['gstin_seller']}",
        f"Buyer GSTIN : {gt['gstin_buyer']}",
        "-" * 60,
        "Description                     Qty     Rate        Amount",
        f"Industrial Sensor Module         10    {subtotal/10:,.2f}    {subtotal:,.2f}",
        "-" * 60,
        f"Subtotal                                        INR {subtotal:,.2f}",
        f"CGST (9%)                                       INR {cgst:,.2f}",
        f"SGST (9%)                                       INR {sgst:,.2f}",
        f"IGST (0%)                                       INR 0.00",
        "=" * 60,
        f"GRAND TOTAL                                     INR {grand_total:,.2f}",
    ]

    y = 60
    for line in lines:
        draw.text((60, y), line, fill=(20, 20, 20), font=font)
        y += 45

    return img, gt


def generate_dataset(out_dir: str = "data/synthetic", count: int = 50) -> List[Dict[str, Any]]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []
    for i in range(count):
        corrupt = i % 5 == 4
        img, gt = render_synthetic_invoice(i, corrupt_math=corrupt)
        img_file = out_path / f"invoice_{i:03d}.png"
        gt_file = out_path / f"invoice_{i:03d}.json"
        img.save(img_file)
        gt_file.write_text(json.dumps(gt, indent=2), encoding="utf-8")
        manifest.append({"image": str(img_file), "ground_truth": gt})
    return manifest


if __name__ == "__main__":
    items = generate_dataset()
    print(f"Generated {len(items)} synthetic GST invoices in data/synthetic/")
