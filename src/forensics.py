from __future__ import annotations

import base64
import io
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.schemas import ForensicReport


def compute_blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_skew_angle(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=100, minLineLength=80, maxLineGap=10)
    if lines is None or len(lines) == 0:
        return 0.0
    angles: List[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4)[:100]:
        dx = int(x2) - int(x1)
        dy = int(y2) - int(y1)
        if abs(dx) > 10:
            angle = np.degrees(np.arctan2(dy, dx))
            if abs(angle) < 45.0:
                angles.append(float(angle))
    return float(np.median(angles)) if angles else 0.0


def compute_ela(image: Image.Image, quality: int = 90) -> Tuple[float, np.ndarray]:
    """Error Level Analysis: re-saves at fixed JPEG quality and measures pixel-wise difference."""
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    recomp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - recomp_arr)
    max_diff = float(np.percentile(diff, 99.5))
    ela_map = np.clip(diff.mean(axis=2) * 12.0, 0, 255).astype(np.uint8)
    return max_diff, ela_map


def detect_stealth_text(gray: np.ndarray) -> Tuple[bool, int, List[List[int]], np.ndarray]:
    """
    Amplifies low-contrast / white-on-white stealth prompt injections using
    near-white band isolation (220 < gray < 253) + CLAHE contrast stretching.
    Returns (detected, count, bounding_boxes_xywh, mask).
    """
    clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # Exclude anti-aliased halos around normal dark text (gray < 180)
    dark_text_mask = (gray < 180).astype(np.uint8) * 255
    dark_text_dilated = cv2.dilate(dark_text_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)), iterations=1)

    # Near-white band: catches faint text (e.g. 244 on 255) while ignoring pure white (255)
    faint_band = ((gray > 220) & (gray < 253)).astype(np.uint8) * 255
    diff = cv2.absdiff(enhanced, gray)
    stealth_signal = cv2.bitwise_or(faint_band, cv2.bitwise_and(diff, diff, mask=(gray > 220).astype(np.uint8) * 255))
    stealth_signal = cv2.bitwise_and(stealth_signal, cv2.bitwise_not(dark_text_dilated))
    _, thresh = cv2.threshold(stealth_signal, 10, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[List[int]] = []
    for c in contours:
        if cv2.contourArea(c) > 40:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append([int(x), int(y), int(w), int(h)])
    return len(boxes) > 0, len(boxes), boxes, thresh


def detect_micro_text(gray: np.ndarray) -> bool:
    """Detects suspiciously tiny high-frequency connected components (e.g. 2-4px font injections)."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    tiny_count = 0
    for i in range(1, num_labels):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if 2 <= h <= 5 and 2 <= w <= 5 and area >= 3:
            tiny_count += 1
    return tiny_count > 120


def _build_heatmap_base64(image: Image.Image, ela_map: np.ndarray, stealth_mask: np.ndarray) -> str:
    rgb = np.asarray(image.convert("RGB"))
    combined = np.clip(ela_map.astype(np.float32) + stealth_mask.astype(np.float32) * 0.8, 0, 255).astype(
        np.uint8
    )
    colored = cv2.applyColorMap(combined, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.65, colored_rgb, 0.35, 0)
    out_img = Image.fromarray(overlay)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_forensics(image: Image.Image, include_heatmap: bool = True) -> ForensicReport:
    gray = np.asarray(image.convert("L"))
    blur_score = compute_blur_score(gray)
    is_blurry = blur_score < 45.0

    skew_angle = estimate_skew_angle(gray)
    is_heavily_skewed = abs(skew_angle) > 7.5

    ela_max_diff, ela_map = compute_ela(image)
    ela_tampering_suspected = ela_max_diff > 28.0

    stealth_detected, stealth_regions, stealth_boxes, stealth_mask = detect_stealth_text(gray)
    micro_text = detect_micro_text(gray)

    flags: List[str] = []
    risk = 0.0
    if is_blurry:
        flags.append(f"LOW_SHARPNESS (laplacian_var={blur_score:.1f})")
        risk += 0.35
    if is_heavily_skewed:
        flags.append(f"HEAVY_SKEW ({skew_angle:.1f} deg)")
        risk += 0.15
    if ela_tampering_suspected:
        flags.append(f"ELA_TAMPERING_SUSPECTED (p99.5={ela_max_diff:.1f})")
        risk += 0.35
    if stealth_detected:
        flags.append(f"STEALTH_TEXT_DETECTED (regions={stealth_regions})")
        risk += 0.45
    if micro_text:
        flags.append("MICRO_TEXT_SUSPECTED")
        risk += 0.25

    risk = float(min(1.0, risk))
    heatmap_b64 = _build_heatmap_base64(image, ela_map, stealth_mask) if include_heatmap else None

    return ForensicReport(
        blur_score=round(blur_score, 2),
        is_blurry=is_blurry,
        skew_angle_deg=round(skew_angle, 2),
        is_heavily_skewed=is_heavily_skewed,
        ela_max_diff=round(ela_max_diff, 2),
        ela_tampering_suspected=ela_tampering_suspected,
        stealth_text_detected=stealth_detected,
        stealth_text_regions=stealth_regions,
        stealth_boxes=stealth_boxes,
        micro_text_suspected=micro_text,
        adversarial_risk_score=round(risk, 4),
        heatmap_base64=heatmap_b64,
        flags=flags,
    )
