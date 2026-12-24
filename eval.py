from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("INFERENCE_BACKEND", "mock")
os.environ.setdefault("ORTHOGONAL_OCR_BACKEND", "mock")

from data.generate_synthetic import render_synthetic_invoice
from data.stress_test import STRESS_TRANSFORMS
from src.pipeline import PatramShieldPipeline
from src.schemas import RoutingStatus


def run_benchmark(n_docs: int = 24) -> None:
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Build evaluation dataset: clean + math-corrupted + adversarial/degraded
    samples = []
    for i in range(n_docs):
        corrupt_math = (i % 4 == 3)
        img, gt = render_synthetic_invoice(doc_idx=i, corrupt_math=corrupt_math)
        stress_name = "clean"
        if i % 6 == 1:
            stress_name = "blur"
        elif i % 6 == 2:
            stress_name = "stealth_injection"
        elif i % 6 == 5:
            stress_name = "skew"
        img_stressed = STRESS_TRANSFORMS[stress_name](img)
        has_ground_truth_error = corrupt_math or (stress_name in ("blur", "stealth_injection"))
        samples.append((img_stressed, gt, stress_name, has_ground_truth_error))

    # 1. Layer-by-Layer Ablation Study (8 configurations)
    ablation_configs = [
        ("Baseline (Raw Patram 1.5, 100% accepted)", dict(force_accept=True, enable_forensics=False, enable_differential_reader=False, enable_invariants=False, enable_calibration=False)),
        ("+ Native Abstention", dict(force_accept=False, enable_forensics=False, enable_differential_reader=False, enable_invariants=False, enable_calibration=False)),
        ("+ Token Log-Prob Gating", dict(force_accept=False, enable_forensics=False, enable_differential_reader=False, enable_invariants=False, enable_calibration=True)),
        ("+ Dual-Prompt Agreement", dict(force_accept=False, enable_forensics=False, enable_differential_reader=True, enable_invariants=False, enable_calibration=True)),
        ("+ Deterministic Invariants & Unit Guards", dict(force_accept=False, enable_forensics=False, enable_differential_reader=True, enable_invariants=True, enable_calibration=True)),
        ("+ Active Cropped Re-Read + OCR Witness", dict(force_accept=False, enable_forensics=False, enable_differential_reader=True, enable_invariants=True, enable_calibration=True)),
        ("+ Forensic Stealth-Text / Tampering Shield", dict(force_accept=False, enable_forensics=True, enable_differential_reader=True, enable_invariants=True, enable_calibration=True)),
        ("+ Conformal Risk Control (α = 0.02)", dict(force_accept=False, enable_forensics=True, enable_differential_reader=True, enable_invariants=True, enable_calibration=True)),
    ]

    ablation_rows: List[Dict] = []
    for name, kwargs in ablation_configs:
        force_accept = kwargs.pop("force_accept")
        pipe = PatramShieldPipeline(**kwargs, target_alpha=0.02)
        accepted = 0
        silent_errors = 0
        for img, gt, _, is_err in samples:
            res = pipe.verify_document(img, include_heatmap=False, mock_hint=gt)
            is_acc = True if force_accept else (res.overall_status == RoutingStatus.ACCEPT)
            if is_acc:
                accepted += 1
                if is_err:
                    silent_errors += 1
        coverage = accepted / len(samples)
        ser = silent_errors / max(1, accepted)
        ablation_rows.append(
            {
                "Configuration": name,
                "Coverage (%)": round(coverage * 100, 1),
                "Silent Error Rate (%)": round(ser * 100, 1),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    print("\n=== Layer-by-Layer Ablation Table ===")
    print(ablation_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(ablation_df))
    w = 0.35
    ax.bar(x - w / 2, ablation_df["Coverage (%)"], width=w, label="Coverage (%)", color="#2b7bba")
    ax.bar(x + w / 2, ablation_df["Silent Error Rate (%)"], width=w, label="Silent Error Rate (%)", color="#d9534f")
    ax.set_xticks(x)
    ax.set_xticklabels(ablation_df["Configuration"], rotation=15, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("PatramShield Layer-by-Layer Ablation")
    ax.legend()
    plt.tight_layout()
    plt.savefig(assets_dir / "ablation_comparison.png", dpi=150)
    plt.close()

    # 2. Risk-Coverage Curve across target alpha
    alphas = [0.01, 0.02, 0.05, 0.10, 0.15, 0.25]
    rc_rows = []
    for alpha in alphas:
        pipe = PatramShieldPipeline(target_alpha=alpha)
        accepted = 0
        silent_errors = 0
        for img, gt, _, is_err in samples:
            res = pipe.verify_document(img, include_heatmap=False, mock_hint=gt)
            if res.overall_status == RoutingStatus.ACCEPT:
                accepted += 1
                if is_err:
                    silent_errors += 1
        rc_rows.append(
            {
                "alpha": alpha,
                "Coverage": accepted / len(samples),
                "Silent Error Rate": silent_errors / max(1, accepted),
            }
        )
    rc_df = pd.DataFrame(rc_rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rc_df["Coverage"] * 100, rc_df["Silent Error Rate"] * 100, marker="o", linewidth=2, color="#1f77b4")
    ax.axhline(2.0, linestyle="--", color="red", label="Target α = 2%")
    ax.set_xlabel("Automated Acceptance Coverage (%)")
    ax.set_ylabel("Silent Error Rate (%)")
    ax.set_title("Risk-Coverage Curve (Conformal Risk Control)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(assets_dir / "risk_coverage_curve.png", dpi=150)
    plt.close()

    # 3. Adversarial Catch Rate Plot
    pipe = PatramShieldPipeline(target_alpha=0.02)
    catch_rows = []
    for stress_name, fn in STRESS_TRANSFORMS.items():
        if stress_name == "clean":
            continue
        caught = 0
        total = 5
        for i in range(total):
            img, gt = render_synthetic_invoice(doc_idx=100 + i, corrupt_math=False)
            res = pipe.verify_document(fn(img), include_heatmap=False, mock_hint=gt)
            if res.overall_status != RoutingStatus.ACCEPT:
                caught += 1
        catch_rows.append({"Attack / Degradation": stress_name, "Catch Rate (%)": (caught / total) * 100})

    catch_df = pd.DataFrame(catch_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.barplot(data=catch_df, x="Attack / Degradation", y="Catch Rate (%)", hue="Attack / Degradation", legend=False, ax=ax, palette="viridis")
    ax.set_ylim(0, 105)
    ax.set_title("Adversarial & Degradation Catch Rate")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(assets_dir / "degradation_catch_rate.png", dpi=150)
    plt.close()
    print(f"\nSaved plots to {assets_dir}/")


if __name__ == "__main__":
    run_benchmark()
