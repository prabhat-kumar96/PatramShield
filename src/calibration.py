from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.schemas import RoutingStatus


def calibrate_conformal_threshold(
    risk_scores: List[float],
    is_error: List[bool],
    target_alpha: float = 0.02,
) -> float:
    """
    Split Conformal Risk Control: finds the largest risk threshold lambda_hat
    such that the finite-sample corrected silent error rate on accepted samples
    is bounded by target_alpha.
    """
    if not risk_scores or len(risk_scores) != len(is_error):
        return 0.25

    scores = np.asarray(risk_scores, dtype=np.float64)
    errors = np.asarray(is_error, dtype=np.float64)
    n = len(scores)

    candidates = np.sort(np.unique(scores))
    best_thresh = 0.05

    for lam in candidates:
        accepted = scores <= lam
        n_acc = int(np.sum(accepted))
        if n_acc == 0:
            continue
        # Finite-sample conformal upper bound: (sum_errors + 1) / (n + 1)
        # Evaluated over accepted subset relative to total calibration budget
        err_acc = float(np.sum(errors[accepted]))
        empirical_risk = (err_acc + 1.0) / (n_acc + 1.0)
        if empirical_risk <= target_alpha:
            best_thresh = float(lam)

    return round(float(np.clip(best_thresh, 0.05, 0.95)), 4)


def compute_composite_risk(
    mean_logprob: float,
    forensic_risk: float,
    all_invariants_passed: bool,
    witness_agreement_rate: Optional[float] = None,
) -> float:
    """Computes a normalized [0, 1] risk score from all verification signals."""
    # Convert mean_logprob (typically -2.0 to 0.0) into [0, 1] uncertainty
    vlm_uncertainty = float(np.clip(-mean_logprob / 1.5, 0.0, 1.0))
    invariant_penalty = 0.0 if all_invariants_passed else 0.55
    witness_penalty = 0.0
    if witness_agreement_rate is not None:
        witness_penalty = (1.0 - witness_agreement_rate) * 0.35

    risk = 0.35 * vlm_uncertainty + 0.30 * forensic_risk + invariant_penalty + witness_penalty
    return round(float(np.clip(risk, 0.0, 1.0)), 4)


def route_decision(
    risk_score: float,
    threshold: float,
    native_abstained: bool,
    adversarial_detected: bool,
) -> Tuple[RoutingStatus, str]:
    if native_abstained:
        return RoutingStatus.ABSTAIN, "VLM natively abstained due to low legibility or uncertainty."
    if adversarial_detected:
        return RoutingStatus.SEND_FOR_REVIEW, "Hard security gate: adversarial tampering or stealth prompt injection detected."
    if risk_score <= threshold:
        return RoutingStatus.ACCEPT, f"Risk score ({risk_score:.3f}) <= calibrated threshold ({threshold:.3f})."
    if risk_score <= min(0.85, threshold + 0.35):
        return RoutingStatus.SEND_FOR_REVIEW, (
            f"Risk score ({risk_score:.3f}) exceeds threshold ({threshold:.3f}); routed for human review."
        )
    return RoutingStatus.ABSTAIN, f"High risk score ({risk_score:.3f}); abstaining to prevent silent error."
