"""Confidence / margin-based abstention helpers (industrial reject option)."""

from __future__ import annotations

from typing import Mapping

DEFAULT_ABSTAIN_THRESHOLD = 0.55
DEFAULT_MIN_MARGIN = 0.10


def apply_abstain(
    scores: Mapping[str, float],
    threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict:
    """
    Abstain if confidence is low OR the top-two margin is too thin.

    Industry systems prefer 'no alarm' over a forced wrong class when unsure.
    """
    if not scores:
        return {
            "predicted_label": "abstain",
            "confidence": 0.0,
            "abstained": True,
            "margin": 0.0,
            "threshold": float(threshold),
            "min_margin": float(min_margin),
            "reason": "empty_scores",
        }
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_p = ordered[0]
    second_p = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = float(top_p - second_p)
    low_conf = float(top_p) < float(threshold)
    thin_margin = margin < float(min_margin)
    abstained = low_conf or thin_margin
    reason = None
    if abstained:
        if low_conf and thin_margin:
            reason = "low_confidence_and_margin"
        elif low_conf:
            reason = "low_confidence"
        else:
            reason = "thin_margin"
    return {
        "predicted_label": "abstain" if abstained else top_label,
        "confidence": float(top_p),
        "abstained": abstained,
        "margin": margin,
        "threshold": float(threshold),
        "min_margin": float(min_margin),
        "reason": reason,
    }


def selective_metrics(
    true_labels: list[str],
    scores_list: list[Mapping[str, float]],
    threshold: float,
    min_margin: float = DEFAULT_MIN_MARGIN,
    healthy_label: str = "healthy",
) -> dict:
    """Coverage, accuracy-when-deciding, and healthy false-alarm rate."""
    decided = 0
    correct = 0
    healthy_total = 0
    healthy_false_alarm = 0
    fault_miss = 0
    fault_total = 0
    for true, scores in zip(true_labels, scores_list):
        decision = apply_abstain(scores, threshold=threshold, min_margin=min_margin)
        pred = decision["predicted_label"]
        is_healthy = true == healthy_label
        if is_healthy:
            healthy_total += 1
        else:
            fault_total += 1
        if pred == "abstain":
            continue
        decided += 1
        if pred == true:
            correct += 1
        if is_healthy and pred != healthy_label:
            healthy_false_alarm += 1
        if (not is_healthy) and pred == healthy_label:
            fault_miss += 1
    n = len(true_labels)
    return {
        "n": n,
        "threshold": threshold,
        "min_margin": min_margin,
        "coverage": decided / n if n else None,
        "selective_accuracy": correct / decided if decided else None,
        "n_decided": decided,
        "n_abstain": n - decided,
        "healthy_false_alarm_rate": (
            healthy_false_alarm / healthy_total if healthy_total else None
        ),
        "fault_missed_as_healthy_rate": (
            fault_miss / fault_total if fault_total else None
        ),
        "healthy_false_alarms": healthy_false_alarm,
        "fault_misses": fault_miss,
    }
