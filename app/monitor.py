"""
monitor.py — Data drift detection.

A model is trained on a snapshot of the world. The world then moves on. Nothing
errors, nothing crashes — accuracy just quietly decays. Monitoring is how you
find out before the business does.

Two kinds of drift worth separating:
  DATA DRIFT    — the inputs change (customers get younger, prices rise).
  CONCEPT DRIFT — the input→output relationship changes (the same customer
                  profile now churns for a different reason).

This module detects data drift, which is the tractable one: you can measure it
without waiting for ground-truth labels. Concept drift needs labels, which in
churn arrive weeks late — that's why data drift is the early-warning signal.

Method: Population Stability Index (PSI), a banking-industry standard.
Rule of thumb:
    PSI < 0.10  no meaningful shift
    0.10 - 0.25 moderate shift, investigate
    PSI > 0.25  significant shift, consider retraining
"""

import numpy as np
import pandas as pd

from app.data import FEATURES


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index between two distributions.

    Bin the reference into deciles, then compare what fraction of each
    distribution lands in each bin. If the shapes match, PSI ≈ 0. The more
    mass has moved between bins, the higher the score.
    """
    # Use reference quantiles as bin edges, so bins are meaningful for the
    # distribution the model was actually trained on.
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0  # constant feature, nothing to compare

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    # convert to proportions; epsilon avoids div-by-zero and log(0)
    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(reference), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(current), 1), eps, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def classify(score: float) -> str:
    if score < 0.10:
        return "STABLE"
    if score < 0.25:
        return "MODERATE"
    return "SIGNIFICANT"


def check_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    """Compute PSI for every feature and summarise."""
    report = {}
    for f in FEATURES:
        score = psi(reference_df[f].values, current_df[f].values)
        report[f] = {"psi": round(score, 4), "status": classify(score)}

    drifted = [f for f, r in report.items() if r["status"] != "STABLE"]
    return {
        "features": report,
        "drifted_features": drifted,
        "retrain_recommended": any(
            r["status"] == "SIGNIFICANT" for r in report.values()
        ),
    }


def format_report(result: dict) -> str:
    lines = ["=" * 60, "DATA DRIFT REPORT", "=" * 60]
    lines.append(f"{'feature':<20}{'PSI':>10}  status")
    lines.append("-" * 60)
    for f, r in result["features"].items():
        lines.append(f"{f:<20}{r['psi']:>10.4f}  {r['status']}")
    lines.append("-" * 60)
    if result["retrain_recommended"]:
        lines.append("VERDICT: significant drift detected — retraining recommended.")
    elif result["drifted_features"]:
        lines.append("VERDICT: moderate drift — monitor closely.")
    else:
        lines.append("VERDICT: no meaningful drift.")
    lines.append("=" * 60)
    return "\n".join(lines)
