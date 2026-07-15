"""
data.py — Dataset generation and loading.

We generate a synthetic customer-churn dataset rather than downloading one.
Reasons: the repo stays self-contained (no network, no licensing questions),
and — more usefully — we control the data-generating process, which means we
can deliberately produce a DRIFTED version to test monitoring against.

The task: predict whether a customer churns, from five features.
"""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["tenure_months", "monthly_charges", "support_tickets",
            "usage_hours", "is_premium"]
TARGET = "churned"


def generate(n: int = 5000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    """
    Generate a synthetic churn dataset.

    drift=True shifts the input distribution — customers have shorter tenure,
    higher charges, and more support tickets. This simulates what happens in
    production when the world changes (a price rise, a new market segment)
    and is what the monitoring module is built to detect.
    """
    rng = np.random.default_rng(seed)

    if not drift:
        tenure = rng.gamma(shape=2.0, scale=12.0, size=n)
        charges = rng.normal(70, 20, size=n)
        tickets = rng.poisson(1.5, size=n)
    else:
        # shifted distribution: newer, pricier, unhappier customers
        tenure = rng.gamma(shape=1.2, scale=8.0, size=n)
        charges = rng.normal(95, 25, size=n)
        tickets = rng.poisson(3.0, size=n)

    usage = rng.normal(40, 15, size=n).clip(0)
    premium = rng.binomial(1, 0.3, size=n)

    # The true relationship: churn is driven by low tenure, high charges,
    # many tickets, low usage. Premium customers churn less.
    logit = (
        -0.06 * tenure
        + 0.03 * (charges - 70)
        + 0.45 * tickets
        - 0.02 * usage
        - 0.8 * premium
        + 0.5
    )
    prob = 1 / (1 + np.exp(-logit))
    churned = rng.binomial(1, prob)

    return pd.DataFrame({
        "tenure_months": tenure.round(1),
        "monthly_charges": charges.round(2),
        "support_tickets": tickets,
        "usage_hours": usage.round(1),
        "is_premium": premium,
        TARGET: churned,
    })


def write_datasets(out_dir: str = "data") -> None:
    """Write train/reference and a drifted production sample to disk."""
    Path(out_dir).mkdir(exist_ok=True)
    generate(5000, seed=42).to_csv(f"{out_dir}/train.csv", index=False)
    generate(1000, seed=7).to_csv(f"{out_dir}/reference.csv", index=False)
    generate(1000, seed=99, drift=True).to_csv(f"{out_dir}/production_drifted.csv", index=False)


def load(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV into (X, y)."""
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


if __name__ == "__main__":
    write_datasets()
    print("Wrote data/train.csv, data/reference.csv, data/production_drifted.csv")
