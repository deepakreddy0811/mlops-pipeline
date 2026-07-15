"""
demo.py — Run the full pipeline end to end.

    1. generate the datasets
    2. train two models and compare them (tracked in MLflow)
    3. serve a prediction
    4. check for drift: stable data vs drifted data

Run:
    python demo.py
"""

import pandas as pd

from app.data import write_datasets, load
from app.train import train
from app.monitor import check_drift, format_report
import joblib


def main():
    print("\n[1/4] Generating datasets...")
    write_datasets()

    print("\n[2/4] Training and comparing models...\n")
    results = {}
    for name in ["logistic_regression", "random_forest"]:
        meta = train(name)
        results[name] = meta["metrics"]

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    metrics = list(next(iter(results.values())).keys())
    print(f"{'metric':<12}" + "".join(f"{n:>22}" for n in results))
    print("-" * 60)
    for m in metrics:
        print(f"{m:<12}" + "".join(f"{results[n][m]:>22.4f}" for n in results))
    print("=" * 60)

    print("\n[3/4] Serving a prediction from the saved model...\n")
    model = joblib.load("models/model.joblib")
    sample = pd.DataFrame([{
        "tenure_months": 2.0,       # brand new
        "monthly_charges": 110.0,   # expensive plan
        "support_tickets": 6,       # unhappy
        "usage_hours": 5.0,         # barely uses it
        "is_premium": 0,
    }])
    prob = model.predict_proba(sample)[0, 1]
    print(f"  High-risk customer profile -> churn probability {prob:.1%}")

    sample2 = pd.DataFrame([{
        "tenure_months": 48.0, "monthly_charges": 55.0, "support_tickets": 0,
        "usage_hours": 70.0, "is_premium": 1,
    }])
    prob2 = model.predict_proba(sample2)[0, 1]
    print(f"  Loyal customer profile     -> churn probability {prob2:.1%}")

    print("\n[4/4] Drift monitoring...\n")
    reference = pd.read_csv("data/reference.csv")

    print(">>> Control: reference vs a fresh sample from the SAME distribution")
    stable = pd.read_csv("data/train.csv").sample(1000, random_state=1)
    print(format_report(check_drift(reference, stable)))

    print("\n>>> Test: reference vs PRODUCTION data (distribution has shifted)")
    drifted = pd.read_csv("data/production_drifted.csv")
    print(format_report(check_drift(reference, drifted)))


if __name__ == "__main__":
    main()
