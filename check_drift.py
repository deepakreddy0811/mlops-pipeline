"""
check_drift.py — CLI for the drift monitor.

In production this runs on a schedule (cron / Airflow / a K8s CronJob) against
the last N days of live traffic, and pages someone or opens a retraining PR
when drift crosses the threshold.

Examples:
    python check_drift.py
    python check_drift.py --current data/production_drifted.csv
    python check_drift.py --current data/production_drifted.csv --fail-on-drift

--fail-on-drift exits 1, which is what lets a scheduler treat drift as an alert.
"""

import argparse
import json
import sys

import pandas as pd

from app.monitor import check_drift, format_report


def main():
    parser = argparse.ArgumentParser(description="Check for data drift.")
    parser.add_argument("--reference", default="data/reference.csv",
                        help="the distribution the model was trained on")
    parser.add_argument("--current", default="data/production_drifted.csv",
                        help="recent production data to compare")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="write the report to a JSON file")
    parser.add_argument("--fail-on-drift", action="store_true",
                        help="exit 1 if significant drift is found")
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)
    result = check_drift(reference, current)

    print(format_report(result))

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nWrote {args.json_out}")

    if args.fail_on_drift and result["retrain_recommended"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
