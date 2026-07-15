"""
train.py — Model training with MLflow experiment tracking.

The point of MLflow here: every training run records its parameters, metrics,
and the resulting model artifact. Three months from now, when someone asks
"why is the model in production the way it is?", the answer is a run ID, not
a guess.

Run:
    python -m app.train --model random_forest
    python -m app.train --model logistic_regression
    mlflow ui        # then open http://127.0.0.1:5000 to compare runs
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.data import load, FEATURES

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42
    ),
}


def build_pipeline(model_name: str) -> Pipeline:
    """
    Scaler + model in a single sklearn Pipeline.

    Why a Pipeline rather than scaling separately: the scaler is fitted on
    training data only and travels WITH the model. That prevents the classic
    production bug where serving code scales differently from training code —
    a form of train/serve skew.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MODELS[model_name]()),
    ])


def evaluate(pipe: Pipeline, X, y) -> dict[str, float]:
    """Compute the metrics we care about for a churn classifier."""
    preds = pipe.predict(X)
    probs = pipe.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "roc_auc": roc_auc_score(y, probs),
    }


def train(model_name: str = "random_forest", data_path: str = "data/train.csv",
          out_dir: str = "models") -> dict:
    X, y = load(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("churn-prediction")
    with mlflow.start_run(run_name=model_name) as run:
        pipe = build_pipeline(model_name)
        pipe.fit(X_train, y_train)

        metrics = evaluate(pipe, X_test, y_test)

        # --- what gets tracked ---
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("n_train", len(X_train))
        mlflow.log_param("features", ",".join(FEATURES))
        for k, v in pipe.named_steps["model"].get_params().items():
            mlflow.log_param(f"model__{k}", v)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model")

        # Also save locally so the serving container doesn't need MLflow.
        Path(out_dir).mkdir(exist_ok=True)
        joblib.dump(pipe, f"{out_dir}/model.joblib")
        meta = {
            "model_type": model_name,
            "run_id": run.info.run_id,
            "features": FEATURES,
            "metrics": metrics,
        }
        Path(f"{out_dir}/metadata.json").write_text(json.dumps(meta, indent=2))

        print(f"\nTrained {model_name}  (MLflow run {run.info.run_id[:8]})")
        for k, v in metrics.items():
            print(f"  {k:<10} {v:.4f}")
        print(f"\nSaved to {out_dir}/model.joblib")
        return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random_forest", choices=list(MODELS))
    parser.add_argument("--data", default="data/train.csv")
    args = parser.parse_args()
    train(args.model, args.data)
