"""
main.py — FastAPI service that serves the trained model.

Endpoints:
    GET  /health   — liveness + is the model loaded (what K8s probes hit)
    POST /predict  — single prediction
    POST /batch    — batch predictions
    GET  /metrics  — Prometheus-style metrics for scraping
    GET  /model    — which model is loaded, and its training metrics

Run:
    uvicorn app.main:app --reload
"""

import json
import time
from collections import deque
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.data import FEATURES

app = FastAPI(title="Churn Prediction API", version="1.0.0")

MODEL_PATH = Path("models/model.joblib")
META_PATH = Path("models/metadata.json")

_model = None
_meta: dict = {}

# --- lightweight in-process metrics ---------------------------------------
# Real deployments use prometheus_client. This keeps the dependency list
# short while exposing the same scrape format.
_stats = {"requests": 0, "errors": 0, "predictions_churn": 0}
_latencies: deque = deque(maxlen=1000)


class Customer(BaseModel):
    tenure_months: float = Field(..., ge=0, description="Months as a customer")
    monthly_charges: float = Field(..., ge=0)
    support_tickets: int = Field(..., ge=0)
    usage_hours: float = Field(..., ge=0)
    is_premium: int = Field(..., ge=0, le=1)


class BatchRequest(BaseModel):
    customers: list[Customer]


@app.on_event("startup")
def load_model():
    """Load the model once at startup, not per request."""
    global _model, _meta
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    if META_PATH.exists():
        _meta = json.loads(META_PATH.read_text())


@app.get("/health")
def health():
    """Liveness probe. Reports whether the model is actually loaded."""
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/model")
def model_info():
    if not _meta:
        raise HTTPException(503, "No model metadata. Run training first.")
    return _meta


@app.post("/predict")
def predict(customer: Customer):
    if _model is None:
        raise HTTPException(503, "Model not loaded. Run: python -m app.train")

    start = time.perf_counter()
    _stats["requests"] += 1
    try:
        df = pd.DataFrame([customer.model_dump()])[FEATURES]
        prob = float(_model.predict_proba(df)[0, 1])
        churn = bool(prob >= 0.5)
        if churn:
            _stats["predictions_churn"] += 1
        return {
            "churn": churn,
            "probability": round(prob, 4),
            "model_type": _meta.get("model_type", "unknown"),
        }
    except Exception as e:
        _stats["errors"] += 1
        raise HTTPException(500, str(e))
    finally:
        _latencies.append(time.perf_counter() - start)


@app.post("/batch")
def batch(req: BatchRequest):
    if _model is None:
        raise HTTPException(503, "Model not loaded.")
    _stats["requests"] += 1
    df = pd.DataFrame([c.model_dump() for c in req.customers])[FEATURES]
    probs = _model.predict_proba(df)[:, 1]
    return {
        "predictions": [
            {"churn": bool(p >= 0.5), "probability": round(float(p), 4)}
            for p in probs
        ]
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text exposition format — what a scraper reads."""
    avg_latency = sum(_latencies) / len(_latencies) if _latencies else 0.0
    lines = [
        "# HELP prediction_requests_total Total prediction requests.",
        "# TYPE prediction_requests_total counter",
        f"prediction_requests_total {_stats['requests']}",
        "# HELP prediction_errors_total Total failed requests.",
        "# TYPE prediction_errors_total counter",
        f"prediction_errors_total {_stats['errors']}",
        "# HELP predictions_churn_total Predictions of churn=True.",
        "# TYPE predictions_churn_total counter",
        f"predictions_churn_total {_stats['predictions_churn']}",
        "# HELP prediction_latency_seconds Mean latency over recent requests.",
        "# TYPE prediction_latency_seconds gauge",
        f"prediction_latency_seconds {avg_latency:.6f}",
        "# HELP model_loaded Whether a model is loaded.",
        "# TYPE model_loaded gauge",
        f"model_loaded {1 if _model else 0}",
    ]
    return "\n".join(lines) + "\n"


@app.get("/")
def root():
    return {"service": "churn-prediction", "docs": "/docs"}
