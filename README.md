# MLOps Pipeline — Churn Prediction

An end-to-end ML pipeline: training with experiment tracking, a containerised serving API, and drift monitoring that detects when production data has moved away from what the model was trained on.

Built with **scikit-learn, MLflow, FastAPI, and Docker**.

---

## Why

Training a model is the short part. The long part is everything after: knowing which run produced the artifact in production, serving it without train/serve skew, and noticing when it quietly stops working. Models don't fail loudly — accuracy decays as the world moves on, and nothing throws an exception. This pipeline covers that lifecycle rather than stopping at `model.fit()`.

---

## Pipeline

```
data → train (MLflow tracked) → model.joblib → FastAPI → Docker
                                     ↑                      ↓
                                  retrain ←─── drift monitor ← production data
```

---

## Quickstart

```bash
pip install -r requirements.txt

python demo.py          # full pipeline: train, compare, predict, check drift
```

Or step by step:

```bash
python -m app.data                              # generate datasets
python -m app.train --model random_forest       # train (logged to MLflow)
mlflow ui                                       # compare runs at :5000
uvicorn app.main:app --reload                   # serve at :8000/docs
python check_drift.py --current data/production_drifted.csv
```

---

## Serving

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months":2,"monthly_charges":110,"support_tickets":6,"usage_hours":5,"is_premium":0}'

# {"churn":true,"probability":0.8154,"model_type":"random_forest"}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe — reports whether the model is loaded |
| `POST /predict` | Single prediction |
| `POST /batch` | Batch predictions |
| `GET /metrics` | Prometheus-format metrics |
| `GET /model` | Loaded model type, MLflow run ID, training metrics |

Docker:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## Drift monitoring

Drift is measured per-feature with **Population Stability Index** (PSI), the banking-industry standard: `<0.10` stable, `0.10–0.25` moderate, `>0.25` significant.

Validated both ways — against a fresh sample from the training distribution (should stay quiet) and against shifted production data (should fire):

```
CONTROL — same distribution                TEST — shifted production data
feature              PSI  status           feature              PSI  status
tenure_months     0.0172  STABLE           tenure_months     1.1951  SIGNIFICANT
monthly_charges   0.0104  STABLE           monthly_charges   1.1985  SIGNIFICANT
support_tickets   0.0055  STABLE           support_tickets   1.0013  SIGNIFICANT
usage_hours       0.0241  STABLE           usage_hours       0.0354  STABLE
is_premium        0.0026  STABLE           is_premium        0.0000  STABLE
VERDICT: no meaningful drift               VERDICT: retraining recommended
```

The drifted dataset shifts exactly three features (tenure, charges, tickets). The monitor flags those three and leaves the other two alone — no false positives on the control, no false negatives on the test.

As a scheduled job, `--fail-on-drift` exits `1` so a scheduler can treat drift as an alert:

```bash
python check_drift.py --current data/recent.csv --fail-on-drift
```

---

## Results worth reading carefully

```
metric         logistic_regression         random_forest
accuracy                    0.7550                0.7490
precision                   0.6225                0.6115
recall                      0.3333                0.3014
f1                          0.4342                0.4038
roc_auc                     0.7547                0.7329
```

**Accuracy is nearly worthless on this dataset.** The churn rate is 28%, so a model that predicts "nobody churns" scores 0.72 while being completely useless. The 0.75 above is barely better than that baseline. ROC AUC and recall are the numbers that mean something here.

**Recall is low (0.30) at the default threshold.** The model misses most churners. That's a threshold problem, not a model problem — 0.5 is an arbitrary cut point, and for churn the cost of missing a leaver (lost revenue) far exceeds the cost of a false alarm (a retention email). Tuning the threshold against those costs is the fix.

**The simpler model wins.** Logistic regression edges out random forest on ROC AUC. That's expected once you look at the data-generating process: churn is a logistic function of the features, so the linear model matches the true structure and the forest just adds variance. Reaching for the more complex model by default is a habit worth resisting.

---

## Design decisions

**Scaler inside the sklearn Pipeline.** The scaler is fitted on training data only and travels with the model in the same artifact. Scaling separately at serving time is how train/serve skew happens — the serving code drifts from the training code and nobody notices until the predictions are subtly wrong.

**PSI rather than a KS test.** PSI is binned and bounded, gives an interpretable magnitude, and has industry-standard thresholds. A KS test on large samples returns significance for shifts too small to matter — statistically significant, practically irrelevant.

**Data drift, not concept drift.** Data drift is measurable without labels. Concept drift needs ground truth, which for churn arrives weeks later. That lag is exactly why input drift is the early-warning signal — it's the part you can see today.

**Model loaded once at startup.** Not per request. The `/health` probe reports whether the load actually succeeded, so an orchestrator can pull a broken pod out of rotation rather than serving 500s.

**Non-root container, multi-stage build.** Dependencies compile in a builder layer and the runtime ships without them. Running as root is a standard security finding and costs nothing to avoid.

**Synthetic data on purpose.** The repo is self-contained, and controlling the data-generating process is what makes the drift monitor testable — you can't validate a detector without knowing the ground truth about what shifted.

---

## Project structure

```
mlops-pipeline/
├── app/
│   ├── data.py       # dataset generation (incl. a deliberately drifted set)
│   ├── train.py      # training + MLflow tracking
│   ├── monitor.py    # PSI drift detection
│   └── main.py       # FastAPI serving + /metrics
├── demo.py           # full pipeline end to end
├── check_drift.py    # drift CLI (schedulable, --fail-on-drift)
├── Dockerfile        # multi-stage, non-root
└── requirements.txt
```

---

## Roadmap

- Tune the decision threshold against the real cost asymmetry rather than defaulting to 0.5
- Handle class imbalance (class weights, resampling) and re-measure recall
- MLflow Model Registry with staging/production promotion
- Trigger retraining automatically from the drift job
- Ship `/metrics` to a real Prometheus + Grafana stack
- Add prediction drift monitoring — the output distribution shifting is its own signal
