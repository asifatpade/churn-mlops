# Customer Churn Prediction — End-to-End MLOps Pipeline

Predicts which telecom customers are likely to cancel, served as a production REST API
with experiment tracking, CI/CD, a quality gate, containerised cloud deployment and drift monitoring.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

**Highlights:** 0.842 test ROC-AUC · profit-optimised decision threshold (+88% projected campaign profit) ·
per-prediction SHAP explanations · CI quality gate · PSI drift monitoring.

## Architecture

```
 data.py ──► train.py ──────────────► artifacts/ ──► serve.py (FastAPI, Docker) ──► Cloud Run / App Runner / Azure Container Apps
  download    • 3 model families, 5-fold CV   model.joblib          │ /predict  /predict/batch  /health  /metrics
  clean       • threshold tuned for F1        metrics.json          ▼
  validate    • held-out test + quality gate  reference.csv   logs/predictions.jsonl ──► monitor.py (PSI drift) ──► retrain
              • profit-optimal threshold      (+ ?explain=true → SHAP reasons per customer)
              • SHAP importance, MLflow
```

## Run it

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train                 # downloads IBM Telco data, trains, saves artifacts/
pytest -q                           # tests: cleaning, training, API validation, drift
uvicorn src.serve:app --reload      # http://localhost:8000/docs
mlflow ui                           # compare runs at http://localhost:5000
python -m src.monitor               # drift report after some traffic
```

## Deploy to the cloud (pick one)

```bash
# Google Cloud Run
gcloud run deploy churn-api --source . --region asia-south1 --allow-unauthenticated
# AWS: push the image to ECR, then create an App Runner service from it
# Azure: az containerapp up --name churn-api --source .
```

## Design decisions

| Decision | Why |
|---|---|
| Model choice by **cross-validated ROC-AUC**, test set touched once | avoids optimistic, leaky estimates |
| **Threshold chosen by campaign profit** on out-of-fold predictions | business cost of errors is asymmetric; F1 ignores money |
| SHAP explanations per prediction | retention agents need a reason to act on, not just a score |
| `class_weight` / `scale_pos_weight` | handle class imbalance without resampling |
| Whole preprocessing inside one sklearn `Pipeline` | identical transforms at train and serve time, no training/serving skew |
| Strict Pydantic schema | bad requests get a 422, never a silent wrong prediction |
| **Quality gate** in CI | a worse model can't be shipped automatically |
| **PSI drift monitor** on logged requests | tells you *when* to retrain |

## Results

IBM Telco dataset (7,043 customers; 5,634 train / 1,409 test), 5-fold stratified CV:

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression (selected)** | **0.8455** |
| Random Forest | 0.8446 |
| XGBoost | 0.8418 |

Held-out test set (selected model, deployed profit threshold 0.49): **ROC-AUC 0.842 · PR-AUC 0.633 · Recall 0.794 · Precision 0.499 · F1 0.613**

Finding: on this small tabular dataset, a well-regularised linear model matches tree ensembles,
so the simpler, more explainable model wins.

### Business impact: choosing the threshold by profit, not F1

The threshold decides who gets a retention offer. [`src/business.py`](src/business.py) picks it by maximising campaign profit,
under stated assumptions: each offer costs $50, it keeps 30% of real churners, and a kept customer pays 12 more months.
Change these with `--offer-cost`, `--success-rate` and `--months-saved`.

Test set, scaled to 1,000 customers:

| Strategy | Threshold | Customers targeted | Churners reached | **Profit** |
|---|---|---|---|---|
| Target everyone (no model) | – | 1,000 | 100% | $19,534 |
| Model, F1-optimal threshold | 0.60 | 347 | 70.6% | $34,662 |
| **Model, profit-optimal threshold (deployed)** | **0.49** | **422** | **79.4%** | **$36,707** |

The model nearly **doubles campaign profit compared with no model (+88%)**. Choosing the threshold by profit instead of F1
adds another **$2,045 per 1,000 customers**: a missed churner costs much more than one unnecessary offer, so it pays to cast a slightly wider net.

### Explainability (SHAP)

`POST /predict?explain=true` returns the top 3 reasons behind each prediction:

```json
{"churn_probability": 0.895, "will_churn": true, "drivers": [
  {"feature": "tenure",          "value": 2,             "impact":  1.40, "direction": "raises churn risk"},
  {"feature": "MonthlyCharges",  "value": 95.5,          "impact": -0.70, "direction": "lowers churn risk"},
  {"feature": "InternetService", "value": "Fiber optic", "impact":  0.62, "direction": "raises churn risk"}]}
```

Global importance (mean |SHAP|, test set): **tenure** 1.03 › InternetService 0.59 › MonthlyCharges 0.59 › Contract 0.54 › TotalCharges 0.42.
New customers on fiber and month-to-month contracts are the highest risk.

A note on the MonthlyCharges sign above: on its own, a high bill raises churn, but MonthlyCharges is
strongly correlated with TotalCharges and InternetService, so the linear model shares credit between them.
**SHAP explains the model, not causality.** Correlated features need to be read together.

## Extensions

- Hyperparameter search with Optuna, logged to MLflow
- Uplift modelling: target customers the offer actually *changes*, not just likely churners
- Scheduled retraining when `monitor.py` reports drift (GitHub Actions `schedule:`)
- Swap to a managed platform: SageMaker / Vertex AI / Azure ML endpoints
