"""FastAPI model server.

    uvicorn src.serve:app --reload
    open http://localhost:8000/docs

Every prediction is appended to logs/predictions.jsonl so src/monitor.py can
check for data drift against the training reference.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))

YesNo = Literal["Yes", "No"]
InternetDep = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDep
    OnlineBackup: InternetDep
    DeviceProtection: InternetDep
    TechSupport: InternetDep
    StreamingTV: InternetDep
    StreamingMovies: InternetDep
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {"json_schema_extra": {"example": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 191.0,
    }}}


class Driver(BaseModel):
    feature: str
    value: str | int | float
    impact: float
    direction: str


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    model_version: str
    drivers: list[Driver] | None = None  # top SHAP reasons, with ?explain=true


state: dict = {"requests": 0, "latency_ms_total": 0.0, "positives": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"No model at {MODEL_PATH}. Run `python -m src.train` first.")
    state["bundle"] = joblib.load(MODEL_PATH)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Churn Prediction API", version="1.0", lifespan=lifespan)


def _explainer():
    if "explainer" not in state:  # built on first use, then cached
        from src.explain import build_explainer

        state["explainer"] = build_explainer(state["bundle"]["pipeline"], state["bundle"]["shap_background"])
    return state["explainer"]


def _predict(customers: list[Customer], explain: bool = False) -> list[Prediction]:
    start = time.perf_counter()
    bundle = state["bundle"]
    rows = [c.model_dump() for c in customers]
    X = pd.DataFrame(rows)[bundle["features"]]
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    drivers = [None] * len(rows)
    if explain:
        from src.explain import top_drivers

        drivers = top_drivers(bundle["pipeline"], _explainer(), X)
    preds = [
        Prediction(churn_probability=round(float(p), 4), will_churn=bool(p >= bundle["threshold"]),
                   model_version=bundle["version"], drivers=d)
        for p, d in zip(proba, drivers)
    ]
    elapsed = (time.perf_counter() - start) * 1000
    state["requests"] += len(preds)
    state["latency_ms_total"] += elapsed
    state["positives"] += sum(p.will_churn for p in preds)
    ts = datetime.now(timezone.utc).isoformat()
    with LOG_PATH.open("a", encoding="utf-8") as f:
        for row, pred in zip(rows, preds):
            f.write(json.dumps({"ts": ts, **row, "proba": pred.churn_probability}) + "\n")
    return preds


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["bundle"]["version"]}


@app.post("/predict", response_model=Prediction, response_model_exclude_none=True)
def predict(customer: Customer, explain: bool = False):
    """Set ?explain=true to get the top 3 reasons (SHAP) behind the prediction."""
    return _predict([customer], explain)[0]


@app.post("/predict/batch", response_model=list[Prediction], response_model_exclude_none=True)
def predict_batch(customers: list[Customer], explain: bool = False):
    if not 1 <= len(customers) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 customers.")
    return _predict(customers, explain)


@app.get("/metrics")
def metrics():
    n = state["requests"]
    return {
        "predictions_served": n,
        "avg_latency_ms": round(state["latency_ms_total"] / n, 3) if n else None,
        "positive_rate": round(state["positives"] / n, 4) if n else None,
    }
