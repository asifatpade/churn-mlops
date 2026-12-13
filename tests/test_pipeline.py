"""End-to-end tests: data cleaning, training, API, and drift detection.
Run from the project root:  pytest -q
"""
import importlib
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data import FEATURES, TARGET, clean, make_synthetic
from src.monitor import drift_report
from src.train import run


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metrics = run(clean(make_synthetic(n=2000)), out, use_mlflow=False, min_auc=0.6)
    return out, metrics


def test_clean_handles_blank_total_charges():
    raw = make_synthetic(n=10)
    raw["TotalCharges"] = raw["TotalCharges"].astype(object)  # real CSV has blanks as " "
    raw.loc[0, "TotalCharges"] = " "
    df = clean(raw)
    assert df["TotalCharges"].dtype.kind == "f"
    assert set(df[TARGET].unique()) <= {0, 1}
    assert list(df.columns) == FEATURES + [TARGET]


def test_training_passes_quality_gate(trained):
    out, metrics = trained
    assert metrics["test"]["roc_auc"] > 0.6
    assert (out / "model.joblib").exists() and (out / "reference.csv").exists()


def test_api_predicts(trained, tmp_path, monkeypatch):
    out, _ = trained
    monkeypatch.setenv("MODEL_PATH", str(out / "model.joblib"))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "preds.jsonl"))
    import src.serve as serve
    importlib.reload(serve)  # pick up the env vars

    example = serve.Customer.model_config["json_schema_extra"]["example"]
    with TestClient(serve.app) as client:
        assert client.get("/health").status_code == 200
        r = client.post("/predict", json=example)
        assert r.status_code == 200
        assert 0 <= r.json()["churn_probability"] <= 1
        assert "drivers" not in r.json()
        explained = client.post("/predict?explain=true", json=example).json()
        assert len(explained["drivers"]) == 3
        assert {d["feature"] for d in explained["drivers"]} <= set(FEATURES)
        bad = {**example, "tenure": -5}
        assert client.post("/predict", json=bad).status_code == 422
        assert client.get("/metrics").json()["predictions_served"] == 2
    logged = [json.loads(l) for l in (tmp_path / "preds.jsonl").read_text().splitlines()]
    assert len(logged) == 2


def test_profit_threshold_beats_extremes():
    import numpy as np

    from src.business import CostModel, best_profit_threshold, campaign_profit

    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, 2000)
    proba = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.15, 2000), 0, 0.95)
    monthly = rng.uniform(20, 120, 2000)
    cm = CostModel()
    t = best_profit_threshold(y, proba, monthly, cm)
    best = campaign_profit(y, proba, monthly, t, cm)
    assert best >= campaign_profit(y, proba, monthly, 0.0, cm)   # target everyone
    assert best >= 0.0                                           # target no one
    # an offer that never works should never be worth sending
    useless = CostModel(success_rate=0.0)
    t0 = best_profit_threshold(y, proba, monthly, useless)
    assert campaign_profit(y, proba, monthly, t0, useless) == 0.0  # i.e. target no one


def test_metrics_include_business_and_shap(trained):
    _, metrics = trained
    assert "model_profit_threshold" in metrics["business"]["per_1000_customers"]
    assert list(metrics["shap_importance"]) and set(metrics["shap_importance"]) <= set(FEATURES)


def test_drift_detected_when_distribution_shifts():
    ref = make_synthetic(n=2000, seed=1)
    same = make_synthetic(n=2000, seed=2)
    shifted = same.copy()
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] * 1.8
    shifted["Contract"] = "Month-to-month"
    assert not drift_report(ref, same)["drift_detected"]
    report = drift_report(ref, shifted)
    assert {"MonthlyCharges", "Contract"} <= set(report["drifted_features"])
