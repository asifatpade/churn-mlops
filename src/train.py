"""Train, compare and register a churn model.

    python -m src.train                 # real data (falls back to synthetic offline)
    python -m src.train --synthetic     # fully offline
    python -m src.train --no-mlflow     # skip experiment tracking

Steps: split -> compare 3 model families with stratified CV -> pick best by ROC-AUC
-> choose the decision threshold that maximises retention-campaign profit on
out-of-fold predictions (src/business.py) -> evaluate on a held-out test set
-> SHAP importance -> quality gate -> save artifacts (model, metrics, drift reference).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.business import CostModel, best_profit_threshold, business_report
from src.data import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_dataset
from src.explain import build_explainer, global_importance

log = logging.getLogger("train")
SEED = 42


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def candidate_models(pos_weight: float) -> dict:
    return {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=SEED, n_jobs=-1,
        ),
    }


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold that maximises F1 - churn is imbalanced, so 0.5 is rarely right."""
    grid = np.round(np.linspace(0.1, 0.9, 81), 2)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, proba, threshold) -> dict:
    pred = proba >= threshold
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
    }


def run(df: pd.DataFrame, out_dir: Path, use_mlflow: bool = True, min_auc: float = 0.75,
        cost_model: CostModel = CostModel()) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y = df[FEATURES], df[TARGET].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1) Model selection with out-of-fold predictions (no test-set leakage).
    results = {}
    for name, model in candidate_models(pos_weight).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        results[name] = {"cv_roc_auc": roc_auc_score(y_tr, oof), "oof": oof, "pipe": pipe}
        log.info("%-14s CV ROC-AUC = %.4f", name, results[name]["cv_roc_auc"])

    best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])
    best = results[best_name]
    # Two candidate thresholds from out-of-fold predictions; the profit one is deployed.
    f1_threshold = best_threshold(y_tr, best["oof"])
    threshold = best_profit_threshold(y_tr, best["oof"], X_tr["MonthlyCharges"], cost_model)

    # 2) Refit on all training data, evaluate once on the untouched test set.
    pipe = best["pipe"].fit(X_tr, y_tr)
    test_proba = pipe.predict_proba(X_te)[:, 1]
    test_metrics = evaluate(y_te, test_proba, threshold)
    business = business_report(
        y_te, test_proba, X_te["MonthlyCharges"],
        {"model_profit_threshold": threshold, "model_f1_threshold": f1_threshold}, cost_model)
    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    # 3) Explainability: global SHAP importance on the test set.
    background = pipe.named_steps["prep"].transform(X_tr.sample(min(100, len(X_tr)), random_state=SEED))
    explainer = build_explainer(pipe, background)
    importance = global_importance(pipe, explainer, X_te.sample(min(500, len(X_te)), random_state=SEED))

    metrics = {
        "model": best_name,
        "version": version,
        "threshold": threshold,
        "f1_threshold": f1_threshold,
        "cv_roc_auc": {n: round(r["cv_roc_auc"], 4) for n, r in results.items()},
        "test": {k: round(v, 4) for k, v in test_metrics.items()},
        "test_at_f1_threshold": {k: round(v, 4) for k, v in evaluate(y_te, test_proba, f1_threshold).items()},
        "business": business,
        "shap_importance": importance,
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }
    log.info("Best model: %s | test metrics: %s", best_name, metrics["test"])
    log.info("Profit per 1,000 customers: %s", business["per_1000_customers"])

    # 4) Save artifacts. reference.csv is the baseline for drift monitoring;
    #    the SHAP background lets the API rebuild the explainer without pickling it.
    joblib.dump({"pipeline": pipe, "threshold": threshold, "features": FEATURES, "version": version,
                 "shap_background": background}, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    X_tr.sample(min(2000, len(X_tr)), random_state=SEED).to_csv(out_dir / "reference.csv", index=False)

    if use_mlflow:
        try:
            import mlflow

            mlflow.set_experiment("churn")
            with mlflow.start_run(run_name=f"{best_name}-{version}"):
                mlflow.log_params({"model": best_name, "threshold": threshold, "n_train": len(X_tr)})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
                mlflow.log_metrics({f"cv_auc_{n}": r["cv_roc_auc"] for n, r in results.items()})
                mlflow.log_artifacts(str(out_dir))
        except Exception as exc:
            log.warning("MLflow logging skipped: %s", exc)

    # 5) Quality gate: CI fails instead of shipping a bad model.
    if test_metrics["roc_auc"] < min_auc:
        raise SystemExit(f"Quality gate failed: ROC-AUC {test_metrics['roc_auc']:.3f} < {min_auc}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use generated data (offline)")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--min-auc", type=float, default=0.75)
    ap.add_argument("--offer-cost", type=float, default=50.0, help="USD per retention offer")
    ap.add_argument("--success-rate", type=float, default=0.30, help="share of churners an offer keeps")
    ap.add_argument("--months-saved", type=float, default=12.0, help="revenue months per kept customer")
    args = ap.parse_args(argv)
    cm = CostModel(args.offer_cost, args.success_rate, args.months_saved)
    metrics = run(load_dataset(args.synthetic), Path(args.out), not args.no_mlflow, args.min_auc, cm)
    json.dump(metrics, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
