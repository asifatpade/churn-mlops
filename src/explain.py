"""SHAP explanations: why is *this* customer at risk, and which features matter overall?

One-hot encoding splits a feature like Contract into 3 columns; their SHAP values
are summed back so explanations talk about the original business features.
Values are in the model's raw output space (log-odds for linear models and XGBoost):
positive = pushes toward churn, negative = pushes away from churn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import CATEGORICAL, FEATURES


def build_explainer(pipeline, background: np.ndarray):
    import shap

    model = pipeline.named_steps["model"]
    return shap.Explainer(model, background)


def _column_map(names_out: list[str]) -> np.ndarray:
    """Index of the original feature for every transformed column."""
    owner = []
    for name in names_out:
        block, _, rest = name.partition("__")
        if block == "num":
            owner.append(FEATURES.index(rest))
        else:
            col = max((c for c in CATEGORICAL if rest.startswith(c + "_")), key=len)
            owner.append(FEATURES.index(col))
    return np.array(owner)


def feature_shap(pipeline, explainer, X: pd.DataFrame) -> np.ndarray:
    """SHAP values per original feature, shape (n_rows, len(FEATURES))."""
    prep = pipeline.named_steps["prep"]
    values = np.asarray(explainer(prep.transform(X[FEATURES])).values)
    if values.ndim == 3:  # some explainers return one slice per class
        values = values[..., 1]
    owner = _column_map(list(prep.get_feature_names_out()))
    out = np.zeros((values.shape[0], len(FEATURES)))
    for j, f in enumerate(owner):
        out[:, f] += values[:, j]
    return out


def top_drivers(pipeline, explainer, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
    contrib = feature_shap(pipeline, explainer, X)
    result = []
    for row, vals in zip(X[FEATURES].to_dict("records"), contrib):
        order = np.argsort(-np.abs(vals))[:k]
        result.append([
            {"feature": FEATURES[i], "value": getattr(row[FEATURES[i]], "item", lambda: row[FEATURES[i]])(),
             "impact": round(float(vals[i]), 4),
             "direction": "raises churn risk" if vals[i] > 0 else "lowers churn risk"}
            for i in order
        ])
    return result


def global_importance(pipeline, explainer, X: pd.DataFrame) -> dict[str, float]:
    mean_abs = np.abs(feature_shap(pipeline, explainer, X)).mean(axis=0)
    order = np.argsort(-mean_abs)
    return {FEATURES[i]: round(float(mean_abs[i]), 4) for i in order}
