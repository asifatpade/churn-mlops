"""Data loading and cleaning for the churn project.

Downloads the public IBM Telco Customer Churn dataset. If the machine is offline
(or --synthetic is passed) it generates a synthetic dataset with the same schema,
so the pipeline, tests and CI always run.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_PATH = Path("data/raw/telco_churn.csv")

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORIES: dict[str, list[str]] = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
CATEGORICAL = list(CATEGORIES)
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"


def make_synthetic(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Synthetic customers with a realistic churn signal (contract, tenure, price)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.choice(vals, size=n) for col, vals in CATEGORIES.items()})
    df["SeniorCitizen"] = rng.binomial(1, 0.16, n)
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = np.round(rng.uniform(18, 120, n), 2)
    df["TotalCharges"] = np.round(df["tenure"] * df["MonthlyCharges"] * rng.uniform(0.9, 1.1, n), 2)

    logit = (
        -1.0
        + 1.6 * (df["Contract"] == "Month-to-month")
        - 0.05 * df["tenure"]
        + 0.02 * (df["MonthlyCharges"] - 65)
        + 0.6 * (df["InternetService"] == "Fiber optic")
        + 0.5 * (df["PaymentMethod"] == "Electronic check")
        - 0.4 * (df["TechSupport"] == "Yes")
        + 0.3 * df["SeniorCitizen"]
    )
    p = 1 / (1 + np.exp(-logit))
    df[TARGET] = np.where(rng.random(n) < p, "Yes", "No")
    return df


def load_raw(synthetic: bool = False) -> pd.DataFrame:
    if synthetic:
        return make_synthetic()
    if RAW_PATH.exists():
        return pd.read_csv(RAW_PATH)
    try:
        df = pd.read_csv(DATA_URL)
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_PATH, index=False)
        log.info("Downloaded dataset to %s", RAW_PATH)
        return df
    except Exception as exc:  # offline, proxy, etc.
        log.warning("Download failed (%s); using synthetic data instead.", exc)
        return make_synthetic()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types, drop IDs, encode the target as 0/1. Pure function -> easy to test."""
    df = df.copy()
    df = df.drop(columns=["customerID"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df[TARGET] = (df[TARGET].astype(str).str.strip() == "Yes").astype(int)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df[FEATURES + [TARGET]]


def load_dataset(synthetic: bool = False) -> pd.DataFrame:
    return clean(load_raw(synthetic))
