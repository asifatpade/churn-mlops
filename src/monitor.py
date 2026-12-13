"""Data-drift monitor: compares live requests with the training reference.

    python -m src.monitor            # writes reports/drift.json, exits 1 on drift

Uses the Population Stability Index (PSI) per feature:
    < 0.1 stable | 0.1-0.2 moderate shift | > 0.2 significant drift -> retrain
Schedule it (cron, GitHub Actions schedule, Cloud Scheduler) to get alerts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CATEGORICAL, NUMERIC

EPS = 1e-6


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + EPS
    c = np.histogram(cur, edges)[0] / len(cur) + EPS
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = set(ref.unique()) | set(cur.unique())
    r = ref.value_counts(normalize=True)
    c = cur.value_counts(normalize=True)
    return float(sum(
        (c.get(k, 0) + EPS - r.get(k, 0) - EPS) * np.log((c.get(k, 0) + EPS) / (r.get(k, 0) + EPS))
        for k in cats
    ))


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, threshold: float = 0.2) -> dict:
    scores = {col: psi_numeric(ref[col], cur[col]) for col in NUMERIC}
    scores |= {col: psi_categorical(ref[col], cur[col]) for col in CATEGORICAL}
    drifted = sorted(col for col, s in scores.items() if s > threshold)
    return {
        "n_reference": len(ref),
        "n_current": len(cur),
        "psi": {k: round(v, 4) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])},
        "drifted_features": drifted,
        "drift_detected": bool(drifted),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="artifacts/reference.csv")
    ap.add_argument("--current", default="logs/predictions.jsonl")
    ap.add_argument("--out", default="reports/drift.json")
    ap.add_argument("--min-rows", type=int, default=100)
    args = ap.parse_args(argv)

    ref = pd.read_csv(args.reference)
    cur = pd.read_json(args.current, lines=True)
    if len(cur) < args.min_rows:
        print(f"Only {len(cur)} logged predictions; need {args.min_rows} for a reliable check.")
        return
    report = drift_report(ref, cur)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["drift_detected"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
