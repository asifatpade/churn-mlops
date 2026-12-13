"""Turn churn probabilities into money: choose the decision threshold that maximises
the profit of a retention campaign, instead of an abstract metric like F1.

For every customer we target with a retention offer:
    real churner  -> success_rate x months_saved x MonthlyCharges  -  offer_cost
    not a churner -> -offer_cost  (we paid for an offer they didn't need)
Customers we don't target cost nothing (and churners among them are simply lost).

The default numbers are stated assumptions; change them with train.py flags or
ask the business for real ones. The dataset's charges are in USD.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    offer_cost: float = 50.0     # discount + agent time per offer, USD
    success_rate: float = 0.30   # share of real churners the offer keeps
    months_saved: float = 12.0   # extra months of revenue from a kept customer


def campaign_profit(y, proba, monthly, threshold: float, cm: CostModel) -> float:
    target = np.asarray(proba) >= threshold
    value_if_churner = cm.success_rate * cm.months_saved * np.asarray(monthly)
    gain = np.asarray(y) * value_if_churner - cm.offer_cost
    return float(np.sum(np.where(target, gain, 0.0)))


def best_profit_threshold(y, proba, monthly, cm: CostModel) -> float:
    grid = np.round(np.linspace(0.02, 0.98, 97), 2)  # round before choosing, not after
    profits = [campaign_profit(y, proba, monthly, t, cm) for t in grid]
    return float(grid[int(np.argmax(profits))])


def business_report(y, proba, monthly, thresholds: dict[str, float], cm: CostModel) -> dict:
    """Profit per 1,000 customers for each strategy, so they can be compared."""
    y, proba = np.asarray(y), np.asarray(proba)
    scale = 1000 / len(y)
    strategies = {name: t for name, t in thresholds.items()}
    strategies["target_everyone"] = 0.0
    report = {"assumptions": asdict(cm), "per_1000_customers": {}}
    for name, t in strategies.items():
        target = proba >= t
        report["per_1000_customers"][name] = {
            "threshold": round(t, 2),
            "profit_usd": round(campaign_profit(y, proba, monthly, t, cm) * scale),
            "customers_targeted": round(int(target.sum()) * scale),
            "churners_reached_pct": round(float(target[y == 1].mean()) * 100, 1),
        }
    return report
