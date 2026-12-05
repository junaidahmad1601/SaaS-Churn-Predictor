"""Create a synthetic SaaS customer dataset with a realistic churn pattern.

Churn is driven by usage, support, billing, and contract signals, plus random
noise, so a model can learn real structure without ever seeing a perfect rule.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 6000
PRICES = {"Starter": 29, "Pro": 79, "Business": 199}
OUT = Path(__file__).resolve().parents[1] / "data" / "saas_customers.csv"


def build_dataset(n: int = N_CUSTOMERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    plan = rng.choice(list(PRICES), size=n, p=[0.55, 0.33, 0.12])
    contract = np.where(rng.random(n) < np.where(plan == "Starter", 0.15, 0.4), "Annual", "Monthly")
    tenure = rng.integers(1, 49, size=n)
    seats = np.where(plan == "Starter", rng.integers(1, 4, n),
             np.where(plan == "Pro", rng.integers(3, 16, n), rng.integers(10, 80, n)))
    logins = np.clip(rng.normal(np.select([plan == "Starter", plan == "Pro"], [10, 18], 28), 8), 0, None).round()
    last_login_gap = np.clip(rng.exponential(np.where(logins > 12, 3, 9)), 0, 60).round()
    session_min = np.clip(rng.normal(22, 8, n), 3, None).round(1)
    features_used = np.clip(rng.normal(np.select([plan == "Starter", plan == "Pro"], [3, 5], 7), 2), 1, 10).round()
    tickets = rng.poisson(np.where(plan == "Business", 2.2, 1.0))
    payment_failures = rng.poisson(np.where(contract == "Monthly", 0.35, 0.08))

    # Hidden churn mechanism (log-odds), then noise is added by sampling.
    z = (
        -1.0
        - 0.045 * tenure
        - 0.07 * (logins - 15)
        + 0.06 * last_login_gap
        - 0.25 * (features_used - 4)
        + 0.30 * tickets
        + 0.85 * payment_failures
        + np.where(contract == "Monthly", 0.9, -0.6)
        + np.where(plan == "Starter", 0.4, np.where(plan == "Business", -0.5, 0.0))
        - 0.012 * session_min
    )
    prob = 1 / (1 + np.exp(-z))
    churned = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "plan": plan,
        "monthly_price": [PRICES[p] for p in plan],
        "contract": contract,
        "tenure_months": tenure,
        "seats": seats,
        "logins_last_30d": logins.astype(int),
        "days_since_last_login": last_login_gap.astype(int),
        "avg_session_minutes": session_min,
        "features_used": features_used.astype(int),
        "support_tickets_90d": tickets,
        "payment_failures_6m": payment_failures,
        "churned": churned,
    })


if __name__ == "__main__":
    df = build_dataset()
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} customers to {OUT}")
    print(f"Churn rate: {df['churned'].mean():.1%}")
