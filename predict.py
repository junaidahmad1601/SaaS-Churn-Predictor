"""Score one customer from the command line.

Example:
    python src/predict.py --plan Pro --contract Monthly --tenure-months 4 \
        --logins-last-30d 3 --days-since-last-login 21 --payment-failures-6m 2
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"
PRICES = {"Starter": 29, "Pro": 79, "Business": 199}


def risk_band(p: float) -> str:
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def main() -> None:
    a = argparse.ArgumentParser(description="Predict churn risk for one customer.")
    a.add_argument("--plan", choices=PRICES, default="Pro")
    a.add_argument("--contract", choices=["Monthly", "Annual"], default="Monthly")
    a.add_argument("--tenure-months", type=int, default=12)
    a.add_argument("--seats", type=int, default=8)
    a.add_argument("--logins-last-30d", type=int, default=15)
    a.add_argument("--days-since-last-login", type=int, default=3)
    a.add_argument("--avg-session-minutes", type=float, default=22)
    a.add_argument("--features-used", type=int, default=5)
    a.add_argument("--support-tickets-90d", type=int, default=1)
    a.add_argument("--payment-failures-6m", type=int, default=0)
    args = a.parse_args()

    row = pd.DataFrame([{
        "plan": args.plan, "contract": args.contract, "monthly_price": PRICES[args.plan],
        "tenure_months": args.tenure_months, "seats": args.seats,
        "logins_last_30d": args.logins_last_30d, "days_since_last_login": args.days_since_last_login,
        "avg_session_minutes": args.avg_session_minutes, "features_used": args.features_used,
        "support_tickets_90d": args.support_tickets_90d, "payment_failures_6m": args.payment_failures_6m,
    }])
    p = float(joblib.load(MODEL).predict_proba(row)[0, 1])
    print(f"Churn probability: {p:.1%}")
    print(f"Risk level: {risk_band(p)}")


if __name__ == "__main__":
    main()
