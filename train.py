"""Train, compare, and save a churn model; write metrics and charts to reports/."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "saas_customers.csv"
MODEL = ROOT / "models" / "churn_model.joblib"
REPORTS = ROOT / "reports"

CATEGORICAL = ["plan", "contract"]
NUMERIC = ["monthly_price", "tenure_months", "seats", "logins_last_30d", "days_since_last_login",
           "avg_session_minutes", "features_used", "support_tickets_90d", "payment_failures_6m"]
THRESHOLD = 0.5


def build(model) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main() -> None:
    df = pd.read_csv(DATA)
    X, y = df[CATEGORICAL + NUMERIC], df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {
        "Logistic Regression": build(LogisticRegression(max_iter=1000)),
        "Gradient Boosting": build(HistGradientBoostingClassifier(random_state=42)),
    }

    results, fitted, curves = {}, {}, {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= THRESHOLD).astype(int)
        results[name] = {
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
        }
        fitted[name], curves[name] = pipe, roc_curve(y_test, proba)
        print(f"{name:20s}", results[name])

    best = max(results, key=lambda n: results[n]["roc_auc"])
    best_pipe = fitted[best]
    print(f"\nBest model: {best}")

    MODEL.parent.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL)
    (REPORTS / "metrics.json").write_text(json.dumps(
        {"best_model": best, "threshold": THRESHOLD, "churn_rate": round(float(y.mean()), 4),
         "test_size": len(y_test), "results": results}, indent=2))

    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, _) in curves.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on held-out customers")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(REPORTS / "roc_curve.png", dpi=150); plt.close(fig)

    # Confusion matrix for the best model
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test, display_labels=["Stayed", "Churned"],
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"{best}: confusion matrix")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    # Permutation importance: how much AUC drops when a feature is shuffled
    imp = permutation_importance(best_pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42)
    order = imp.importances_mean.argsort()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([X.columns[i] for i in order], imp.importances_mean[order], color="#0f8b8d")
    ax.set(xlabel="Drop in ROC-AUC when shuffled", title="What drives churn predictions")
    fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=150); plt.close(fig)

    print(f"Saved model to {MODEL.relative_to(ROOT)} and charts to {REPORTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
