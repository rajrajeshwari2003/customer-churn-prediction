"""Train, compare and save churn models.

Run from the project root:  python -m src.churn.train
Outputs: models/churn_model.joblib, reports/metrics.json, reports/model_comparison.csv, reports/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from xgboost import XGBClassifier

from .explain import make_explainer, shap_values
from .features import build_preprocessor, load_raw, prepare, split_xy

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "telco_churn.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42


def candidates() -> dict[str, tuple[object, dict, bool]]:
    """name -> (estimator, param grid, scale numeric features?)"""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"clf__C": [0.03, 0.1, 0.3, 1.0]},
            True,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [300], "clf__max_depth": [6, 10], "clf__min_samples_leaf": [5, 20]},
            False,
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [3, 4],
             "clf__learning_rate": [0.03, 0.08], "clf__subsample": [0.8]},
            False,
        ),
        "Gradient Boosting (HistGB)": (
            HistGradientBoostingClassifier(random_state=SEED),
            {"clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1], "clf__max_iter": [200]},
            False,
        ),
    }


def make_pipeline(estimator, scale: bool) -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor(scale=scale)),
        ("smote", SMOTE(random_state=SEED)),
        ("clf", estimator),
    ])


def scores(y, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
        "f1": round(f1_score(y, pred), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
    }


def capture_at_top(y, proba, frac=0.2) -> float:
    """Share of all churners found if retention calls go to the top `frac` riskiest customers."""
    n = int(len(y) * frac)
    top = np.argsort(-proba)[:n]
    return float(np.asarray(y)[top].sum() / np.asarray(y).sum())


def best_threshold(y, proba) -> float:
    grid = np.linspace(0.2, 0.8, 61)
    f1s = [f1_score(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = prepare(load_raw(DATA))
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name, (est, grid, scale) in candidates().items():
        search = GridSearchCV(make_pipeline(est, scale), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        fitted[name] = search
        rows.append({"model": name, "cv_roc_auc": round(search.best_score_, 4),
                     "best_params": json.dumps(search.best_params_)})
        print(f"{name:28s} CV ROC-AUC = {search.best_score_:.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name].best_estimator_

    # Pick the decision threshold on out-of-fold predictions (never on the test set)
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train, oof)

    test_proba = best.predict_proba(X_test)[:, 1]
    test = scores(y_test, test_proba, threshold)
    test["churners_caught_in_top20pct"] = round(capture_at_top(y_test, test_proba), 4)

    # Test scores for every model, for an honest comparison table
    comparison["test_roc_auc"] = [
        round(roc_auc_score(y_test, fitted[m].best_estimator_.predict_proba(X_test)[:, 1]), 4)
        for m in comparison["model"]
    ]
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)

    metrics = {
        "best_model": best_name,
        "threshold": round(threshold, 3),
        "n_customers": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "test": test,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"pipeline": best, "threshold": threshold, "model_name": best_name,
                 "metrics": metrics, "background": X_train.sample(200, random_state=SEED)},
                MODELS / "churn_model.joblib")

    # ---- Plots ----
    fig, ax = plt.subplots(figsize=(5, 4))
    for m in comparison["model"]:
        p = fitted[m].best_estimator_.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{m} ({roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(REPORTS / "roc_curves.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (test_proba >= threshold).astype(int), display_labels=["Stays", "Churns"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_name} @ threshold {threshold:.2f}")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    explainer = make_explainer(best, X_train.sample(200, random_state=SEED))
    sv = shap_values(best, explainer, X_test.sample(500, random_state=SEED))
    imp = sv.abs().mean().sort_values(ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#4f46e5")
    ax.set(title="Top churn drivers (mean |SHAP|)", xlabel="Average impact on prediction")
    fig.tight_layout(); fig.savefig(REPORTS / "shap_importance.png", dpi=150); plt.close(fig)

    print(comparison.to_string(index=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
