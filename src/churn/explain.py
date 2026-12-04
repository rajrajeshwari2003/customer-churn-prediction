"""SHAP explanations for a fitted churn pipeline (works for tree and linear models)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def _parts(pipeline):
    pre = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    return pre, clf


def make_explainer(pipeline, background: pd.DataFrame):
    pre, clf = _parts(pipeline)
    bg = pre.transform(background)
    if hasattr(clf, "coef_"):
        return shap.LinearExplainer(clf, bg)
    if clf.__class__.__name__ in {"XGBClassifier", "RandomForestClassifier"}:
        return shap.TreeExplainer(clf)
    # Model-agnostic fallback (e.g. HistGradientBoosting)
    return shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], shap.sample(bg, 100))


def shap_values(pipeline, explainer, X: pd.DataFrame) -> pd.DataFrame:
    """Return SHAP values (impact on churn probability/log-odds) as a DataFrame."""
    pre, _ = _parts(pipeline)
    Xt = pre.transform(X)
    sv = explainer(Xt)
    values = sv.values
    if values.ndim == 3:  # (n, features, classes) -> churn class
        values = values[:, :, 1]
    return pd.DataFrame(values, columns=pre.get_feature_names_out(), index=X.index)


def top_reasons(row_shap: pd.Series, k: int = 5) -> pd.DataFrame:
    """Biggest drivers for one customer, positive = pushes towards churn."""
    order = row_shap.abs().sort_values(ascending=False).index[:k]
    out = row_shap[order].rename("impact").to_frame()
    out["direction"] = np.where(out["impact"] > 0, "raises churn risk", "lowers churn risk")
    return out
