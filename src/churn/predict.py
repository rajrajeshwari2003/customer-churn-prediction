"""Load the saved model and score customers."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .explain import make_explainer, shap_values, top_reasons
from .features import NUMERIC, CATEGORICAL, RAW_INPUT_COLS, prepare

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_model.joblib"


@lru_cache(maxsize=1)
def load_bundle(path: str = str(MODEL_PATH)) -> dict:
    return joblib.load(path)


@lru_cache(maxsize=1)
def _explainer():
    b = load_bundle()
    return make_explainer(b["pipeline"], b["background"])


def risk_band(p: float) -> str:
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def score(customers: pd.DataFrame) -> pd.DataFrame:
    """Return churn probability, decision and risk band for raw customer rows."""
    missing = [c for c in RAW_INPUT_COLS if c not in customers.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    b = load_bundle()
    X = prepare(customers[RAW_INPUT_COLS])[NUMERIC + CATEGORICAL]
    proba = b["pipeline"].predict_proba(X)[:, 1]
    out = customers.copy()
    out["churn_probability"] = proba.round(4)
    out["will_churn"] = proba >= b["threshold"]
    out["risk_band"] = [risk_band(p) for p in proba]
    return out


def explain_one(customer: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    b = load_bundle()
    X = prepare(customer[RAW_INPUT_COLS])[NUMERIC + CATEGORICAL]
    sv = shap_values(b["pipeline"], _explainer(), X)
    return top_reasons(sv.iloc[0], k)
