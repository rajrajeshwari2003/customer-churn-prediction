import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.churn.features import NUMERIC, CATEGORICAL, clean, prepare
from src.churn.predict import explain_one, score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telco_churn.csv"
client = TestClient(app)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA)


def test_clean_fixes_blank_total_charges(raw):
    df = clean(raw)
    assert df["TotalCharges"].isna().sum() == 0
    assert set(df["Churn"].unique()) == {0, 1}


def test_features_have_no_missing_values(raw):
    df = prepare(raw)
    assert df[NUMERIC + CATEGORICAL].isna().sum().sum() == 0
    assert df["num_services"].between(0, 8).all()


def test_saved_metrics_are_sane():
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert m["test"]["roc_auc"] > 0.8
    assert 0 < m["threshold"] < 1


def test_risky_customer_scores_higher_than_loyal_one(raw):
    base = raw.drop(columns=["Churn"]).iloc[[0]].copy()
    risky = base.assign(Contract="Month-to-month", tenure=1, InternetService="Fiber optic",
                        OnlineSecurity="No", TechSupport="No", PaymentMethod="Electronic check",
                        MonthlyCharges=95.0, TotalCharges=95.0)
    loyal = base.assign(Contract="Two year", tenure=70, InternetService="DSL",
                        OnlineSecurity="Yes", TechSupport="Yes",
                        PaymentMethod="Bank transfer (automatic)",
                        MonthlyCharges=60.0, TotalCharges=4200.0)
    p = score(pd.concat([risky, loyal]))["churn_probability"].tolist()
    assert p[0] > 0.5 > p[1]


def test_explanation_returns_top_reasons(raw):
    reasons = explain_one(raw.drop(columns=["Churn"]).iloc[[0]], k=5)
    assert len(reasons) == 5
    assert {"impact", "direction"} <= set(reasons.columns)


def test_api_health_and_predict():
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json={})  # all defaults = high-risk profile
    body = r.json()
    assert r.status_code == 200
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_band"] in {"Low", "Medium", "High"}
    assert len(body["top_reasons"]) == 5


def test_api_rejects_bad_input():
    assert client.post("/predict", json={"Contract": "Ten year"}).status_code == 422
