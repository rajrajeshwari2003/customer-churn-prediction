"""REST API for churn scoring.  Run:  uvicorn api.main:app --reload"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.churn.predict import explain_one, load_bundle, score

YesNo = Literal["Yes", "No"]

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Scores telecom customers for churn risk with an XGBoost model and explains each prediction with SHAP.",
    version="1.0.0",
)


class Customer(BaseModel):
    gender: Literal["Male", "Female"] = "Female"
    SeniorCitizen: int = Field(0, ge=0, le=1)
    Partner: YesNo = "No"
    Dependents: YesNo = "No"
    tenure: int = Field(3, ge=0, le=100)
    PhoneService: YesNo = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "Yes"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "Yes"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YesNo = "Yes"
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = Field(95.0, ge=0)
    TotalCharges: float = Field(285.0, ge=0)


@app.get("/health")
def health():
    b = load_bundle()
    return {"status": "ok", "model": b["model_name"], "test_roc_auc": b["metrics"]["test"]["roc_auc"]}


@app.post("/predict")
def predict(customer: Customer, explain: bool = True):
    row = pd.DataFrame([customer.model_dump()])
    r = score(row).iloc[0]
    result = {
        "churn_probability": float(r["churn_probability"]),
        "will_churn": bool(r["will_churn"]),
        "risk_band": r["risk_band"],
    }
    if explain:
        reasons = explain_one(row)
        result["top_reasons"] = [
            {"feature": f, "impact": round(float(v), 4), "direction": d}
            for f, v, d in zip(reasons.index, reasons["impact"], reasons["direction"])
        ]
    return result


@app.post("/predict/batch")
def predict_batch(customers: list[Customer]):
    rows = pd.DataFrame([c.model_dump() for c in customers])
    scored = score(rows)
    return scored[["churn_probability", "will_churn", "risk_band"]].to_dict(orient="records")
