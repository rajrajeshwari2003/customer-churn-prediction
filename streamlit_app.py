"""Customer churn prediction: interactive demo."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.churn.features import RAW_INPUT_COLS
from src.churn.predict import explain_one, load_bundle, score

ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Customer churn predictor", page_icon=":material/insights:", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def sample_customers() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "telco_churn.csv").drop(columns=["Churn"]).sample(25, random_state=7)


bundle = get_bundle()
metrics = bundle["metrics"]
test = metrics["test"]

st.title("Customer churn predictor")
st.caption(
    f"{metrics['best_model']} model trained on {metrics['n_customers']:,} telecom customers. "
    "Predicts who is likely to leave and explains why, so a retention team knows who to call and what to offer."
)

with st.container(horizontal=True):
    st.metric("ROC-AUC (test)", f"{test['roc_auc']:.3f}", border=True)
    st.metric("Recall: churners caught", f"{test['recall']:.0%}", border=True)
    st.metric("F1-score", f"{test['f1']:.2f}", border=True)
    st.metric("Churners in riskiest 20%", f"{test['churners_caught_in_top20pct']:.0%}", border=True)

view = st.segmented_control(
    "View",
    ["Score a customer", "Score a CSV file", "Model performance"],
    default="Score a customer",
    label_visibility="collapsed",
    key="view",
)

if view == "Score a customer":
    st.subheader("Customer details")
    with st.container(horizontal=True):
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="internet")
        phone = st.selectbox("Phone service", ["Yes", "No"], key="phone")
    no_net = internet == "No"
    opt = ["No internet service"] if no_net else ["No", "Yes"]
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.slider("Tenure (months)", 0, 72, 3)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                      "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 95.0, step=5.0)
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        with c2:
            security = st.selectbox("Online security", opt)
            backup = st.selectbox("Online backup", opt)
            protection = st.selectbox("Device protection", opt)
            support = st.selectbox("Tech support", opt)
        with c3:
            tv = st.selectbox("Streaming TV", opt)
            movies = st.selectbox("Streaming movies", opt)
            lines = st.selectbox("Multiple lines", ["No", "Yes"] if phone == "Yes" else ["No phone service"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            gender = st.selectbox("Gender", ["Female", "Male"])
        submitted = st.form_submit_button("Predict churn risk", type="primary",
                                          icon=":material/query_stats:", key="submit")

    if submitted:
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": monthly * max(tenure, 1),
        }])
        result = score(row).iloc[0]
        p = float(result["churn_probability"])
        band = result["risk_band"]
        alert = {"High": st.error, "Medium": st.warning, "Low": st.success}[band]
        alert(
            f"Churn probability is **{p:.0%}**. "
            + ("The model flags this customer for a retention offer." if result["will_churn"]
               else "The model does not flag this customer."),
            title=f"{band} risk",
            icon=":material/warning:" if band != "Low" else ":material/check_circle:",
        )

        reasons = explain_one(row, k=6).reset_index(names="feature")
        st.subheader("Why the model thinks so")
        st.dataframe(
            reasons,
            hide_index=True,
            column_config={
                "feature": "Feature",
                "impact": st.column_config.NumberColumn("SHAP impact", format="%+.3f",
                                                        help="Positive values push towards churn"),
                "direction": "Effect",
            },
            alt="Features that most raised or lowered this customer's churn risk",
        )

elif view == "Score a CSV file":
    st.subheader("Score many customers at once")
    st.write("Upload a CSV with the same columns as the Telco dataset, or use the sample below.")
    uploaded = st.file_uploader("Customer CSV", type="csv")
    df = pd.read_csv(uploaded) if uploaded else sample_customers()
    try:
        scored = score(df).sort_values("churn_probability", ascending=False)
    except ValueError as e:
        st.error(str(e), title="This file is missing required columns")
    else:
        cols = (["customerID"] if "customerID" in scored else []) + [
            "churn_probability", "risk_band", "Contract", "tenure", "MonthlyCharges"]
        st.dataframe(
            scored[cols],
            hide_index=True,
            column_config={
                "churn_probability": st.column_config.ProgressColumn(
                    "Churn probability", min_value=0.0, max_value=1.0, format="percent"),
                "risk_band": "Risk",
            },
            alt="Customers ranked from highest to lowest churn risk",
        )
        st.download_button("Download scored CSV", scored.to_csv(index=False), "scored_customers.csv",
                           "text/csv", icon=":material/download:")
        st.caption(f"Required columns: {', '.join(RAW_INPUT_COLS)}")

else:
    st.subheader("How the model was built")
    st.markdown(
        "- **Data:** IBM Telco Customer Churn, 7,043 customers, 26.5% churn rate.\n"
        "- **Features:** tenure groups, number of services, average monthly spend and recent price change, plus one-hot encoded contract, payment and service columns.\n"
        "- **Imbalance:** SMOTE oversampling inside each cross-validation fold, so no leakage into validation data.\n"
        "- **Models:** Logistic Regression, Random Forest, XGBoost and Histogram Gradient Boosting, tuned with GridSearchCV (5-fold stratified CV, ROC-AUC).\n"
        f"- **Decision threshold:** {metrics['threshold']:.2f}, chosen on out-of-fold predictions to maximise F1, never on the test set.\n"
        "- **Evaluation:** a 20% stratified hold-out test set that was not used for training or tuning."
    )
    comparison = pd.read_csv(REPORTS / "model_comparison.csv")
    st.dataframe(
        comparison[["model", "cv_roc_auc", "test_roc_auc"]],
        hide_index=True,
        column_config={"model": "Model", "cv_roc_auc": "CV ROC-AUC", "test_roc_auc": "Test ROC-AUC"},
        alt="XGBoost had the best cross-validated ROC-AUC of the four models",
    )
    c1, c2 = st.columns(2)
    c1.image(str(REPORTS / "roc_curves.png"),
             alt="All four models reach a test ROC-AUC between 0.84 and 0.85")
    c2.image(str(REPORTS / "confusion_matrix.png"),
             alt="At the chosen threshold the model catches about three quarters of churners")
    st.image(str(REPORTS / "shap_importance.png"), width=640,
             alt="Month-to-month contracts, short tenure and no online security drive churn the most")
    with st.expander("Raw test metrics"):
        st.code(json.dumps(metrics, indent=2), language="json")
