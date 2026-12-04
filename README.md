# Customer Churn Prediction: XGBoost + SHAP, served with Streamlit and FastAPI

Predicts which telecom customers are about to cancel, explains **why** for each customer, and ranks the customer base so a retention team knows who to call first.

**Live demo:** [Open the app](https://customer-churn-prediction-lfweikdkcikxvmitmad45y.streamlit.app) (score one customer, upload a CSV, or view the model report)

![SHAP churn drivers](reports/shap_importance.png)

## Results (20% held-out test set, 1,409 customers)

| Metric | Value |
|---|---|
| ROC-AUC | **0.844** |
| Recall (churners caught) | **73.5%** |
| Precision | 55.1% |
| F1-score | 0.63 |
| PR-AUC | 0.663 (baseline = 0.265 churn rate) |
| Churners found by calling only the riskiest 20% | **50.3%** |

The last row is the business number: if the retention team can only contact one in five customers, the model points them to half of everyone who would have left.

### Model comparison (5-fold stratified CV, tuned with GridSearchCV)

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| **XGBoost** (selected) | 0.848 | 0.844 |
| Histogram Gradient Boosting | 0.847 | 0.844 |
| Logistic Regression | 0.846 | 0.843 |
| Random Forest | 0.844 | 0.839 |

All four models end up within about 0.005 ROC-AUC of each other. On this dataset, feature engineering and threshold choice matter more than the algorithm.

### What drives churn (SHAP)
1. **Month-to-month contract.** This is the strongest single signal.
2. **Short tenure.** Most churn happens in the first year.
3. **No online security / no tech support.** Customers without add-on services leave more.
4. **Fiber optic internet.** These customers pay higher prices and churn more.
5. **Electronic check payment.** Customers who pay manually churn more than those on auto-pay.

**Possible retention actions:** offer annual-contract discounts to month-to-month customers in their first 6 months, and bundle free online security or tech support trials.

## How it works

```
data/telco_churn.csv
   │  clean: TotalCharges blanks → MonthlyCharges × tenure, Churn → 0/1
   │  features: tenure_group, num_services, avg_monthly_spend, charge_increase
   ▼
imblearn Pipeline:  ColumnTransformer (scale + one-hot)  →  SMOTE  →  classifier
   │  GridSearchCV, 5-fold stratified CV, ROC-AUC
   │  threshold tuned for F1 on out-of-fold predictions (not on the test set)
   ▼
models/churn_model.joblib  ──►  streamlit_app.py   (interactive demo)
                           └──►  api/main.py        (FastAPI REST service)
```

**Leakage control:** SMOTE runs inside each CV fold through the imblearn pipeline, and the decision threshold is chosen on out-of-fold predictions. The test set is touched exactly once.

## Project structure

```
src/churn/features.py   cleaning, feature engineering, preprocessing
src/churn/train.py      model comparison, tuning, threshold selection, reports
src/churn/explain.py    SHAP explanations (tree, linear and model-agnostic)
src/churn/predict.py    scoring + per-customer explanation
streamlit_app.py        demo: single customer, batch CSV scoring, model report
api/main.py             FastAPI: /health, /predict, /predict/batch
tests/                  pytest: data, features, model sanity, API
.github/workflows/ci.yml  retrains the model and runs tests on every push
```

## Run it locally

```bash
pip install -r requirements.txt
python -m src.churn.train          # retrain (about 1 minute); writes models/ and reports/
streamlit run streamlit_app.py     # demo at http://localhost:8501
uvicorn api.main:app --reload      # API docs at http://localhost:8000/docs
pytest -q
```

### API example

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" \
  -d '{"tenure": 2, "Contract": "Month-to-month", "InternetService": "Fiber optic", "MonthlyCharges": 95, "TotalCharges": 190}'
```
```json
{"churn_probability": 0.851, "will_churn": true, "risk_band": "High",
 "top_reasons": [{"feature": "Contract_Month-to-month", "impact": 0.501, "direction": "raises churn risk"},
                 {"feature": "tenure", "impact": 0.453, "direction": "raises churn risk"},
                 {"feature": "InternetService_Fiber optic", "impact": 0.206, "direction": "raises churn risk"}, ...]}
```

### Docker

```bash
docker build -t churn .
docker run -p 8501:8501 churn                                                    # Streamlit demo
docker run -p 8000:8000 churn uvicorn api.main:app --host 0.0.0.0 --port 8000    # REST API
```

## Deploy the live demo (free)
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Choose **Create app**, select this repository, branch `main`, main file `streamlit_app.py`, then **Deploy**.
3. Paste the URL at the top of this README.

## Tech stack
Python · Pandas · Scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SHAP · Matplotlib · Streamlit · FastAPI · Pydantic · Pytest · Docker · GitHub Actions

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 21 columns).
