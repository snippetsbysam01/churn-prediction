# Customer Churn Prediction: End-to-End ML Project

Predict which telecom customers are likely to leave, explain why, and estimate the money a retention campaign could save. Built as a full pipeline: SQL analysis, EDA, leakage-safe preprocessing, model comparison and tuning, cost-based threshold selection, SHAP explainability, and a deployed Streamlit app.

**Live demo:** https://churn-prediction-im7isxzxersyqhrnvkicm7.streamlit.app/

## Problem

A telecom company loses revenue every time a customer leaves. If the retention team can identify likely churners early, it can target them with an offer. But offers cost money, so the model must also avoid wasting offers on customers who would have stayed anyway.

**Goal:** rank customers by churn risk, choose an action threshold using business costs, and show the main reasons behind each prediction.

## Results at a glance

| Metric (held-out test set, 1,409 customers) | Value |
|---|---|
| ROC-AUC | 0.846 (CV: 0.848) |
| PR-AUC | 0.664 (CV: 0.668) |
| Decision threshold | 0.61 (chosen on out-of-fold training predictions) |
| Precision / Recall at threshold | 0.57 / 0.71 |
| Customers flagged | 33% |
| Net gain vs. doing nothing | ₹164,500 on the test set (about ₹116,700 per 1,000 customers) |
| Net result of contacting everyone | -₹143,500 |
| Top 20% riskiest customers capture | [X]% of churners (lift [Y]) |

The small gap between CV and test scores shows the model generalises. Cost figures are assumptions (see Business impact).

## Dataset

IBM Telco Customer Churn sample dataset: 7,043 customers, 21 columns, about 26% churn. It is a simulated sample dataset, not real customer data.

## Approach

1. **SQL analysis** (`sql/`): eight queries on churn by contract, tenure, internet service, payment method, add-ons, revenue at risk, and high-risk segments.
2. **EDA** (`notebooks/02_eda.ipynb`): distributions, churn rates by feature, two-factor views, correlations, written insights.
3. **Preprocessing** (`src/preprocessing.py`): rule-based cleaning before the split, three engineered features (tenure group, number of add-ons, autopay), and a `ColumnTransformer` fitted on training data only, so no leakage.
4. **Modeling**: Dummy baseline, Logistic Regression, Random Forest, and XGBoost compared with 5-fold stratified CV, with the preprocessor inside the pipeline. Imbalance handled with class weights, and compared against SMOTE.
5. **Tuning**: grid search (Logistic Regression) and randomized search (XGBoost) optimising PR-AUC. Final model: **[XGBoost / Logistic Regression]**, because [one-sentence reason from your Day 6 conclusion].
6. **Evaluation**: one-time test-set evaluation, threshold chosen from costs, lift and gains, calibration check.
7. **Explainability**: SHAP, both global and per-customer.
8. **App**: Streamlit app that takes raw customer inputs and returns a risk band with the main drivers.

## Key findings

- Overall churn is about 26.5%. The data is imbalanced, so accuracy is a misleading metric (always predicting "no churn" scores about 73%).
- [Month-to-month customers churn at X%, versus Y% on two-year contracts.]
- [Customers in their first 12 months churn at X%, far above long-tenure customers.]
- [Fiber optic customers churn at X%, versus Y% for DSL, and they also pay more per month.]
- [Electronic check users churn at X%, much more than customers on automatic payments.]
- [Churned customers make up X% of customers but Y% of monthly revenue.]
- The highest-risk segment is [contract + tenure bucket], at [X]% churn ([N] customers).

![Churn by contract](reports/figures/churn_by_Contract.png)

## Model comparison (5-fold CV on the training set)

[model,roc_auc,pr_auc,recall,precision,f1,accuracy,pr_auc_std
Dummy (always 'No churn'),0.5,0.265,0.0,0.0,0.0,0.735,0.0
Logistic Regression,0.846,0.664,0.798,0.517,0.628,0.749,0.013
Random Forest,0.845,0.657,0.766,0.541,0.634,0.766,0.022
XGBoost,0.842,0.662,0.781,0.533,0.634,0.76,0.019
]

Takeaways:
- The Dummy baseline reaches about 73% accuracy but 0% recall, which is why accuracy is not the headline metric.
- [The three real models are close. Write one honest sentence on how much tuning and model choice mattered.]
- Class weights and SMOTE raised recall at the cost of precision but barely changed ROC-AUC or PR-AUC. They move the operating point, and don't make the ranking better.

![ROC and PR curves](reports/figures/roc_pr_curves.png)

## Business impact

Assumptions (adjustable in `notebooks/06_evaluation.ipynb`): a retention offer costs ₹500, a lost customer is worth ₹5,000, and an offer saves 30% of contacted churners.

- At these costs, contacting a customer is worth it once their true churn probability passes about one third.
- The threshold of 0.61 was chosen on **out-of-fold training predictions**, then applied once to the test set.
- On the test set the model reaches 266 of 374 churners while contacting 33% of customers, for a net gain of ₹164,500. Contacting everyone loses ₹143,500.

![Threshold trade-off](reports/figures/threshold_tradeoff.png)
![Cumulative gains](reports/figures/gains_chart.png)

## Explainability

The top drivers by mean |SHAP| are **Contract, InternetService, tenure, MonthlyCharges, and PaymentMethod**, consistent with the EDA and SQL findings. Month-to-month contracts and short tenure raise predicted risk the most.

![SHAP global importance](reports/figures/shap_global_importance.png)

SHAP explains what the model relies on. It does not prove that a feature causes churn.

## App

The Streamlit app takes a customer's details and returns:
- a **risk band** (Low, Medium, High) with the churn rate that band actually had in the test data,
- the main risk drivers (or protective factors for low-risk customers),
- a suggested action.

Bands are shown instead of raw probabilities because class weighting makes the scores overstate true risk (see `reports/figures/calibration.png`).

## Project structure

```
churn-prediction/
├── app/            # Streamlit app
├── data/raw/       # original dataset
├── models/         # saved pipeline, metadata, background sample
├── notebooks/      # 00-08, run in order
├── reports/        # figures and result tables
├── sql/            # SQL queries
├── src/            # preprocessing, models, explainability
├── requirements.txt        # app dependencies
└── requirements-dev.txt    # full development environment
```

## How to run

```bash
git clone https://github.com/snippetsbysam01/churn-prediction.git
cd churn-prediction
python -m venv venv
venv\Scripts\activate          # Windows (use: source venv/bin/activate on Mac/Linux)
pip install -r requirements-dev.txt
```

Run the notebooks in order (`01_sql_analysis` through `08_app_assets`). Notebook 03 regenerates `data/processed/` and notebook 00 regenerates `data/churn.db`, since both are git-ignored. Then:

```bash
streamlit run app/streamlit_app.py
```

## Limitations

- The dataset is simulated sample data, so real-world performance will differ.
- Cost figures are assumptions, and the best threshold moves with them.
- Model scores are not calibrated probabilities.
- Features like gender and senior citizen status would need a fairness and legal review before any real deployment.
- No drift monitoring. In production I would track input distributions, the share of customers per band, and actual versus expected churn per band.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, SQLite, Streamlit, Matplotlib, Seaborn.