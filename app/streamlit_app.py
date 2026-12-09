import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import clean_data, add_features
from src.explain import transform_df, build_explainer, shap_values, group_to_original

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_assets():
    pipe = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
    meta = json.loads((ROOT / "models" / "model_meta.json").read_text())
    background = pd.read_csv(ROOT / "models" / "background_sample.csv")
    explainer = build_explainer(pipe, background)
    return pipe, meta, explainer


pipe, meta, explainer = load_assets()

# ---------- helpers ----------
def band_of(score: float) -> str:
    b = meta["bands"]
    if score >= b["high_min"]:
        return "High"
    if score >= b["medium_min"]:
        return "Medium"
    return "Low"


def predict(raw: dict):
    df = add_features(clean_data(pd.DataFrame([raw])))
    df = df[meta["input_columns"]]
    score = float(pipe.predict_proba(df)[:, 1][0])
    Xt = transform_df(pipe, df)
    _, vals = shap_values(explainer, Xt)
    grouped = group_to_original(vals, Xt.columns, df.columns)
    return score, df, grouped


# ---------- example customers ----------
PRESETS = {
    "High-risk example": dict(
        gender="Female", SeniorCitizen="No", Partner="No", Dependents="No", tenure=2,
        PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
        OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
        StreamingTV="Yes", StreamingMovies="Yes", Contract="Month-to-month",
        PaperlessBilling="Yes", PaymentMethod="Electronic check", MonthlyCharges=95.0),
    "Loyal customer example": dict(
        gender="Male", SeniorCitizen="No", Partner="Yes", Dependents="Yes", tenure=60,
        PhoneService="Yes", MultipleLines="Yes", InternetService="DSL",
        OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes",
        StreamingTV="No", StreamingMovies="No", Contract="Two year",
        PaperlessBilling="No", PaymentMethod="Credit card (automatic)", MonthlyCharges=65.0),
}

YN = ["Yes", "No"]
PAYMENTS = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]

# ---------- page ----------
st.title("📉 Customer Churn Risk Predictor")
st.caption("Enter a telecom customer's details to see their churn risk and the main factors behind it.")

preset = st.selectbox("Start from an example", list(PRESETS))
d = PRESETS[preset]


def sel(label, options, field):
    return st.selectbox(label, options, index=options.index(d[field]), key=f"{preset}-{field}")


with st.form("customer"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Account")
        tenure = st.slider("Tenure (months)", 0, 72, d["tenure"], key=f"{preset}-tenure")
        contract = sel("Contract", ["Month-to-month", "One year", "Two year"], "Contract")
        payment = sel("Payment method", PAYMENTS, "PaymentMethod")
        paperless = sel("Paperless billing", YN, "PaperlessBilling")
        monthly = st.number_input("Monthly charges (₹ or $)", 15.0, 130.0, float(d["MonthlyCharges"]),
                                  step=0.5, key=f"{preset}-monthly")
    with c2:
        st.subheader("Services")
        phone = sel("Phone service", YN, "PhoneService")
        lines = sel("Multiple lines", YN, "MultipleLines")
        internet = sel("Internet service", ["DSL", "Fiber optic", "No"], "InternetService")
        security = sel("Online security", YN, "OnlineSecurity")
        backup = sel("Online backup", YN, "OnlineBackup")
    with c3:
        st.subheader("Add-ons and profile")
        protection = sel("Device protection", YN, "DeviceProtection")
        support = sel("Tech support", YN, "TechSupport")
        tv = sel("Streaming TV", YN, "StreamingTV")
        movies = sel("Streaming movies", YN, "StreamingMovies")
        senior = sel("Senior citizen", YN, "SeniorCitizen")
        partner = sel("Partner", YN, "Partner")
        dependents = sel("Dependents", YN, "Dependents")
        gender = sel("Gender", ["Male", "Female"], "gender")
    submitted = st.form_submit_button("Predict churn risk", type="primary")

st.caption("Add-on and multiple-lines answers are ignored when the customer has no internet or phone service. "
           "Total charges are estimated as tenure × monthly charges.")

if submitted:
    no_net = internet == "No"
    raw = {
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": "No phone service" if phone == "No" else lines,
        "InternetService": internet,
        "OnlineSecurity": "No internet service" if no_net else security,
        "OnlineBackup": "No internet service" if no_net else backup,
        "DeviceProtection": "No internet service" if no_net else protection,
        "TechSupport": "No internet service" if no_net else support,
        "StreamingTV": "No internet service" if no_net else tv,
        "StreamingMovies": "No internet service" if no_net else movies,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
    }

    score, df, grouped = predict(raw)
    band = band_of(score)
    obs = meta["bands"]["observed"][band]
    g, row = grouped.iloc[0], df.iloc[0]

    st.divider()
    left, right = st.columns([1, 1.4])

    with left:
        if band == "High":
            st.error("### 🔴 High churn risk")
        elif band == "Medium":
            st.warning("### 🟠 Medium churn risk")
        else:
            st.success("### 🟢 Low churn risk")
        st.write(f"In our held-out test data, about **{obs['churn_rate']:.0%}** of customers "
                 f"in this risk band actually churned.")
        st.caption(f"Model score: {score:.2f}. This is a ranking score, not a calibrated probability.")

        if band == "High":
            st.info("**Suggested action:** prioritise for a retention offer. At the assumed costs, "
                    "contacting customers at this level pays off.")
        elif band == "Medium":
            st.info("**Suggested action:** low-cost outreach (email, in-app message). A full offer is not clearly worth it.")
        else:
            st.info("**Suggested action:** no intervention needed.")

    with right:
        if band == "Low":
            st.subheader("Main protective factors")
            items = g[g < 0].sort_values().head(3)
        else:
            st.subheader("Main risk drivers")
            items = g[g > 0].sort_values(ascending=False).head(3)
        for feat in items.index:
            st.write(f"- **{feat}**: {row[feat]}")

        with st.expander("See all factors"):
            top = g.reindex(g.abs().sort_values(ascending=False).index).head(10)
            st.bar_chart(top)
            st.caption("Positive bars push the risk up, negative bars push it down.")

st.divider()
st.caption(
    f"Model: {meta['model']} · test ROC-AUC {meta.get('test_roc_auc', 'n/a')} · "
    f"PR-AUC {meta.get('test_pr_auc', 'n/a')}. "
    "Trained on the IBM Telco sample dataset (simulated data). For demonstration only. "
    "The factors show what the model relies on, not what causes churn."
)