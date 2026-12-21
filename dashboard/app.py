"""
Interactive Streamlit & Plotly Analytics Dashboard (Phase 5)
------------------------------------------------------------
Three views:
  1. Dataset KPIs & Exploratory Charts
  2. Model Benchmark Metrics & Feature Importance
  3. Live Customer Churn Prediction Form (uses saved pipeline or FastAPI)

Run with:
    streamlit run dashboard/app.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATA_TRAIN = PROJECT_ROOT / "data" / "processed" / "train.csv"
DATA_TEST = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
COMP_PATH = PROJECT_ROOT / "outputs" / "model_comparison.csv"
FEAT_PATH = PROJECT_ROOT / "outputs" / "top_features.csv"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.concat([pd.read_csv(DATA_TRAIN), pd.read_csv(DATA_TEST)], ignore_index=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def score_risk(prob: float) -> str:
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


def main() -> None:
    st.set_page_config(
        page_title="Telco Churn Predictive Analytics",
        page_icon="📊",
        layout="wide",
    )
    st.title("Telco Customer Churn — Predictive Analytics Dashboard")
    st.caption("Cognevance Technologies • Level 3 Advanced ML Deployment Pipeline")

    df = load_data()
    comp_df = pd.read_csv(COMP_PATH)
    feat_df = pd.read_csv(FEAT_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    tab1, tab2, tab3 = st.tabs(
        ["1. Dataset KPIs & EDA", "2. Model Benchmarks", "3. Live Churn Predictor"]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{len(df):,}")
        c2.metric("Overall Churn Rate", f"{df['Churn'].mean() * 100:.1f}%")
        c3.metric("Avg Monthly Charge", f"${df['MonthlyCharges'].mean():.2f}")
        c4.metric("Avg Tenure", f"{df['tenure'].mean():.1f} mo")

        col_l, col_r = st.columns(2)
        with col_l:
            fig_contract = px.histogram(
                df,
                x="Contract",
                color="Churn",
                barmode="group",
                title="Churn by Contract Type",
                color_discrete_map={0: "#0F766E", 1: "#DC2626"},
            )
            st.plotly_chart(fig_contract, use_container_width=True)
        with col_r:
            fig_tenure = px.histogram(
                df,
                x="tenure",
                color="Churn",
                nbins=30,
                barmode="overlay",
                title="Tenure Distribution by Churn",
                color_discrete_map={0: "#0F766E", 1: "#DC2626"},
                opacity=0.72,
            )
            st.plotly_chart(fig_tenure, use_container_width=True)

        fig_charge = px.box(
            df,
            x="InternetService",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges by Internet Service & Churn",
            color_discrete_map={0: "#0F766E", 1: "#DC2626"},
        )
        st.plotly_chart(fig_charge, use_container_width=True)

    with tab2:
        st.subheader(f"Selected Production Model: **{metrics['best_model']}**")
        bm = metrics["best_model_metrics"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{bm['accuracy']*100:.1f}%")
        m2.metric("Precision", f"{bm['precision']*100:.1f}%")
        m3.metric("Recall", f"{bm['recall']*100:.1f}%")
        m4.metric("F1-Score", f"{bm['f1_score']*100:.1f}%")
        m5.metric("ROC-AUC", f"{bm['roc_auc']:.4f}")

        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            melted = comp_df.melt(
                id_vars="model",
                value_vars=["accuracy", "f1_score", "roc_auc"],
                var_name="metric",
                value_name="score",
            )
            fig_comp = px.bar(
                melted,
                x="model",
                y="score",
                color="metric",
                barmode="group",
                title="Model Comparison (Holdout Set)",
            )
            st.plotly_chart(fig_comp, use_container_width=True)
        with col_b:
            fig_imp = px.bar(
                feat_df.head(12).sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                title="Top 12 Churn Feature Importances",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with tab3:
        st.subheader("Live Customer Churn Scoring")
        api_url = st.text_input(
            "Optional FastAPI endpoint (falls back to local pipeline if offline)",
            value="http://127.0.0.1:8000/predict",
        )
        with st.form("predict_form"):
            f1, f2, f3 = st.columns(3)
            with f1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.slider("Tenure (months)", 0, 72, 6)
                phone = st.selectbox("Phone Service", ["Yes", "No"])
            with f2:
                multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            with f3:
                tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly = st.number_input("Monthly Charges ($)", 18.0, 150.0, 89.5)
                total = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly * max(tenure, 1)))

            submitted = st.form_submit_button("Predict Churn Risk", type="primary")

        if submitted:
            payload = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multi,
                "InternetService": internet,
                "OnlineSecurity": sec,
                "OnlineBackup": backup,
                "DeviceProtection": device,
                "TechSupport": tech,
                "StreamingTV": tv,
                "StreamingMovies": movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
            }
            result = None
            try:
                resp = requests.post(api_url, json=payload, timeout=2.0)
                if resp.status_code == 200:
                    result = resp.json()
                    source = "FastAPI /predict"
            except Exception:  # noqa: BLE001
                result = None

            if result is None:
                model = load_model()
                prob = float(model.predict_proba(pd.DataFrame([payload]))[0, 1])
                result = {
                    "churn_label": "Churn" if prob >= 0.5 else "Retain",
                    "churn_probability": round(prob, 4),
                    "risk_tier": score_risk(prob),
                }
                source = "local models/best_model.joblib"

            r1, r2, r3 = st.columns(3)
            r1.metric("Prediction", result["churn_label"])
            r2.metric("Churn Probability", f"{result['churn_probability'] * 100:.1f}%")
            r3.metric("Risk Tier", result["risk_tier"])
            st.info(f"Scored via `{source}`.")


if __name__ == "__main__":
    main()
