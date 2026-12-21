# Predictive Analytics & AI Model Deployment (`Telco Customer Churn`)

> **Cognevance Technologies — AI & ML Project Blueprint (Level 3: Advanced)**  
> Repository: `cognevance_PredictiveAnalyticsDeployment` | Submission: `support@cognevance.online`

## Project Overview

A production-style, end-to-end machine learning pipeline for **Telco Customer Churn Prediction** (`7,043` customer accounts, `26.54%` churn rate). It covers reproducible data ingestion, leak-free feature engineering inside a Scikit-learn `ColumnTransformer` + `Pipeline`, 4-model benchmarking (including a Deep Learning MLP), `RandomizedSearchCV` hyperparameter tuning, a **FastAPI REST API** with Pydantic validation, an interactive **Streamlit + Plotly dashboard**, and a 4-page executive PDF report.

## Architecture Workflow

```text
data/raw/telco_customer_churn.csv (7,043 rows)
        │
        ▼
src/preprocess.py  ──►  Stratified 80/20 Split  ──►  DomainFeatureEngineer + ColumnTransformer
        │                                             (IQR Capping + Median/Mode Impute + Scale + OHE)
        ▼
src/train.py       ──►  5-Fold CV Benchmark (4 Models: LogReg, RandomForest, HistGB, MLP)
        │               + RandomizedSearchCV Tuning  ──►  models/best_model.joblib
        ▼
   ┌────┴───────────────────────────────┐
   ▼                                    ▼
api/main.py (FastAPI REST)         dashboard/app.py (Streamlit + Plotly)
  • GET  /health                     • Tab 1: Dataset KPIs & EDA
  • POST /predict                    • Tab 2: Model Benchmarks & Importances
  • POST /predict-batch              • Tab 3: Live Churn Risk Predictor
  • Swagger UI at /docs
```

## Folder Structure

```text
cognevance_PredictiveAnalyticsDeployment/
├── data/
│   ├── raw/                                 # IBM Telco Customer Churn CSV (7,043 rows)
│   └── processed/                           # Engineered train.csv & test.csv splits
├── notebooks/
│   └── 01_eda_and_feature_engineering.ipynb # EDA, distributions, correlations & pipeline check
├── src/
│   ├── download_data.py                     # Reproducible dataset downloader
│   ├── preprocess.py                        # Leak-free DomainFeatureEngineer + ColumnTransformer
│   ├── train.py                             # 4-model benchmark, tuning & model serialization
│   ├── visualize.py                         # Exports 6 high-resolution PNG charts
│   └── generate_report.py                   # Generates 4-page executive PDF report
├── models/
│   └── best_model.joblib                    # Serialized end-to-end winning pipeline
├── api/
│   └── main.py                              # FastAPI server (/health, /predict, /predict-batch)
├── dashboard/
│   └── app.py                               # Streamlit + Plotly analytics & prediction UI
├── outputs/
│   ├── model_comparison.csv
│   ├── metrics.json
│   ├── top_features.csv
│   └── charts/                              # 6 high-resolution evaluation & EDA PNGs
├── docs/
│   └── Predictive_Analytics_Report.pdf      # 4-page executive PDF report
├── requirements.txt
├── .gitignore
└── README.md
```

## Tech Stack

- **Data & ML**: Python 3.10+, Pandas, NumPy, SciPy, Scikit-learn (`Pipeline`, `ColumnTransformer`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `MLPClassifier`), Joblib
- **API Deployment**: FastAPI, Uvicorn, Pydantic v2, HTTPX (for `TestClient`)
- **Dashboard & Viz**: Streamlit, Plotly, Matplotlib, Seaborn

## Setup & Run Instructions

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset & run full ML pipeline
python src/download_data.py
python src/preprocess.py
python src/train.py
python src/visualize.py
python src/generate_report.py

# 4. Start the FastAPI REST server (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload

# 5. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```

## Sample API Request & Response (`POST /predict`)

**Request:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 3,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 89.5,
  "TotalCharges": 268.5
}
```

**Response (`200 OK`):**
```json
{
  "churn_prediction": 1,
  "churn_label": "Churn",
  "churn_probability": 0.7842,
  "risk_tier": "High",
  "model_name": "Logistic Regression"
}
```

## Key Visualizations

![Target Distribution](outputs/charts/01_target_distribution.png)
![Feature Correlation Heatmap](outputs/charts/02_feature_correlation_heatmap.png)
![Model Comparison](outputs/charts/03_model_comparison.png)
![ROC Curves Comparison](outputs/charts/04_roc_curves_comparison.png)
![Confusion Matrix](outputs/charts/05_confusion_matrix.png)
![Top Feature Importances](outputs/charts/06_top_feature_importances.png)

## Executive Report

The 4-page PDF report with architecture diagram, benchmark table, embedded charts, FastAPI specifications, and business retention recommendations is available at [`docs/Predictive_Analytics_Report.pdf`](docs/Predictive_Analytics_Report.pdf).
