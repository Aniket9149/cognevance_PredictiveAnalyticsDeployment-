"""
FastAPI REST Deployment Server (Phase 4)
----------------------------------------
Serves the serialized end-to-end churn prediction pipeline (`models/best_model.joblib`)
with strict Pydantic validation schemas and auto-generated Swagger UI (`/docs`).

Endpoints:
  - GET  /health         — Liveness check & model metadata
  - POST /predict        — Single customer churn prediction + risk tier
  - POST /predict-batch  — Batch scoring for multiple customer payloads
"""

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"

_state: dict = {"model": None, "metadata": {}}


def _load_artifacts() -> None:
    if MODEL_PATH.exists():
        _state["model"] = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        _state["metadata"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description=(
        "Production-style FastAPI service exposing the Cognevance Level 3 "
        "churn prediction pipeline with probability scoring and risk tiers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    """Validated customer record matching the raw Telco Churn feature schema."""

    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    SeniorCitizen: Literal[0, 1] = Field(..., examples=[0])
    Partner: Literal["Yes", "No"] = Field(..., examples=["No"])
    Dependents: Literal["Yes", "No"] = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, le=120, examples=[3])
    PhoneService: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., examples=["Month-to-month"])
    PaperlessBilling: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., gt=0, le=200, examples=[89.5])
    TotalCharges: float = Field(..., ge=0, le=15000, examples=[268.5])


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_label: Literal["Churn", "Retain"]
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    model_name: str


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


def _score_risk_tier(prob: float) -> Literal["Low", "Medium", "High"]:
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


def _get_model():
    if _state["model"] is None:
        _load_artifacts()
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found at models/best_model.joblib. Run src/train.py first.",
        )
    return _state["model"]


@app.get("/health")
def health():
    """Verify API readiness and loaded model metadata."""
    model_loaded = _state["model"] is not None or MODEL_PATH.exists()
    meta = _state.get("metadata", {})
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "best_model": meta.get("best_model", "unknown"),
        "roc_auc": meta.get("best_model_metrics", {}).get("roc_auc"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """Score a single customer record and return churn probability & risk tier."""
    model = _get_model()
    df = pd.DataFrame([customer.model_dump()])
    prob = float(model.predict_proba(df)[0, 1])
    pred = int(prob >= 0.50)
    model_name = _state.get("metadata", {}).get("best_model", "best_model")
    return PredictionResponse(
        churn_prediction=pred,
        churn_label="Churn" if pred == 1 else "Retain",
        churn_probability=round(prob, 4),
        risk_tier=_score_risk_tier(prob),
        model_name=model_name,
    )


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest):
    """Score a batch of customer records in one vectorized inference call."""
    model = _get_model()
    df = pd.DataFrame([c.model_dump() for c in payload.customers])
    probs = model.predict_proba(df)[:, 1]
    model_name = _state.get("metadata", {}).get("best_model", "best_model")
    results = []
    for prob_val in probs:
        p = float(prob_val)
        pred = int(p >= 0.50)
        results.append(
            PredictionResponse(
                churn_prediction=pred,
                churn_label="Churn" if pred == 1 else "Retain",
                churn_probability=round(p, 4),
                risk_tier=_score_risk_tier(p),
                model_name=model_name,
            )
        )
    return BatchResponse(count=len(results), predictions=results)
