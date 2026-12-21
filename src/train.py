"""
Multi-Model Training, Benchmarking & Selection Pipeline (Phases 2 & 3)
--------------------------------------------------------------------
Trains and evaluates 4 distinct models on the exact same leak-free
stratified 80/20 split with 5-fold cross-validation:
  1. Logistic Regression (Baseline, balanced class weights)
  2. Random Forest Classifier (Bagged tree ensemble)
  3. Gradient Boosting Classifier (HistGradientBoostingClassifier)
  4. Deep Learning MLP (3-hidden-layer Neural Network: 128-64-32 + early stopping)

Tunes the winning model with RandomizedSearchCV, serializes the complete
end-to-end Scikit-learn Pipeline to `models/best_model.joblib`, and writes:
  - `outputs/model_comparison.csv`
  - `outputs/metrics.json`
  - `outputs/eval_artifacts.joblib` (ROC curves, confusion matrix, feature importances)
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocess import build_preprocessor, prepare_splits

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _build_candidates() -> dict[str, Pipeline]:
    """Build 4 unfitted end-to-end pipelines sharing the same preprocessor."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_depth=5,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Deep Learning MLP": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64, 32),
                        activation="relu",
                        solver="adam",
                        alpha=1e-2,
                        batch_size=64,
                        learning_rate_init=1e-3,
                        max_iter=120,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=12,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def _tune_best_model(name: str, pipe: Pipeline, X_train, y_train, cv) -> Pipeline:
    """Apply lightweight RandomizedSearchCV to the winning model family."""
    grids = {
        "Logistic Regression": {
            "model__C": loguniform(0.05, 10.0),
            "model__class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "model__n_estimators": randint(180, 400),
            "model__max_depth": [6, 8, 10, 14, None],
            "model__min_samples_leaf": randint(2, 10),
        },
        "Gradient Boosting": {
            "model__learning_rate": loguniform(0.02, 0.15),
            "model__max_depth": [3, 4, 5, 6],
            "model__max_iter": randint(120, 280),
            "model__l2_regularization": loguniform(0.05, 5.0),
        },
        "Deep Learning MLP": {
            "model__alpha": loguniform(1e-3, 1e-1),
            "model__learning_rate_init": loguniform(3e-4, 3e-3),
        },
    }
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=grids[name],
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Tuned {name} best CV ROC-AUC: {search.best_score_:.4f} | params: {search.best_params_}")
    return search.best_estimator_


def _extract_feature_names(fitted_pipe: Pipeline) -> list[str]:
    ct = fitted_pipe.named_steps["preprocess"].named_steps["transform"]
    return [n.replace("num__", "").replace("cat__", "") for n in ct.get_feature_names_out()]


def _compute_feature_importances(
    fitted_pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Compute interpretable global feature importances for the best pipeline."""
    estimator = fitted_pipe.named_steps["model"]
    if hasattr(estimator, "coef_"):
        names = _extract_feature_names(fitted_pipe)
        vals = np.abs(estimator.coef_[0])
        imp_df = pd.DataFrame({"feature": names, "importance": vals})
    elif hasattr(estimator, "feature_importances_"):
        names = _extract_feature_names(fitted_pipe)
        imp_df = pd.DataFrame({"feature": names, "importance": estimator.feature_importances_})
    else:
        perm = permutation_importance(
            fitted_pipe,
            X_test,
            y_test,
            n_repeats=6,
            scoring="roc_auc",
            random_state=42,
            n_jobs=-1,
        )
        imp_df = pd.DataFrame({"feature": list(X_test.columns), "importance": perm.importances_mean})

    return imp_df.sort_values("importance", ascending=False).head(15).reset_index(drop=True)


def run_training() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = prepare_splits()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = _build_candidates()
    rows: list[dict] = []
    roc_data: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}

    print("\n=== Benchmarking 4 Models (5-Fold Stratified CV + Holdout Test) ===")
    for name, pipe in candidates.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = float(roc_auc_score(y_test, y_prob))
        roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}

        row = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(roc_auc, 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        }
        rows.append(row)
        print(
            f"  {name:<22} | Acc: {row['accuracy']:.4f} | Prec: {row['precision']:.4f} | "
            f"Rec: {row['recall']:.4f} | F1: {row['f1_score']:.4f} | "
            f"ROC-AUC: {row['roc_auc']:.4f} | CV: {row['cv_roc_auc_mean']:.4f}"
        )

    comparison_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_name = str(comparison_df.iloc[0]["model"])

    # Hyperparameter tuning on the winning model family
    print(f"\nRunning RandomizedSearchCV on winner: {best_name} ...")
    tuned_pipe = _tune_best_model(best_name, candidates[best_name], X_train, y_train, cv)
    tuned_prob = tuned_pipe.predict_proba(X_test)[:, 1]
    tuned_pred = (tuned_prob >= 0.50).astype(int)
    tuned_auc = float(roc_auc_score(y_test, tuned_prob))

    # Keep tuned pipeline if it matches or beats base CV/holdout performance
    base_auc = float(comparison_df.iloc[0]["roc_auc"])
    if tuned_auc >= base_auc - 0.002:
        final_pipe = tuned_pipe
        final_prob, final_pred, final_auc = tuned_prob, tuned_pred, tuned_auc
    else:
        final_pipe = fitted_models[best_name]
        final_prob = final_pipe.predict_proba(X_test)[:, 1]
        final_pred = (final_prob >= 0.50).astype(int)
        final_auc = base_auc

    # Save best serialized full pipeline
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(final_pipe, model_path)

    # Save comparison CSV & JSON summary
    comparison_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    cm = confusion_matrix(y_test, final_pred)
    feat_imp = _compute_feature_importances(final_pipe, X_test, y_test)
    feat_imp.to_csv(OUTPUTS_DIR / "top_features.csv", index=False)

    metrics_payload = {
        "best_model": best_name,
        "test_samples": int(len(y_test)),
        "train_samples": int(len(y_train)),
        "churn_rate": round(float((y_train.sum() + y_test.sum()) / (len(y_train) + len(y_test))), 4),
        "best_model_metrics": {
            "accuracy": round(float(accuracy_score(y_test, final_pred)), 4),
            "precision": round(float(precision_score(y_test, final_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, final_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, final_pred, zero_division=0)), 4),
            "roc_auc": round(float(final_auc), 4),
        },
        "models": rows,
    }
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save plotting artifacts
    joblib.dump(
        {
            "roc_data": roc_data,
            "confusion_matrix": cm,
            "best_model": best_name,
            "top_features": feat_imp,
        },
        OUTPUTS_DIR / "eval_artifacts.joblib",
    )

    print(f"\nSaved best pipeline ({best_name}, ROC-AUC={final_auc:.4f}) to models/best_model.joblib")
    print("Saved outputs/model_comparison.csv, outputs/metrics.json, and outputs/top_features.csv")
    return metrics_payload


if __name__ == "__main__":
    run_training()
