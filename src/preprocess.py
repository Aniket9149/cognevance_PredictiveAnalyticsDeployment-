"""
Advanced Preprocessing & Feature Engineering Pipeline (Phase 1)
-------------------------------------------------------------
  - Cleans raw Telco Customer Churn records (converts TotalCharges to numeric,
    drops customerID identifier, encodes binary target Churn -> 0/1)
  - Performs strict stratified train/test split (80/20) BEFORE fitting any
    imputation, scaling, outlier capping, or encoding transformers
  - Engineers domain-specific features via a reusable FunctionTransformer:
      * AvgMonthlySpend   : TotalCharges / max(tenure, 1)
      * ChargeRatio       : MonthlyCharges / (AvgMonthlySpend + 1e-6)
      * NumAddOnServices  : count of active optional add-on services (0-6)
      * TenureBucket      : lifecycle cohort (0-12m, 13-24m, 25-48m, 49+m)
      * IsMonthToMonth    : 1 if Contract == 'Month-to-month'
      * HasAutoPay        : 1 if automatic bank transfer / credit card
  - Wraps IQR outlier capping, median/mode imputation, StandardScaler, and
    OneHotEncoder inside a leak-free Scikit-learn ColumnTransformer + Pipeline
  - Saves cleaned engineered train/test splits to `data/processed/`
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "telco_customer_churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

RAW_NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED_NUMERIC_COLS = [
    "AvgMonthlySpend",
    "ChargeRatio",
    "NumAddOnServices",
    "IsMonthToMonth",
    "HasAutoPay",
]
NUMERIC_FEATURES = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureBucket",
]


class IQROutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorize numeric columns using IQR bounds fitted strictly on train data."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor
        self.lower_bounds_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        # Avoid collapsing binary/near-constant columns
        zero_iqr = iqr == 0
        self.lower_bounds_ = np.where(zero_iqr, -np.inf, q1 - self.factor * iqr)
        self.upper_bounds_ = np.where(zero_iqr, np.inf, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic row-wise feature engineering (no dataset statistics used)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        tenure_safe = df["tenure"].fillna(0).clip(lower=1)
        total_safe = df["TotalCharges"].fillna(df["MonthlyCharges"].fillna(0) * tenure_safe)

        df["AvgMonthlySpend"] = total_safe / tenure_safe
        df["ChargeRatio"] = df["MonthlyCharges"].fillna(0) / (df["AvgMonthlySpend"] + 1e-6)
        df["NumAddOnServices"] = sum(
            (df[col].astype(str).str.strip() == "Yes").astype(int)
            for col in ADDON_COLS
            if col in df.columns
        )
        df["IsMonthToMonth"] = (
            df["Contract"].astype(str).str.strip() == "Month-to-month"
        ).astype(int)
        df["HasAutoPay"] = (
            df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
        ).astype(int)
        df["TenureBucket"] = pd.cut(
            df["tenure"].fillna(0),
            bins=[-1, 12, 24, 48, 120],
            labels=["0-12m", "13-24m", "25-48m", "49+m"],
        ).astype(str)
        return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> Pipeline:
    """Return an unfitted leak-free preprocessing + feature engineering pipeline."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("capper", IQROutlierCapper(factor=1.5)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("engineer", DomainFeatureEngineer()),
            ("transform", column_transformer),
        ]
    )


def load_raw_data(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    """Load raw CSV and perform basic type hygiene without touching statistics."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {raw_path}. Run `python src/download_data.py` first."
        )
    df = pd.read_csv(raw_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop_duplicates(subset=["customerID"], keep="first").reset_index(drop=True)
    return df


def prepare_splits(
    raw_path: Path = RAW_PATH,
    processed_dir: Path = PROCESSED_DIR,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split raw data into stratified train/test sets and persist CSVs."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw_data(raw_path)

    y = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    engineer = DomainFeatureEngineer()
    train_out = engineer.transform(X_train).copy()
    train_out["Churn"] = y_train.values
    test_out = engineer.transform(X_test).copy()
    test_out["Churn"] = y_test.values

    train_out.to_csv(processed_dir / "train.csv", index=False)
    test_out.to_csv(processed_dir / "test.csv", index=False)

    rel_dir = (
        processed_dir.relative_to(PROJECT_ROOT)
        if processed_dir.is_relative_to(PROJECT_ROOT)
        else processed_dir
    )
    missing_tc = int(df["TotalCharges"].isna().sum())
    print("=== Data Preprocessing & Split Summary ===")
    print(f"Raw shape              : {df.shape}")
    print(f"Missing TotalCharges   : {missing_tc} (handled via train-only median imputer)")
    print(f"Overall Churn Rate     : {y.mean()*100:.2f}% ({int(y.sum())} positive / {len(y)} total)")
    print(f"Train / Test Split     : {len(X_train)} / {len(X_test)} (stratified {int((1-test_size)*100)}/{int(test_size*100)})")
    print(f"Engineered Features    : {len(ENGINEERED_NUMERIC_COLS) + 1} added")
    print(f"Saved splits to        : {rel_dir}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    prepare_splits()
