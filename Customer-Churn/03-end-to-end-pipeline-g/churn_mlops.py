
import os
import json
import uuid
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
LOG_DIR = BASE_DIR / "logs"

MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
PREDICTION_LOG = LOG_DIR / "predictions.jsonl"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_calls"
]

CATEGORICAL_FEATURES = [
    "contract_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REQUIRED_COLUMNS = [
    "customer_id",
    *FEATURES,
    "churn"
]

MODEL_VERSION = None


# ---------------------------------------------------------
# 2. LOGGING CONFIGURATION
# ---------------------------------------------------------

LOG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "application.log")
    ]
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# 3. DATA LOADING
# ---------------------------------------------------------

def load_customer_data(file_path=DATA_PATH):
    """Load customer records from CSV."""

    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Customer dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    logger.info("Loaded %d customer records", len(df))

    return df


# ---------------------------------------------------------
# 4. DATA QUALITY VALIDATION
# ---------------------------------------------------------

def validate_customer_data(df):
    """Validate customer records before model training."""

    if df.empty:
        raise ValueError("Dataset is empty")

    missing_values = df[REQUIRED_COLUMNS].isnull().sum()
    missing_values = missing_values[missing_values > 0]

    if not missing_values.empty:
        logger.warning(
            "Missing values detected: %s",
            missing_values.to_dict()
        )

    # Customer ID cannot be missing
    if df["customer_id"].isnull().any():
        raise ValueError("Missing customer IDs found")

    if df["customer_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty customer IDs found")

    # Churn target cannot be missing
    if df["churn"].isnull().any():
        raise ValueError("Missing churn labels found")


    duplicate_ids = df[
                        df["customer_id"].duplicated(keep=False)
                    ]["customer_id"].tolist()

    if duplicate_ids:
        raise ValueError(
            f"Duplicate customer IDs found: {duplicate_ids[:10]}"
        )

    for column in NUMERIC_FEATURES:

        original = df[column]

        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        # Reject non-missing values that cannot be converted
        # notna() = NOT Available (checks whether a value is present / not missing).
        # isna() = Is Not Available (checks whether a value is missing).
        # Find values that were present in the original dataset but became NaN after numeric conversion.
        invalid = original.notna() & converted.isna()

        if invalid.any():
            raise ValueError(
                f"Invalid numeric values in {column}"
            )

        # Reject infinity, but allow NaN for imputation
        if np.isinf(converted.dropna()).any():
            raise ValueError(
                f"Infinite values found in {column}"
            )

        # Reject negative values, but allow NaN
        if (converted.dropna() < 0).any():
            raise ValueError(
                f"Negative values found in {column}"
            )

        df[column] = converted.astype(float)


    # Churn label validation
    churn = pd.to_numeric(df["churn"], errors="coerce")

    if churn.isna().any():
        raise ValueError("Invalid churn labels")

    if not churn.isin([0, 1]).all():
        raise ValueError(
            "Churn must contain only 0 or 1"
        )

    df["churn"] = churn.astype(int)

    # Categorical validation
    df["contract_type"] = (
        df["contract_type"].astype(str).str.strip()
    )

    if df["contract_type"].eq("").any():
        raise ValueError("Empty contract_type values found")

    # Both classes must exist
    if df["churn"].nunique() != 2:
        raise ValueError(
            "Training data must contain both churn classes"
        )

    class_counts = df["churn"].value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "At least two records per churn class are required"
        )

    logger.info("Data-quality validation passed")
    logger.info(
        "Churn distribution: %s",
        class_counts.to_dict()
    )

    return df


def evaluate_thresholds(model, X_test, y_test):

    probabilities = model.predict_proba(X_test)[:, 1]

    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "threshold": threshold,
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(
                y_test, predictions
            ).tolist()
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------
# 5. PREPROCESSING AND MODEL PIPELINE
# ---------------------------------------------------------

def build_model_pipeline():

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    return pipeline


# ---------------------------------------------------------
# 6. MODEL TRAINING AND EVALUATION
# ---------------------------------------------------------

def train_model(df):

    global MODEL_VERSION

    X = df[FEATURES]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    logger.info(
        "Training records: %d | Testing records: %d",
        len(X_train),
        len(X_test)
    )

    pipeline = build_model_pipeline()

    # Preprocessing is fitted only on X_train
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    threshold_results = evaluate_thresholds(
        pipeline,
        X_test,
        y_test
    )

    print("\nTHRESHOLD COMPARISON")
    print(threshold_results.to_string(index=False))

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist()
    }

    MODEL_VERSION = (
        "churn-" +
        datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") +
        "-" +
        uuid.uuid4().hex[:8]
    )

    # Save model and preprocessing together
    joblib.dump(pipeline, MODEL_PATH)

    metadata = {
        "model_name": "customer-churn-logistic-regression",
        "model_version": MODEL_VERSION,
        "algorithm": "LogisticRegression",
        "features": FEATURES,
        "target": "churn",
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "metrics": metrics
    }

    with open(METADATA_PATH, "w") as file:
        json.dump(metadata, file, indent=4)

    logger.info("Model saved: %s", MODEL_PATH)
    logger.info("Model version: %s", MODEL_VERSION)

    return pipeline, metrics, metadata


# ---------------------------------------------------------
# 7. LOAD MODEL ARTIFACTS
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def load_model_bundle():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifact not found. Train the model first."
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model metadata not found."
        )

    pipeline = joblib.load(MODEL_PATH)

    with open(METADATA_PATH) as file:
        metadata = json.load(file)

    return pipeline, metadata


# ---------------------------------------------------------
# 8. PREDICTION FUNCTION
# ---------------------------------------------------------

def predict_customers(records):
    """Accept a list of customer dictionaries."""

    if not records:
        raise ValueError("No customer records supplied")

    input_df = pd.DataFrame(records)

    missing_features = set(FEATURES) - set(input_df.columns)

    if missing_features:
        raise ValueError(
            f"Missing prediction features: "
            f"{sorted(missing_features)}"
        )

    if input_df[FEATURES].isnull().any().any():
        raise ValueError(
            "Missing values in prediction input"
        )

    for column in NUMERIC_FEATURES:

        converted = pd.to_numeric(
            input_df[column],
            errors="coerce"
        )

        if (
            converted.isna().any()
            or not np.isfinite(converted).all()
            or (converted < 0).any()
        ):
            raise ValueError(
                f"Invalid prediction values in {column}"
            )

        input_df[column] = converted.astype(float)

    input_df["contract_type"] = (
        input_df["contract_type"].astype(str).str.strip()
    )

    if input_df["contract_type"].eq("").any():
        raise ValueError("Empty contract_type values")

    pipeline, metadata = load_model_bundle()

    X = input_df[FEATURES]

    predictions = pipeline.predict(X)

    probabilities = pipeline.predict_proba(X)[:, 1]

    results = []

    for index, record in enumerate(records):

        result = {
            "customer_id": str(
                record.get("customer_id", "UNKNOWN")
            ),
            "model_version": metadata["model_version"],
            "churn_prediction": int(predictions[index]),
            "churn_probability": round(
                float(probabilities[index]), 4
            ),
            "prediction_time": datetime.now(
                timezone.utc
            ).isoformat()
        }

        results.append(result)

        # Append prediction to JSON Lines audit log
        with open(PREDICTION_LOG, "a") as file:
            file.write(
                json.dumps(result) + "\n"
            )

    logger.info(
        "Generated %d predictions using %s",
        len(results),
        metadata["model_version"]
    )

    return results


# ---------------------------------------------------------
# 9. FASTAPI REST API
# ---------------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production-style ML inference service",
    version="1.0.0"
)


class CustomerRecord(BaseModel):

    customer_id: str = Field(min_length=1)

    tenure_months: float = Field(ge=0)

    monthly_charges: float = Field(ge=0)

    support_calls: float = Field(ge=0)

    contract_type: str = Field(min_length=1)


class PredictionRequest(BaseModel):

    records: list[CustomerRecord]


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "customer-churn-api"
    }


@app.get("/ready")
def readiness():

    try:
        _, metadata = load_model_bundle()

        return {
            "status": "ready",
            "model_version": metadata["model_version"]
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


@app.get("/model/info")
def model_info():

    try:
        _, metadata = load_model_bundle()
        return metadata

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        records = [
            record.model_dump()
            for record in request.records
        ]

        return {
            "model_version": load_model_bundle()[1][
                "model_version"
            ],
            "predictions": predict_customers(records)
        }

    except (ValueError, FileNotFoundError) as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:

        logger.exception("Prediction failure")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )


def validate_candidate_model(
    candidate_metrics,
    production_metrics,
    fairness_passed
):
    pass

# ---------------------------------------------------------
# 10. MAIN EXECUTION
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["train"]
    )

    args = parser.parse_args()

    if args.command == "train":

        data = load_customer_data()

        data = validate_customer_data(data)

        pipeline, metrics, metadata = train_model(data)

        print("\nMODEL TRAINING COMPLETED")
        print("=" * 50)

        print("Model version:", metadata["model_version"])

        print("\nEvaluation metrics:")

        for key, value in metrics.items():
            print(f"{key}: {value}")

        print("\nArtifacts:")
        print("Model:", MODEL_PATH)
        print("Metadata:", METADATA_PATH)
