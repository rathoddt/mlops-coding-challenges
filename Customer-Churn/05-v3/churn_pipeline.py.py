import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific telecom churn features without target leakage."""
    data = df.copy()

    # Coerce TotalCharges if formatted as string with whitespace
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    # Domain ratios & interaction features
    if {"TotalCharges", "tenure"}.issubset(data.columns):
        data["avg_monthly_spend"] = np.where(
            data["tenure"] > 0,
            data["TotalCharges"] / data["tenure"],
            data.get("MonthlyCharges", 0.0),
        )

    if {"MonthlyCharges", "avg_monthly_spend"}.issubset(data.columns):
        data["spend_delta"] = data["MonthlyCharges"] - data["avg_monthly_spend"]

    if "tenure" in data.columns:
        data["is_new_customer"] = (data["tenure"] <= 6).astype(int)

    return data


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free preprocessing pipeline for numeric and categorical columns."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def evaluate_champion_challenger(
    champion_auc: float,
    challenger_auc: float,
    champion_recall: float = 0.0,
    challenger_recall: float = 0.0,
    threshold: float = 0.015,
    max_recall_drop: float = 0.05,
) -> bool:
    """
    Promotion gate:
    1. Challenger ROC-AUC must beat Champion by at least `threshold`.
    2. Challenger Recall must not drop by more than `max_recall_drop`.
    """
    auc_gain = challenger_auc - champion_auc
    recall_drop = champion_recall - challenger_recall

    return bool((auc_gain >= threshold) and (recall_drop <= max_recall_drop))


def train_and_predict(
    train_path: str = "telco_churn_train.csv",
    test_path: str = "telco_churn_test.csv",
    output_path: str = "predictions.csv",
    champion_metrics: dict | None = None,
) -> dict:
    """End-to-end training, cross-validation, gating, and inference."""
    if champion_metrics is None:
        # Default baseline metrics representing current production champion
        champion_metrics = {"auc": 0.820, "recall": 0.720}

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    id_col = "customer_id" if "customer_id" in test_df.columns else "customerID"
    target_col = "Churn"

    # Map string targets ('Yes'/'No') to binary if needed
    # if train_df[target_col].dtype == object:
    #     y = train_df[target_col].map({"Yes": 1, "No": 0}).astype(int)
    # else:
    #     y = train_df[target_col].astype(int)

    if pd.api.types.is_string_dtype(train_df[target_col]):
        y = train_df[target_col].map({"Yes": 1, "No": 0}).astype(int)
    else:
        y = train_df[target_col].astype(int)


    # Feature engineering
    X_raw = engineer_features(train_df.drop(columns=[target_col, id_col], errors="ignore"))
    X_test_raw = engineer_features(test_df.drop(columns=[id_col], errors="ignore"))

    # Handle class imbalance dynamically
    neg_count = (y == 0).sum()
    pos_count = max((y == 1).sum(), 1)
    scale_pos_weight = neg_count / pos_count

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X_raw))
    test_preds = np.zeros(len(X_test_raw))

    lgb_params = {
        "objective": "binary",
        "metric": ["auc", "average_precision"],
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "n_estimators": 500,
        "verbose": -1,
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_raw, y)):
        X_tr, y_tr = X_raw.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X_raw.iloc[val_idx], y.iloc[val_idx]

        preprocessor = build_preprocessor(X_tr)
        X_tr_proc = preprocessor.fit_transform(X_tr)
        X_va_proc = preprocessor.transform(X_va)
        X_te_proc = preprocessor.transform(X_test_raw)

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_tr_proc,
            y_tr,
            eval_set=[(X_va_proc, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        oof_preds[val_idx] = model.predict_proba(X_va_proc)[:, 1]
        test_preds += model.predict_proba(X_te_proc)[:, 1] / skf.n_splits

    # Out-of-fold validation metrics
    challenger_auc = roc_auc_score(y, oof_preds)
    challenger_pr_auc = average_precision_score(y, oof_preds)
    challenger_recall = recall_score(y, (oof_preds >= 0.5).astype(int))

    promote = evaluate_champion_challenger(
        champion_auc=champion_metrics["auc"],
        challenger_auc=challenger_auc,
        champion_recall=champion_metrics["recall"],
        challenger_recall=challenger_recall,
        threshold=0.015,
        max_recall_drop=0.05,
    )

    # Save submission file
    submission = pd.DataFrame(
        {
            "customer_id": test_df[id_col],
            "churn_probability": np.clip(test_preds, 0.0, 1.0),
        }
    )
    submission.to_csv(output_path, index=False)

    return {
        "challenger_roc_auc": round(challenger_auc, 4),
        "challenger_pr_auc": round(challenger_pr_auc, 4),
        "challenger_recall": round(challenger_recall, 4),
        "promote_to_production": promote,
    }


if __name__ == "__main__":
    results = train_and_predict()
    print("Validation Summary:", results)
