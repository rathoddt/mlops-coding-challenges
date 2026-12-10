"""
NimbusTel monthly churn pipeline -- complete every function marked TODO.

Rules
- Python 3.9+, pandas, numpy, scikit-learn only.
- Do NOT change function names or signatures.
- Use SEED for every random operation so results are reproducible.
- Read data_dictionary.md carefully: not every column may be used as a model input.
"""
import hashlib
import json
import math
from pathlib import Path
from pyexpat import features

import numpy as np
import pandas as pd

ID_COL = "customer_id"
MONTH_COL = "snapshot_month"
TARGET = "churn_30d"
FEATURES_NUMERIC = ["tenure_months", "monthly_charge", "data_mb_30d", "calls_30d",
                    "support_tickets_90d", "late_payments_6m", "device_age_months"]
REQUIRED_COLUMNS = ["customer_id", "snapshot_month", "tenure_months", "plan_type", "monthly_charge",
                    "data_mb_30d", "calls_30d", "support_tickets_90d", "late_payments_6m",
                    "device_age_months", "contract_months_left", "region", "closure_request_flag",
                    "churn_30d"]
SEED = 42


def load_and_clean(path):
    """
    Read the CSV at `path` and return a clean DataFrame with exactly REQUIRED_COLUMNS, in that order.
    Steps, in this order:
      1. Raise ValueError if a required column is missing.
      2. Strip leading/trailing whitespace from the text columns plan_type and region.
      3. Drop rows where churn_30d is missing.
      4. Drop duplicate (customer_id, snapshot_month) rows, keeping the first occurrence.
      5. Cast churn_30d to int and reset the index (0..n-1).
    Do NOT impute missing numeric values here. The model must handle them itself so that
    imputation is fitted on training data only.
    """
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    missing = set(REQUIRED_COLUMNS) - set(columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = pd.read_csv(path)
    df[["plan_type", "region"]] = df[["plan_type", "region"]].astype(str).str.strip()
    df = df.dropna(subset=[TARGET])
    df = df.drop_duplicates(subset=[ID_COL, MONTH_COL], keep="first")
    df[TARGET] = df[TARGET].astype(int)
    df = df.reset_index(drop=True)
    return df


def time_split(df, train_end="2025-09", val_month="2025-10", test_start="2025-11"):
    """
    Split by snapshot_month (strings like "2025-09" compare correctly) and return (train, val, test):
      train: snapshot_month <= train_end
      val  : snapshot_month == val_month
      test : snapshot_month >= test_start
    Never split customers at random: the model is used to predict future months.
    Return frames with their index reset to 0..n-1.
    """
    train = df[df[MONTH_COL] <= train_end].reset_index(drop=True)
    val = df[df[MONTH_COL] == val_month].reset_index(drop=True)
    test = df[df[MONTH_COL] >= test_start].reset_index(drop=True)
    return train, val, test


def select_features(df):
    """
    Return the list of column names the model may use as inputs.
    Only include information that is known on the snapshot date and has predictive meaning.
    Exclude identifiers, the snapshot month, the target, and anything recorded after the snapshot
    (see data_dictionary.md).
    """
    columns = df.columns.tolist()
    exclude = {ID_COL, MONTH_COL, TARGET, "contract_months_left", "closure_request_flag"}
    features = [c for c in columns if c not in exclude]
    return features

def train_model(train_df, features, seed=SEED):
    """
    Fit and return a model (any object that `score` understands) using only `features`.
    - Text (non-numeric) columns are categorical; numeric columns may contain missing values.
    - Must cope with missing numeric values and with unseen category values at scoring time.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    y = train_df[TARGET]
    X = train_df[features]
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=[object]).columns.tolist()   
    return Pipeline(steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="mean"), numeric_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
            ]
        )),
        ("scaler", StandardScaler(with_mean=False)),
        ("classifier", RandomForestClassifier(random_state=seed))
    ]).fit(X, y)


def score(model, df):
    """
    Return a 1-D numpy array of churn probabilities in [0, 1], one per row of `df`, in row order.
    `df` may be missing the target and any column that was not a model feature.
    Scores must not depend on customer_id or snapshot_month.
    """
    X = df[features]  # Use only the features the model was trained on
    return model.predict_proba(X)[:, 1]  # Return probabilities of the positive class   


def evaluate(y_true, y_score):
    """
    Return a dict with these keys, each rounded to 4 decimals:
      "auc"                  ROC AUC
      "pr_auc"               average precision
      "precision_top_decile" share of churners among the top k customers by score,
                             where k = ceil(n / 10) (use integer arithmetic) and ties keep input order
      "lift_top_decile"      precision_top_decile / overall churn rate
    Raise ValueError if the inputs are empty, differ in length, or contain only one class.
    """
    actual = np.asarray(y_true)
    predicted = np.asarray(y_score)
    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("Inputs must not be empty")
    if len(actual) != len(predicted):
        raise ValueError("Inputs must have the same length")
    if len(np.unique(actual)) < 2:
        raise ValueError("Inputs must contain at least two classes")
    actual = actual.astype(int)
    from sklearn.metrics import roc_auc_score, average_precision_score
    auc = roc_auc_score(actual, predicted)
    pr_auc = average_precision_score(actual, predicted)
    n = len(actual)
    k = (n + 9) // 10  # ceil(n / 10)
    top_k_indices = np.argsort(-predicted)[:k]  # Indices of the top k scores
    precision_top_decile = actual[top_k_indices].mean()
    overall_churn_rate = actual.mean()
    lift_top_decile = precision_top_decile / overall_churn_rate if overall_churn_rate > 0 else float('inf')
    return {
        "auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision_top_decile": round(precision_top_decile, 4),
        "lift_top_decile": round(lift_top_decile, 4)
    }


def psi(expected, actual, bins=10, eps=1e-6):
    """
    Population Stability Index of `actual` against `expected` (any array-like of numbers).
    - Bin edges are the unique quantiles of `expected` at 1/bins, 2/bins, ... (outer bins are open-ended,
      so values outside the baseline range fall into the first or last bin).
    - Replace zero proportions with `eps`.
    - PSI = sum((a_i - e_i) * ln(a_i / e_i)), returned as a float rounded to 4 decimals.
    - A constant `expected` (a single bin) must not crash.
    - Raise ValueError if `expected` or `actual` is empty.
    """
    baseline = np.asarray(expected)
    current = np.asarray(actual)
    if len(baseline) == 0 or len(current) == 0:
        raise ValueError("Inputs must not be empty")
    quantiles = np.unique(np.quantile(baseline, np.linspace(0, 1, bins + 1)))
    baseline_bins = np.digitize(baseline, quantiles, right=True)
    current_bins = np.digitize(current, quantiles, right=True)
    baseline_counts = np.bincount(baseline_bins, minlength=len(quantiles) + 1)[1:]  # Skip bin 0
    current_counts = np.bincount(current_bins, minlength=len(quantiles) + 1)[1:]  # Skip bin 0
    baseline_props = baseline_counts / len(baseline)
    current_props = current_counts / len(current)
    baseline_props = np.where(baseline_props == 0, eps, baseline_props)
    current_props = np.where(current_props == 0, eps, current_props)
    psi_value = np.sum((current_props - baseline_props) * np.log(current_props / baseline_props))
    return round(psi_value, 4)


def drift_report(baseline_df, current_df, features, warn=0.10, retrain=0.25):
    """
    For each feature in `features` return (feature, psi, status), ignoring missing values.
      status = "OK" if psi < warn, "WARN" if warn <= psi < retrain, otherwise "RETRAIN".
    Sort by psi descending (ties by feature name). A feature absent from current_df is reported as
    (feature, None, "MISSING") and placed at the end.
    """
    report = []
    for feature in features:
        if feature not in current_df.columns:
            report.append((feature, None, "MISSING"))
            continue
        baseline_values = baseline_df[feature].dropna()
        current_values = current_df[feature].dropna()
        psi_value = psi(baseline_values, current_values)
        if psi_value < warn:
            status = "OK"
        elif psi_value < retrain:
            status = "WARN"
        else:
            status = "RETRAIN"
        report.append((feature, psi_value, status))
    report.sort(key=lambda x: (x[1] is None, -x[1] if x[1] is not None else 0, x[0]))
    return report


def retrain_decision(baseline_auc, current_auc, max_psi):
    """
    Return "RETRAIN", "MONITOR" or "OK".
      drop = round(baseline_auc - current_auc, 6)   # round first to avoid float noise
      "RETRAIN" if drop > 0.03  or max_psi >= 0.25
      "MONITOR" if drop > 0.015 or max_psi >= 0.10
      otherwise "OK"
    """
    drop = round(baseline_auc - current_auc, 6)
    if drop > 0.03 or max_psi >= 0.25:
        return "RETRAIN"
    elif drop > 0.015 or max_psi >= 0.10:
        return "MONITOR"
    else:
        return "OK"


def main(data_path="customers.csv", out_dir="outputs"):
    """
    End-to-end run. Create `out_dir` if needed and write:
      predictions.csv   columns customer_id, snapshot_month, churn_score   (test months only)
      metrics.json      the evaluate() results (on the test months) plus
                        "features_used" (list), "data_hash" (SHA-256 hex digest of the CSV file bytes),
                        and "seed"
      drift_report.csv  columns feature, psi, status over FEATURES_NUMERIC (train vs test)
      model_card.md     at most 10 lines: features used, features excluded and why, metrics, risks,
                        retraining recommendation
    Use time_split with the default arguments and train on the train part only. Return the metrics dict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_clean(data_path)
    train_df, val_df, test_df = time_split(df)
    features = select_features(train_df)
    model = train_model(train_df, features)
    test_scores = score(model, test_df)
    metrics = evaluate(test_df[TARGET], test_scores)
    metrics["features_used"] = features
    with open(data_path, "rb") as f:
        data_bytes = f.read()
    metrics["data_hash"] = hashlib.sha256(data_bytes).hexdigest()
    metrics["seed"] = SEED
    pd.DataFrame({
        "customer_id": test_df[ID_COL],
        "snapshot_month": test_df[MONTH_COL],
        "churn_score": test_scores
    }).to_csv(out_dir / "predictions.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    drift = drift_report(train_df, test_df, FEATURES_NUMERIC)
    pd.DataFrame(drift, columns=["feature", "psi", "status"]).to_csv(out_dir / "drift_report.csv", index=False)
    with open(out_dir / "model_card.md", "w") as f:
        f.write("# Model Card\n\n")
        f.write("## Features Used\n")
        f.write(", ".join(features) + "\n\n")
        f.write("## Features Excluded\n")
        excluded = set(REQUIRED_COLUMNS) - set(features)
        f.write(", ".join(excluded) + "\n\n")
        f.write("## Metrics\n")
        for key, value in metrics.items():
            f.write(f"- {key}: {value}\n")
        f.write("\n## Risks\n")
        f.write("Potential risks include model drift, data quality issues, and fairness concerns.\n\n")
        f.write("## Retraining Recommendation\n")
        max_psi = max((psi for _, psi, status in drift if psi is not None), default=0)
        retrain_status = retrain_decision(metrics["auc"], metrics["auc"], max_psi)
        f.write(f"Recommendation: {retrain_status}\n")
    return metrics


if __name__ == "__main__":
    print(main())
    
