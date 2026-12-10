"""Reference solution (instructor only)."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COL = "customer_id"
MONTH_COL = "snapshot_month"
TARGET = "churn_30d"
FEATURES_NUMERIC = ["tenure_months", "monthly_charge", "data_mb_30d", "calls_30d",
                    "support_tickets_90d", "late_payments_6m", "device_age_months"]
REQUIRED_COLUMNS = ["customer_id", "snapshot_month", "tenure_months", "plan_type", "monthly_charge",
                    "data_mb_30d", "calls_30d", "support_tickets_90d", "late_payments_6m",
                    "device_age_months", "contract_months_left", "region", "closure_request_flag",
                    "churn_30d"]
LEAKY = ["closure_request_flag"]
SEED = 42


def load_and_clean(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    for c in ["plan_type", "region"]:
        df[c] = df[c].astype(str).str.strip()
    df = df.dropna(subset=[TARGET])
    df = df.drop_duplicates(subset=[ID_COL, MONTH_COL], keep="first")
    df[TARGET] = df[TARGET].astype(int)
    return df[REQUIRED_COLUMNS].reset_index(drop=True)


def time_split(df, train_end="2025-09", val_month="2025-10", test_start="2025-11"):
    m = df[MONTH_COL]
    return (df[m <= train_end].reset_index(drop=True),
            df[m == val_month].reset_index(drop=True),
            df[m >= test_start].reset_index(drop=True))


def select_features(df):
    excluded = {ID_COL, MONTH_COL, TARGET, *LEAKY}
    return [c for c in df.columns if c not in excluded]


def train_model(train_df, features, seed=SEED):
    cat = [c for c in features if not pd.api.types.is_numeric_dtype(train_df[c])]
    num = [c for c in features if c not in cat]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, random_state=seed))])
    return model.fit(train_df[features], train_df[TARGET])


def score(model, df):
    return model.predict_proba(df)[:, 1]


def evaluate(y_true, y_score):
    y = np.asarray(y_true); s = np.asarray(y_score, dtype=float)
    if len(y) == 0 or len(y) != len(s):
        raise ValueError("empty or mismatched inputs")
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("need both classes")
    k = -(-len(y) // 10)
    order = np.argsort(-s, kind="stable")
    prec = float(y[order[:k]].mean())
    return {"auc": round(float(roc_auc_score(y, s)), 4),
            "pr_auc": round(float(average_precision_score(y, s)), 4),
            "precision_top_decile": round(prec, 4),
            "lift_top_decile": round(prec / float(y.mean()), 4)}


def psi(expected, actual, bins=10, eps=1e-6):
    e = np.asarray(expected, dtype=float); a = np.asarray(actual, dtype=float)
    if e.size == 0 or a.size == 0:
        raise ValueError("empty input")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    ei = np.searchsorted(edges, e, side="right"); ai = np.searchsorted(edges, a, side="right")
    ep = np.bincount(ei, minlength=len(edges) + 1) / e.size
    ap = np.bincount(ai, minlength=len(edges) + 1) / a.size
    ep = np.where(ep == 0, eps, ep); ap = np.where(ap == 0, eps, ap)
    return round(float(np.sum((ap - ep) * np.log(ap / ep))), 4)


def drift_report(baseline_df, current_df, features, warn=0.10, retrain=0.25):
    rows, missing = [], []
    for f in features:
        if f not in current_df.columns:
            missing.append((f, None, "MISSING")); continue
        v = psi(baseline_df[f].dropna(), current_df[f].dropna())
        rows.append((f, v, "OK" if v < warn else ("WARN" if v < retrain else "RETRAIN")))
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows + missing


def retrain_decision(baseline_auc, current_auc, max_psi):
    drop = round(baseline_auc - current_auc, 6)
    if drop > 0.03 or max_psi >= 0.25:
        return "RETRAIN"
    if drop > 0.015 or max_psi >= 0.10:
        return "MONITOR"
    return "OK"


def main(data_path="customers.csv", out_dir="outputs"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = load_and_clean(data_path)
    train, val, test = time_split(df)
    feats = select_features(train)
    model = train_model(train, feats)
    s = score(model, test)
    m = evaluate(test[TARGET], s)
    report = drift_report(train, test, FEATURES_NUMERIC)
    metrics = {**m, "features_used": feats,
               "data_hash": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(), "seed": SEED}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({ID_COL: test[ID_COL], MONTH_COL: test[MONTH_COL], "churn_score": s}).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(report, columns=["feature", "psi", "status"]).to_csv(out / "drift_report.csv", index=False)
    top = max(r for r in report if r[1] is not None)
    (out / "model_card.md").write_text(
        "# Churn model card\n"
        f"- Features used: {', '.join(feats)}\n"
        "- Excluded: customer_id, snapshot_month, churn_30d, closure_request_flag "
        "(recorded in the outcome window, so it leaks the label)\n"
        f"- Test AUC {m['auc']}, PR-AUC {m['pr_auc']}, top-decile lift {m['lift_top_decile']}\n"
        f"- Risks: tariff change shifted data_mb_30d (largest PSI {top[1]} on {top[0]}); data is time-ordered\n"
        "- Recommendation: " + retrain_decision(m["auc"], m["auc"], top[1]) + "\n")
    return metrics


if __name__ == "__main__":
    print(main())
