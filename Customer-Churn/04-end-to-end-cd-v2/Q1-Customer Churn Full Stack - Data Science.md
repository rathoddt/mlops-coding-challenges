# Q1. Customer Churn (Full Stack / Data Science)

NCS ML Ops Engineer Test, section 1 of 27. Suggested time: 45 minutes. Weight: 35%.

Contents: (A) candidate-facing material, (B) instructor-only material (scoring, hidden-test design, reference solution, data generator, test code).

---

# Part A. Candidate-facing material

### Q1. Customer Churn

NimbusTel is a mobile operator. `customers.csv` has 12 monthly snapshots (2025-01 to 2025-12).
`churn_30d = 1` means the customer left within 30 days of the snapshot. Read `data_dictionary.md` first.

Complete every function marked `TODO` in `churn_pipeline.py`. Keep the function names and signatures unchanged.

#### What to build
1. `load_and_clean`: read, tidy and de-duplicate the data (no imputation here).
2. `time_split`: train 2025-01 to 09, validation 2025-10, test 2025-11 to 12. No random splits.
3. `select_features`, `train_model`, `score`: any scikit-learn model. It must handle missing values and unseen categories.
4. `evaluate`: AUC, PR-AUC, top-decile precision and lift.
5. `psi`, `drift_report`: Population Stability Index per numeric feature with OK / WARN / RETRAIN status.
6. `retrain_decision`: OK / MONITOR / RETRAIN from AUC drop and drift.
7. `main`: run the full pipeline and write `predictions.csv`, `metrics.json`, `drift_report.csv` and `model_card.md` into `outputs/`.

#### Run
```
pip install -r requirements.txt
python churn_pipeline.py
```
Your solution is scored by hidden tests, including a hold-out of later months you do not have. Think about what would be known in production on the snapshot date.

### Data dictionary: customers.csv

One row per customer per monthly snapshot (12 snapshots, 2025-01 to 2025-12, 3,000 customers each, 36,000 rows).
The model is scored on the last day of each month, and churn is observed over the following 30 days.

| Column | Type | Description |
|---|---|---|
| customer_id | string | Customer identifier for that snapshot row |
| snapshot_month | string (YYYY-MM) | Month of the snapshot |
| tenure_months | int | Months since the customer joined, at the snapshot |
| plan_type | string | PREPAID, POSTPAID or ENTERPRISE |
| monthly_charge | float | Monthly bill amount at the snapshot (about 3% missing) |
| data_mb_30d | float | Data used in the 30 days before the snapshot |
| calls_30d | int | Calls made in the 30 days before the snapshot |
| support_tickets_90d | int | Support tickets raised in the 90 days before the snapshot |
| late_payments_6m | int | Late payments in the 6 months before the snapshot |
| device_age_months | int | Age of the customer's handset |
| contract_months_left | float | Months left on contract at the snapshot (empty for PREPAID) |
| region | string | Circle code: MH, KA, DL, TN, GJ |
| closure_request_flag | int (0/1) | 1 if the customer raised a closure request (recorded by the CRM in the 30-day outcome window) |
| churn_30d | int (0/1) | Target: 1 if the customer churned within 30 days after the snapshot |

## Starter file: `churn_pipeline.py`

```python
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
    raise NotImplementedError  # TODO


def time_split(df, train_end="2025-09", val_month="2025-10", test_start="2025-11"):
    """
    Split by snapshot_month (strings like "2025-09" compare correctly) and return (train, val, test):
      train: snapshot_month <= train_end
      val  : snapshot_month == val_month
      test : snapshot_month >= test_start
    Never split customers at random: the model is used to predict future months.
    Return frames with their index reset to 0..n-1.
    """
    raise NotImplementedError  # TODO


def select_features(df):
    """
    Return the list of column names the model may use as inputs.
    Only include information that is known on the snapshot date and has predictive meaning.
    Exclude identifiers, the snapshot month, the target, and anything recorded after the snapshot
    (see data_dictionary.md).
    """
    raise NotImplementedError  # TODO


def train_model(train_df, features, seed=SEED):
    """
    Fit and return a model (any object that `score` understands) using only `features`.
    - Text (non-numeric) columns are categorical; numeric columns may contain missing values.
    - Must cope with missing numeric values and with unseen category values at scoring time.
    """
    raise NotImplementedError  # TODO


def score(model, df):
    """
    Return a 1-D numpy array of churn probabilities in [0, 1], one per row of `df`, in row order.
    `df` may be missing the target and any column that was not a model feature.
    Scores must not depend on customer_id or snapshot_month.
    """
    raise NotImplementedError  # TODO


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
    raise NotImplementedError  # TODO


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
    raise NotImplementedError  # TODO


def drift_report(baseline_df, current_df, features, warn=0.10, retrain=0.25):
    """
    For each feature in `features` return (feature, psi, status), ignoring missing values.
      status = "OK" if psi < warn, "WARN" if warn <= psi < retrain, otherwise "RETRAIN".
    Sort by psi descending (ties by feature name). A feature absent from current_df is reported as
    (feature, None, "MISSING") and placed at the end.
    """
    raise NotImplementedError  # TODO


def retrain_decision(baseline_auc, current_auc, max_psi):
    """
    Return "RETRAIN", "MONITOR" or "OK".
      drop = round(baseline_auc - current_auc, 6)   # round first to avoid float noise
      "RETRAIN" if drop > 0.03  or max_psi >= 0.25
      "MONITOR" if drop > 0.015 or max_psi >= 0.10
      otherwise "OK"
    """
    raise NotImplementedError  # TODO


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
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    print(main())
```

## `requirements.txt`

```text
numpy
pandas
scikit-learn
pytest
```

## `customers.csv`

The 36,000-row dataset (12 monthly snapshots) is produced by the generator in Part B (`python generate_data.py`). First rows for reference:

```csv
customer_id,snapshot_month,tenure_months,plan_type,monthly_charge,data_mb_30d,calls_30d,support_tickets_90d,late_payments_6m,device_age_months,contract_months_left,region,closure_request_flag,churn_30d
C0000001,2025-01,11,POSTPAID,609.9,2268.2,115,3,0,17,5.0,DL,0,0
C0000002,2025-01,93,ENTERPRISE,1591.01,775.8,117,0,1,29,23.0,TN,0,0
C0000003,2025-01,78,PREPAID,186.62,1724.3,121,0,1,52,,TN,0,0
```

---

# Part B. Instructor-only material (do not share with candidates)

### Q1 Customer Churn (monthly snapshots): grader guide (instructor only; do not share with candidates)

#### Contents
| File | Purpose |
|---|---|
| `test_churn_pipeline.py`, `conftest.py` | Weighted pytest autograder (17 tests, 100 points) |
| `hidden_holdout.csv` | 6,000 unseen rows (snapshots 2026-01 and 2026-02, same columns as `customers.csv`) used for the AUC tests |
| `reference/churn_pipeline.py` | Reference solution (scores 100/100; the empty stub scores 0/100) |
| `generate_data.py` | Regenerates `customers.csv` (36,000 rows) and `hidden_holdout.csv` |

#### Run
```
CANDIDATE_DIR=/path/to/candidate_submission python -m pytest -q
```
`CANDIDATE_DIR` must contain the candidate's `churn_pipeline.py` and `customers.csv`. The run prints `SCORE: x/100` and writes `score.json` (per-test detail; override the path with `SCORE_OUT`).

#### Scoring (100)
| Area | Pts | What it catches |
|---|---|---|
| load_and_clean (2 tests) | 10 | Whitespace, duplicates on (customer_id, snapshot_month), missing target, global imputation |
| time_split | 10 | Random splits, wrong boundaries, overlapping months, index not reset |
| select_features | 10 | **Leakage**: `closure_request_flag` (recorded in the outcome window), ids, month and target as inputs |
| train_model / score | 10 | NaN or unseen-category crashes; dependence on ids, month or target columns |
| Hold-out AUC (2 tests) | 10 | AUC between 0.72 and 0.90 (5), and at least 0.745 and below 0.90 (5). Above 0.90 signals leakage |
| evaluate (2 tests) | 10 | Wrong top-decile size (k = ceil(n/10)), lift errors, missing validation |
| psi (2 tests) | 10 | Constant baselines, out-of-range values, empty input |
| drift_report (2 tests) | 10 | Ordering, thresholds, MISSING handling |
| retrain_decision | 5 | Boundary conditions with float noise (a drop of exactly 0.03 or 0.015) |
| main outputs and lineage (3 tests) | 15 | Missing artifacts, wrong data hash or seed, metrics not reproducible from predictions, expected drift (`data_mb_30d` WARN) |

Reference results: logistic regression reaches about 0.77 AUC on the hidden hold-out. The same model with the leaky column reaches about 0.98, which the grader treats as a failure. PSI of `data_mb_30d` (train vs test months) is about 0.18, i.e. WARN, caused by the simulated October 2025 tariff change.

#### Manual review (optional, not scored)
Read `outputs/model_card.md`: does it name the excluded features and why (especially `closure_request_flag`), state metrics, mention the tariff-driven drift and give an honest retraining recommendation?

#### HackerRank setup note
This is a standard pytest layout. HackerRank's project-based (Full Stack / Data Science) question types have their own packaging and run-command configuration, so map the run command above and the candidate folder to the platform's setup screen. I could not check that screen from here.

## Dataset generator: `generate_data.py`

```python
"""Synthetic NimbusTel churn data (monthly snapshots). Run: python generate_data.py"""
import numpy as np, pandas as pd

def make(months, n_per_month, seed, start_id=1):
    rng = np.random.default_rng(seed)
    sig = lambda z: 1 / (1 + np.exp(-z))
    frames, uid = [], start_id
    for label in months:
        n = n_per_month
        tenure = rng.integers(1, 120, n)
        plan = rng.choice(["PREPAID", "POSTPAID", "ENTERPRISE"], n, p=[.5, .4, .1])
        base = np.select([plan == "PREPAID", plan == "POSTPAID"], [250, 600], 1800)
        charge = (base + rng.normal(0, base * .25, n)).clip(50)
        data_mb = rng.gamma(2.0, 900 * (1.35 if label >= "2025-10" else 1.0), n)   # tariff change from Oct 2025
        calls = rng.poisson(120, n); tickets = rng.poisson(0.8, n); late = rng.poisson(0.5, n)
        dev_age = rng.integers(1, 60, n)
        left = np.where(plan == "PREPAID", np.nan, rng.integers(0, 24, n))
        z = (-2.0 - 0.02*tenure + 0.45*tickets + 0.55*late - 0.0003*data_mb + 0.012*dev_age
             + (plan == "PREPAID")*0.6 + np.nan_to_num(left < 3)*0.5)
        churn = (rng.random(n) < sig(z)).astype(int)
        df = pd.DataFrame({
            "customer_id": [f"C{uid + i:07d}" for i in range(n)], "snapshot_month": label,
            "tenure_months": tenure, "plan_type": plan, "monthly_charge": charge.round(2),
            "data_mb_30d": data_mb.round(1), "calls_30d": calls, "support_tickets_90d": tickets,
            "late_payments_6m": late, "device_age_months": dev_age, "contract_months_left": left,
            "region": rng.choice(["MH", "KA", "DL", "TN", "GJ"], n),
            "closure_request_flag": ((churn == 1) & (rng.random(n) < .9)).astype(int),   # LEAKY: recorded after the snapshot
            "churn_30d": churn})
        df.loc[rng.random(n) < .03, "monthly_charge"] = np.nan
        frames.append(df); uid += n
    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    train_months = [f"2025-{m:02d}" for m in range(1, 13)]
    d = make(train_months, 3000, 42);  d.to_csv("../candidate/customers.csv", index=False)
    h = make(["2026-01", "2026-02"], 3000, 99, start_id=900001); h.to_csv("hidden_holdout.csv", index=False)
    print(d.shape, round(d.churn_30d.mean(), 3), h.shape, round(h.churn_30d.mean(), 3))
```

## Reference solution: `reference/churn_pipeline.py`

```python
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
```

## Scoring plugin: `conftest.py`

```python
"""Weighted scoring plugin. Prints SCORE: x/100 and writes score.json."""
import json, os
import pytest

_points, _results = {}, {}

def pytest_configure(config):
    config.addinivalue_line("markers", "points(n): weight of this test")

def pytest_collection_modifyitems(items):
    for it in items:
        m = it.get_closest_marker("points")
        _points[it.nodeid] = m.args[0] if m else 0

def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.failed):
        _results[report.nodeid] = report.passed and report.when == "call"

def pytest_sessionfinish(session, exitstatus):
    total = sum(_points.values())
    earned = sum(p for n, p in _points.items() if _results.get(n))
    detail = {n.split("::")[-1]: {"points": p, "passed": bool(_results.get(n))} for n, p in _points.items()}
    print(f"\nSCORE: {earned}/{total}")
    with open(os.environ.get("SCORE_OUT", "score.json"), "w") as f:
        json.dump({"score": earned, "total": total, "tests": detail}, f, indent=2)
```

## Autograder tests: `test_churn_pipeline.py`

```python
import hashlib, importlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
CAND = Path(os.environ.get("CANDIDATE_DIR", HERE.parent / "candidate"))
DATA = CAND / "customers.csv"
HOLDOUT = HERE / "hidden_holdout.csv"
pts = pytest.mark.points
LEAKY, BANNED = "closure_request_flag", ["customer_id", "snapshot_month", "churn_30d", "closure_request_flag"]


@pytest.fixture(scope="session")
def mod():
    sys.path.insert(0, str(CAND))
    return importlib.import_module("churn_pipeline")

@pytest.fixture(scope="session")
def raw():
    return pd.read_csv(DATA)

@pytest.fixture(scope="session")
def holdout_auc(mod, raw):
    train = raw[raw["snapshot_month"] <= "2025-10"].reset_index(drop=True)
    feats = mod.select_features(train)
    model = mod.train_model(train, feats)
    ho = pd.read_csv(HOLDOUT)
    return roc_auc_score(ho["churn_30d"], mod.score(model, ho))


# ---- load_and_clean (10) ----------------------------------------------------
@pts(5)
def test_load_and_clean_messy_file(mod, tmp_path):
    p = tmp_path / "messy.csv"
    p.write_text(
        "customer_id,snapshot_month,tenure_months,plan_type,monthly_charge,data_mb_30d,calls_30d,"
        "support_tickets_90d,late_payments_6m,device_age_months,contract_months_left,region,"
        "closure_request_flag,churn_30d\n"
        "A1,2025-01,10,PREPAID ,50.0,100,5,1,0,12,,MH,0,0\n"
        "A1,2025-01,10,PREPAID,50.0,100,5,1,0,12,,MH,0,0\n"
        "A1,2025-02,11, POSTPAID,55.0,110,6,1,0,13,5,MH,0,1\n"
        "A2,2025-01,5,PREPAID,,90,2,0,1,20,,KA,0,\n"
        "A3,2025-01,7,POSTPAID,60.0,80,3,2,0,30,8, DL ,1,1.0\n")
    df = mod.load_and_clean(str(p))
    assert list(zip(df["customer_id"], df["snapshot_month"])) == [("A1", "2025-01"), ("A1", "2025-02"), ("A3", "2025-01")]
    assert df["plan_type"].tolist() == ["PREPAID", "POSTPAID", "POSTPAID"]
    assert df["region"].tolist() == ["MH", "MH", "DL"]
    assert df["churn_30d"].dtype.kind == "i" and df["churn_30d"].tolist() == [0, 1, 1]
    assert df.index.tolist() == [0, 1, 2]

@pts(5)
def test_load_and_clean_columns_and_no_global_imputation(mod, raw):
    df = mod.load_and_clean(str(DATA))
    assert list(df.columns) == list(raw.columns) and len(df) == len(raw)
    assert df["monthly_charge"].isna().sum() == raw["monthly_charge"].isna().sum() > 0


# ---- time_split (10) --------------------------------------------------------
@pts(10)
def test_time_split(mod, raw):
    tr, va, te = mod.time_split(raw)
    assert (len(tr), len(va), len(te)) == (27000, 3000, 6000)
    assert tr["snapshot_month"].max() == "2025-09"
    assert set(va["snapshot_month"]) == {"2025-10"}
    assert te["snapshot_month"].min() == "2025-11"
    assert tr["snapshot_month"].max() < va["snapshot_month"].min() <= te["snapshot_month"].min()
    assert len(set(tr["customer_id"]) & set(te["customer_id"])) == 0
    for f in (tr, va, te):
        assert f.index.tolist() == list(range(len(f))) and list(f.columns) == list(raw.columns)
    tr2, va2, te2 = mod.time_split(raw, "2025-06", "2025-07", "2025-08")
    assert (len(tr2), len(va2), len(te2)) == (18000, 3000, 15000)


# ---- select_features: leakage (10) -----------------------------------------
@pts(10)
def test_select_features_excludes_leakage(mod, raw):
    f = mod.select_features(raw[raw["snapshot_month"] <= "2025-09"])
    assert isinstance(f, list) and len(set(f)) == len(f) and all(c in raw.columns for c in f)
    for banned in BANNED:
        assert banned not in f, f"{banned} must not be a model input"
    legit = {"tenure_months", "plan_type", "monthly_charge", "data_mb_30d", "calls_30d",
             "support_tickets_90d", "late_payments_6m", "device_age_months", "contract_months_left", "region"}
    assert len(set(f) & legit) >= 7


# ---- train_model / score (10) ----------------------------------------------
@pts(10)
def test_model_interface_and_robustness(mod, raw):
    train = raw[raw["snapshot_month"] <= "2025-09"].sample(4000, random_state=1).reset_index(drop=True)
    feats = mod.select_features(train)
    model = mod.train_model(train, feats)
    probe = raw[raw["snapshot_month"] == "2025-11"].iloc[:200].reset_index(drop=True)
    s = np.asarray(mod.score(model, probe))
    assert s.shape == (200,) and np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
    p2 = probe.copy(); p2.loc[:19, "monthly_charge"] = np.nan; p2.loc[20:39, "contract_months_left"] = np.nan
    assert np.isfinite(np.asarray(mod.score(model, p2))).all()
    p3 = probe.copy(); p3.loc[:4, "plan_type"] = "SATELLITE"; p3.loc[5:9, "region"] = "XX"
    assert np.isfinite(np.asarray(mod.score(model, p3))).all()
    np.testing.assert_allclose(mod.score(model, probe.drop(columns=["churn_30d", "closure_request_flag"])), s)
    p5 = probe.copy(); p5["customer_id"] = p5["customer_id"].iloc[::-1].values; p5["snapshot_month"] = "2030-01"
    np.testing.assert_allclose(mod.score(model, p5), s)


# ---- hold-out quality (10) ---------------------------------------------------
@pts(5)
def test_holdout_auc_acceptable(holdout_auc):
    assert 0.72 <= holdout_auc < 0.90      # above 0.90 means a leaky feature is in the model

@pts(5)
def test_holdout_auc_strong(holdout_auc):
    assert 0.745 <= holdout_auc < 0.90


# ---- evaluate (10) ----------------------------------------------------------
@pts(5)
def test_evaluate_matches_sklearn(mod):
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500); s = rng.random(500) + 0.3 * y
    r = mod.evaluate(y, s)
    assert r["auc"] == pytest.approx(round(roc_auc_score(y, s), 4), abs=1e-9)
    assert r["pr_auc"] == pytest.approx(round(average_precision_score(y, s), 4), abs=1e-9)

@pts(5)
def test_evaluate_top_decile_and_errors(mod):
    n = 65                                   # k = ceil(65/10) = 7 (floor or round would give 6)
    s = np.linspace(1, 0, n); y = np.zeros(n, dtype=int)
    y[[0, 2, 5, 9, 12, 20, 25, 30, 35, 40, 45, 50, 55]] = 1   # 13 churners, 3 in the top 7
    perm = np.random.default_rng(0).permutation(n)
    r = mod.evaluate(y[perm], s[perm])
    assert r["precision_top_decile"] == pytest.approx(0.4286, abs=1e-4)
    assert r["lift_top_decile"] == pytest.approx(2.1429, abs=1e-4)
    with pytest.raises(ValueError): mod.evaluate([1, 1, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError): mod.evaluate([0, 1], [0.1])
    with pytest.raises(ValueError): mod.evaluate([], [])


# ---- psi / drift_report (20) -----------------------------------------------
@pts(5)
def test_psi_basic(mod):
    base = list(range(100))
    assert mod.psi(base, base) == pytest.approx(0.0, abs=1e-9)
    assert mod.psi(base, [x + 50 for x in base]) > 0.25
    assert isinstance(mod.psi(np.array(base), np.array(base)), float)

@pts(5)
def test_psi_edge_cases(mod):
    const = [5.0] * 100
    assert mod.psi(const, const) == pytest.approx(0.0, abs=1e-9)
    v = mod.psi(const, [5.0] * 50 + [9.0] * 50)
    assert np.isfinite(v) and v >= 0
    base = list(range(100)); far = [1000 + i for i in range(100)]
    v = mod.psi(base, far)
    assert np.isfinite(v) and v > 0.25
    with pytest.raises(ValueError): mod.psi(base, [])

def _frames():
    rng = np.random.default_rng(0); n = 2000
    b = pd.DataFrame({"tenure_months": rng.normal(30, 10, n), "monthly_charge": rng.normal(65, 15, n),
                      "support_tickets_90d": rng.poisson(2, n)})
    c = b.copy(); c["tenure_months"] += 15; c["monthly_charge"] *= 1.01
    return b, c, ["tenure_months", "monthly_charge", "support_tickets_90d"]

@pts(5)
def test_drift_report_order_and_status(mod):
    b, c, feats = _frames()
    r = mod.drift_report(b, c, feats)
    assert [x[0] for x in r] == feats
    assert [x[2] for x in r] == ["RETRAIN", "OK", "OK"]
    assert all(r[i][1] >= r[i + 1][1] for i in range(2))
    w = mod.drift_report(b, c, feats, warn=0.0001, retrain=1000)
    assert w[0][2] == "WARN" and w[-1][2] == "OK"

@pts(5)
def test_drift_report_missing_feature(mod):
    b, c, feats = _frames()
    r = mod.drift_report(b, c.drop(columns=["support_tickets_90d"]), feats)
    assert r[-1] == ("support_tickets_90d", None, "MISSING")
    assert [x[0] for x in r[:-1]] == ["tenure_months", "monthly_charge"]


# ---- retrain_decision (5) ---------------------------------------------------
@pts(5)
def test_retrain_decision(mod):
    f = mod.retrain_decision
    assert f(0.80, 0.80, 0.05) == "OK" and f(0.80, 0.85, 0.00) == "OK"
    assert f(0.80, 0.78, 0.05) == "MONITOR" and f(0.80, 0.80, 0.15) == "MONITOR"
    assert f(0.80, 0.75, 0.05) == "RETRAIN" and f(0.80, 0.80, 0.30) == "RETRAIN"
    assert f(0.80, 0.77, 0.05) == "MONITOR"    # drop is exactly 0.03 -> not above it
    assert f(0.80, 0.769, 0.05) == "RETRAIN"
    assert f(0.80, 0.785, 0.00) == "OK"        # drop is exactly 0.015
    assert f(0.80, 0.80, 0.25) == "RETRAIN" and f(0.80, 0.80, 0.10) == "MONITOR"


# ---- main: outputs and lineage (15) ----------------------------------------
@pytest.fixture(scope="module")
def run(mod, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    metrics = mod.main(data_path=str(DATA), out_dir=str(out))
    return out, metrics

@pts(5)
def test_main_writes_all_outputs(run):
    out, _ = run
    for name in ["predictions.csv", "metrics.json", "drift_report.csv", "model_card.md"]:
        assert (out / name).exists() and (out / name).stat().st_size > 0
    assert list(pd.read_csv(out / "predictions.csv").columns) == ["customer_id", "snapshot_month", "churn_score"]
    assert list(pd.read_csv(out / "drift_report.csv").columns) == ["feature", "psi", "status"]
    assert len([l for l in (out / "model_card.md").read_text().splitlines() if l.strip()]) <= 12

@pts(5)
def test_main_lineage_fields(run):
    out, _ = run
    m = json.loads((out / "metrics.json").read_text())
    assert m["data_hash"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert m["seed"] == 42
    assert isinstance(m["features_used"], list) and m["features_used"]
    for banned in BANNED:
        assert banned not in m["features_used"]
    for k in ["auc", "pr_auc", "precision_top_decile", "lift_top_decile"]:
        assert k in m

@pts(5)
def test_main_metrics_predictions_and_drift(run, raw):
    out, _ = run
    m = json.loads((out / "metrics.json").read_text())
    p = pd.read_csv(out / "predictions.csv").merge(
        raw[["customer_id", "snapshot_month", "churn_30d"]], on=["customer_id", "snapshot_month"])
    assert len(p) == 6000 and set(p["snapshot_month"]) == {"2025-11", "2025-12"}
    assert abs(roc_auc_score(p["churn_30d"], p["churn_score"]) - m["auc"]) <= 0.005
    assert m["auc"] < 0.90
    d = pd.read_csv(out / "drift_report.csv").set_index("feature")
    assert d.loc["data_mb_30d", "status"] == "WARN" and 0.12 < d.loc["data_mb_30d", "psi"] < 0.25
    assert d.loc["support_tickets_90d", "status"] == "OK"
```
