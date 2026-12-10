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
