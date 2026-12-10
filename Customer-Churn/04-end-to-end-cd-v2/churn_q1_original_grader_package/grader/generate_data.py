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
