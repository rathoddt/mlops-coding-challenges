# Q1 (Customer Churn): execution and verification steps

Goal: confirm the Q1 package works, the autograder grades correctly, and you know how to score a candidate submission.
Every command below was run on the delivered zips. Tested with Python 3, pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, pytest 9.2.0.

## 1. Prerequisites

```bash
python3 -m pip install numpy pandas scikit-learn pytest
```

Files you need: `churn_q1_original_candidate_package.zip` and `churn_q1_original_grader_package.zip`.

## 2. Unpack both zips into the same folder

```bash
mkdir q1_check && cd q1_check
unzip churn_q1_original_candidate_package.zip
unzip churn_q1_original_grader_package.zip
ls
```

Expected: two folders, `candidate/` and `grader/`.

| Folder | Contents | Who sees it |
|---|---|---|
| `candidate/` | `README.md`, `data_dictionary.md`, `churn_pipeline.py` (stub), `customers.csv`, `requirements.txt` | Candidate |
| `grader/` | `test_churn_pipeline.py`, `conftest.py`, `hidden_holdout.csv`, `reference/churn_pipeline.py`, `generate_data.py`, `GRADING.md` | Instructor only |

## 3. Verify the dataset

```bash
python3 - << 'EOF'
import pandas as pd
d = pd.read_csv('candidate/customers.csv'); h = pd.read_csv('grader/hidden_holdout.csv')
print(d.shape, d.snapshot_month.nunique(), round(d.churn_30d.mean(), 3), round(d.monthly_charge.isna().mean(), 3))
print(h.shape, sorted(h.snapshot_month.unique()), round(h.churn_30d.mean(), 3))
print('P(churn | flag=1) =', d[d.closure_request_flag == 1].churn_30d.mean())
print('P(flag=1 | churn=0) =', d[d.churn_30d == 0].closure_request_flag.mean())
EOF
```

Expected output:

```
(36000, 14) 12 0.113 0.03
(6000, 14) ['2026-01', '2026-02'] 0.103
P(churn | flag=1) = 1.0
P(flag=1 | churn=0) = 0.0
```

What this proves:
- 36,000 rows, 14 columns, 12 monthly snapshots, about 11% churn, 3% missing `monthly_charge`.
- The hold-out has 6,000 rows from later months (2026-01 and 2026-02) that candidates never see.
- `closure_request_flag` is a perfect leak (it is 1 only when the customer churned), which is the planted trap.

## 4. (Optional) Regenerate the data and confirm it is reproducible

```bash
cp candidate/customers.csv /tmp/c_before.csv && cp grader/hidden_holdout.csv /tmp/h_before.csv
cd grader && python3 generate_data.py
cmp ../candidate/customers.csv /tmp/c_before.csv && cmp hidden_holdout.csv /tmp/h_before.csv && echo IDENTICAL
cd ..
```

Expected: the generator prints `(36000, 14) 0.113 (6000, 14) 0.103` and then `IDENTICAL`. Use this step if you want to change the seed or size; re-run steps 5 to 7 afterwards.

## 5. Verify the autograder: the empty stub must score 0

```bash
cd grader
python3 -m pytest -q -p no:cacheprovider
```

Expected last lines: `SCORE: 0/100` and `12 failed, 5 errors`. With no `CANDIDATE_DIR` set, the grader tests `../candidate/churn_pipeline.py`, which is the unfinished stub.

## 6. Verify the autograder: the reference solution must score 100

```bash
mkdir /tmp/sub_ref
cp reference/churn_pipeline.py ../candidate/customers.csv /tmp/sub_ref/
CANDIDATE_DIR=/tmp/sub_ref python3 -m pytest -q -p no:cacheprovider
```

Expected: `SCORE: 100/100` and `17 passed`.

## 7. Verify the autograder catches leakage

Simulate a candidate who forgets to exclude `closure_request_flag`:

```bash
cp -r /tmp/sub_ref /tmp/sub_leak
sed -i 's/excluded = {ID_COL, MONTH_COL, TARGET, \*LEAKY}/excluded = {ID_COL, MONTH_COL, TARGET}/' /tmp/sub_leak/churn_pipeline.py
CANDIDATE_DIR=/tmp/sub_leak python3 -m pytest -q -p no:cacheprovider
```

Expected: `SCORE: 60/100`, with these six tests failing:
`test_select_features_excludes_leakage`, `test_model_interface_and_robustness`, `test_holdout_auc_acceptable`, `test_holdout_auc_strong` (hold-out AUC about 0.98), `test_main_lineage_fields`, `test_main_metrics_predictions_and_drift`.

## 8. Run the reference pipeline end to end and inspect the outputs

```bash
cd /tmp/sub_ref && python3 churn_pipeline.py && ls outputs && cat outputs/drift_report.csv
wc -l outputs/predictions.csv
```

Expected values:

| Check | Expected |
|---|---|
| Files in `outputs/` | `drift_report.csv`, `metrics.json`, `model_card.md`, `predictions.csv` |
| Test AUC (2025-11 and 12) | about 0.765 |
| PR-AUC | about 0.299 |
| Top-decile lift | about 3.25 |
| `predictions.csv` | 6,001 lines (header plus 6,000 rows) |
| `drift_report.csv` | `data_mb_30d` PSI about 0.178, status `WARN`; every other feature `OK` |
| `metrics.json` | contains `features_used`, `data_hash`, `seed` = 42 |

On the hold-out months (2026), the reference model scores AUC 0.769 clean and 0.981 with the leaky column.

## 9. Score a real candidate submission

1. Go back to the `q1_check` folder from step 2. Collect the candidate's `churn_pipeline.py` and put it in its own folder with a copy of `customers.csv`:
   ```bash
   mkdir -p submissions/cand_001
   cp <their churn_pipeline.py> submissions/cand_001/
   cp candidate/customers.csv submissions/cand_001/
   ```
2. Grade it (from the `grader/` folder). Use `SCORE_OUT` so results do not overwrite each other:
   ```bash
   cd grader
   CANDIDATE_DIR=../submissions/cand_001 SCORE_OUT=../submissions/cand_001/score.json python3 -m pytest -q -p no:cacheprovider
   ```
3. Read the score: the console prints `SCORE: x/100`, and `score.json` lists each test with its points and pass or fail.
4. Triage failed tests:

| Failed test | Likely cause |
|---|---|
| `test_load_and_clean_*` | Wrong whitespace handling, duplicates on the wrong key, imputing in the loader, `.str` used on a DataFrame |
| `test_time_split` | Random split, wrong month boundaries, index not reset |
| `test_select_features_excludes_leakage` | Leaky column or id, month or target used as input |
| `test_model_interface_and_robustness` | Crashes on NaN or unseen category; `score` depends on id or month; `score` needs the target column |
| `test_holdout_auc_acceptable` | AUC below 0.72 (weak model) or above 0.90 (leakage) |
| `test_holdout_auc_strong` | AUC below 0.745 (for example an unregularised random forest) or above 0.90 (leakage) |
| `test_evaluate_*` | Wrong top-decile size (must be ceil(n/10)), missing `ValueError` checks |
| `test_psi_*` / `test_drift_report_*` | Edge bins dropped, constant column crash, wrong ordering, MISSING not at the end |
| `test_retrain_decision` | Missing rounding, `>=` where `>` is required |
| `test_main_*` | Missing output files, wrong columns, wrong data hash or seed, model card over 12 non-empty lines, `data_mb_30d` not reported as WARN |

5. Optional manual review (not scored): open `outputs/model_card.md` after the candidate runs `python churn_pipeline.py`. Check that it names the excluded features and why (especially `closure_request_flag`), gives the metrics, and mentions the tariff-driven drift.

## 10. Put the question on HackerRank

I could not check HackerRank's setup screens from here, so treat this list as a checklist to map onto the platform:

1. Upload only the files from `candidate/` as the starter project. Do not upload anything from `grader/`.
2. Keep `hidden_holdout.csv` and the tests on the grader side only.
3. Configure the run command to match step 6, with the candidate's folder as `CANDIDATE_DIR`, and read `SCORE:` from the output or `score.json`.
4. Dry run on the platform with the reference solution (expect 100/100) and with the untouched stub (expect 0/100) before inviting anyone.
5. Make sure the platform's Python has `numpy`, `pandas`, `scikit-learn` and `pytest`; the versions used above are listed at the top.
6. Suggested time limit: 45 minutes.

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: churn_pipeline` | `CANDIDATE_DIR` is wrong or the file is not named `churn_pipeline.py` |
| `FileNotFoundError: customers.csv` | Copy `customers.csv` into the same folder as the submission |
| Score looks unchanged between runs | `score.json` is overwritten on every run; set `SCORE_OUT` per candidate |
| Stale results after editing the file | Delete `__pycache__` or keep `-p no:cacheprovider` |
| Categorical columns ignored by a candidate model | Newer pandas stores text as a string dtype, not `object`; candidates should detect categoricals with `pd.api.types.is_numeric_dtype` or `select_dtypes(exclude="number")` |

## 12. Sign-off checklist

- [ ] Dataset checks match step 3
- [ ] Stub scores 0/100 (step 5)
- [ ] Reference scores 100/100 (step 6)
- [ ] Leaky variant scores 60/100 (step 7)
- [ ] Reference outputs match step 8
- [ ] Platform dry runs done (step 10)
