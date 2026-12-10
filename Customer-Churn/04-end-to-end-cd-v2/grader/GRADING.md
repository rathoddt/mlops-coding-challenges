# Q1 Customer Churn (monthly snapshots): grader guide (instructor only; do not share with candidates)

## Contents
| File | Purpose |
|---|---|
| `test_churn_pipeline.py`, `conftest.py` | Weighted pytest autograder (17 tests, 100 points) |
| `hidden_holdout.csv` | 6,000 unseen rows (snapshots 2026-01 and 2026-02, same columns as `customers.csv`) used for the AUC tests |
| `reference/churn_pipeline.py` | Reference solution (scores 100/100; the empty stub scores 0/100) |
| `generate_data.py` | Regenerates `customers.csv` (36,000 rows) and `hidden_holdout.csv` |

## Run
```
CANDIDATE_DIR=/path/to/candidate_submission python -m pytest -q
```
`CANDIDATE_DIR` must contain the candidate's `churn_pipeline.py` and `customers.csv`. The run prints `SCORE: x/100` and writes `score.json` (per-test detail; override the path with `SCORE_OUT`).

## Scoring (100)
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

## Manual review (optional, not scored)
Read `outputs/model_card.md`: does it name the excluded features and why (especially `closure_request_flag`), state metrics, mention the tariff-driven drift and give an honest retraining recommendation?

## HackerRank setup note
This is a standard pytest layout. HackerRank's project-based (Full Stack / Data Science) question types have their own packaging and run-command configuration, so map the run command above and the candidate folder to the platform's setup screen. I could not check that screen from here.
