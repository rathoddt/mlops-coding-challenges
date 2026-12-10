# Q1. Customer Churn

NimbusTel is a mobile operator. `customers.csv` has 12 monthly snapshots (2025-01 to 2025-12).
`churn_30d = 1` means the customer left within 30 days of the snapshot. Read `data_dictionary.md` first.

Complete every function marked `TODO` in `churn_pipeline.py`. Keep the function names and signatures unchanged.

## What to build
1. `load_and_clean`: read, tidy and de-duplicate the data (no imputation here).
2. `time_split`: train 2025-01 to 09, validation 2025-10, test 2025-11 to 12. No random splits.
3. `select_features`, `train_model`, `score`: any scikit-learn model. It must handle missing values and unseen categories.
4. `evaluate`: AUC, PR-AUC, top-decile precision and lift.
5. `psi`, `drift_report`: Population Stability Index per numeric feature with OK / WARN / RETRAIN status.
6. `retrain_decision`: OK / MONITOR / RETRAIN from AUC drop and drift.
7. `main`: run the full pipeline and write `predictions.csv`, `metrics.json`, `drift_report.csv` and `model_card.md` into `outputs/`.

## Run
```
pip install -r requirements.txt
python churn_pipeline.py
```
Your solution is scored by hidden tests, including a hold-out of later months you do not have. Think about what would be known in production on the snapshot date.
