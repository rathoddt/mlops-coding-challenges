# Problem 2: Calculate Model Performance Metrics

**Difficulty:** Medium | **Language:** Python | **Domain:** ML Evaluation

## Business scenario

A churn prediction model evaluates 1,000 telecom customers.

| Metric | Value |
|---|---:|
| True Positive (TP) | 180 |
| True Negative (TN) | 700 |
| False Positive (FP) | 50 |
| False Negative (FN) | 70 |
| **Total** | **1,000** |

## Problem statement

Implement Python functions to calculate Accuracy, Precision, Recall, and F1-score.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

\[
Precision = \frac{TP}{TP+FP}
\]

\[
Recall = \frac{TP}{TP+FN}
\]

\[
F1 = \frac{2 \times Precision \times Recall}{Precision+Recall}
\]

Round each metric to **4 decimal places**.

## Expected output

```text
Accuracy: 0.8800
Precision: 0.7826
Recall: 0.7200
F1 Score: 0.7500
```

## Function contract

Implement these functions in `solution.py`:

```python
def calculate_accuracy(tp, tn, fp, fn): ...
def calculate_precision(tp, fp): ...
def calculate_recall(tp, fn): ...
def calculate_f1_score(precision, recall): ...
def calculate_metrics(tp, tn, fp, fn): ...
def validate_counts(*counts): ...
```

`calculate_metrics()` returns:

```python
{
    "accuracy": 0.8800,
    "precision": 0.7826,
    "recall": 0.7200,
    "f1_score": 0.7500
}
```

## Edge-case policy

- If a metric's denominator is zero, return `0.0` for that metric.
- If precision and recall are both zero, return `0.0` for F1-score.
- Confusion-matrix counts must be non-negative integers. Reject negative, non-integer, or boolean values with `ValueError`.
- Do not silently modify supplied inputs.

## Incremental TODOs

| TODO | Task | Tests |
|---|---|---:|
| 1 | Accuracy | 3 |
| 2 | Precision | 3 |
| 3 | Recall | 3 |
| 4 | F1-score | 3 |
| 5 | Integrate all metrics | 3 |
| 6 | Validate inputs and edge cases | 4 |

All tests are kept in one `tests/test_cases.py` file. The runner reports status by component.

## Additional interviewer questions

- What happens when `TP + FP = 0`?
- Why might recall be more important than accuracy in churn prediction?
- How would you select a classification threshold?
- What happens if the dataset is highly imbalanced?

## Run checks

```powershell
python run_checks.py
```
