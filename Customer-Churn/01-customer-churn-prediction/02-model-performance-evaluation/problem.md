# Problem 2 — Model Performance Evaluation

We'll follow the same incremental, hands-on approach used for Customer Churn Preprocessing:

- You implement the Python functions.
- We validate them using automated tests.
- I review your code and explain the underlying ML concepts.
- We finish with interviewer questions and practical MLOps considerations.

## 1. Create the exercise structure

Inside your repository, create:

```text
mlops-hackerrank-practice/
│
├── 01-customer-churn-prediction/
│   └── ...
│
└── 02-model-performance-evaluation/
    ├── problem.md
    ├── solution.py
    ├── test_cases.py
    └── run_checks.py
```

## 2. Understand the business scenario

A telecom churn prediction model evaluates 1,000 customers.

The model's predictions produce the following confusion matrix:

| Actual / Predicted | Predicted churn | Predicted no churn |
|---|---:|---:|
| Actual churn | TP = 180 | FN = 70 |
| Actual no churn | FP = 50 | TN = 700 |

### Dataset overview

| Metric | Value |
|---|---:|
| True positives (TP) | 180 |
| True negatives (TN) | 700 |
| False positives (FP) | 50 |
| False negatives (FN) | 70 |
| **Total customers** | **1,000** |

The four metrics measure different aspects of classification performance.

| Metric | What it tells us |
|---|---|
| Accuracy | How many predictions were correct overall? |
| Precision | Of customers predicted to churn, how many actually churned? |
| Recall | Of customers who actually churned, how many did the model identify? |
| F1-score | What is the harmonic mean of precision and recall? |

## 3. Verify the expected calculations

Using the supplied values:

| Metric | Calculation | Expected |
|---|---|---:|
| Accuracy | (180 + 700) / 1000 | 0.8800 |
| Precision | 180 / (180 + 50) | 0.7826 |
| Recall | 180 / (180 + 70) | 0.7200 |
| F1-score | Harmonic mean of precision and recall | 0.7500 |

Notice that these metrics are expressed as decimals between 0 and 1, not percentages.

## 4. Implementation approach

For this exercise, let's initially use **standard Python**, without Scikit-learn. The objective is to demonstrate that you understand the metric calculations.

We'll implement one main function:

```python
def calculate_metrics(tp, tn, fp, fn):
    """
    Calculate accuracy, precision, recall and F1-score.

    Parameters:
        tp: True positives
        tn: True negatives
        fp: False positives
        fn: False negatives

    Returns:
        Dictionary containing all four metrics.
    """
    pass
```

Suggested output:

```python
{
    "accuracy": 0.8800,
    "precision": 0.7826,
    "recall": 0.7200,
    "f1_score": 0.7500
}
```

We'll use `round(value, 4)` for all four metrics.

## 5. Break the problem into incremental TODOs

| TODO | Task | Tests planned |
|---:|---|---:|
| 1 | Calculate accuracy | 3 |
| 2 | Calculate precision | 3 |
| 3 | Calculate recall | 3 |
| 4 | Calculate F1-score | 3 |
| 5 | Integrate all metrics | 3 |
| 6 | Handle edge cases and invalid inputs | 4 |

We'll keep one `solution.py`, one `test_cases.py`, and one `run_checks.py`, rather than creating separate files for each TODO.

## 6. Your first task — TODO 1: Accuracy

Accuracy measures the proportion of all predictions that were correct.

For our dataset, the correct predictions are the true positives and true negatives.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

Your task is to implement:

```python
def calculate_accuracy(tp, tn, fp, fn):
    """TODO 1: Calculate classification accuracy."""
    pass
```

Try these examples:

| TP | TN | FP | FN | Expected accuracy |
|---:|---:|---:|---:|---:|
| 180 | 700 | 50 | 70 | 0.8800 |
| 50 | 40 | 5 | 5 | 0.9000 |
| 0 | 0 | 10 | 10 | 0.0000 |

Consider this edge case: What should happen if all four inputs are zero? The denominator would be zero, so we need to decide how to handle it.

Start by implementing `calculate_accuracy()`. Share your code, and we'll review it before moving to precision.
