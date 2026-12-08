# Problem 3: Detect Data Drift Using PSI

**Difficulty:** Medium–Hard  
**Language:** Python  
**Domain:** MLOps Monitoring  
**Parent exercise:** Customer Churn Prediction

---

## 1. Introduction

In this exercise, you will implement Population Stability Index (PSI) to detect changes between a historical data distribution and a current production data distribution.

Follow the same incremental approach used in the previous exercises:

1. Understand the business scenario and the expected behavior.
2. Implement one small function at a time.
3. Run the component tests after each TODO.
4. Integrate the functions.
5. Handle invalid inputs and edge cases.
6. Review the MLOps interpretation of the result.

Use standard Python initially. Do not use a third-party PSI or machine-learning library for the core calculation.

## 2. Business scenario

The production churn model was trained using historical customer data.

Over the last month, the telecom company introduced new subscription plans. Consequently, customer monthly spending patterns may have changed.

The ML Operations team wants to determine whether the production data distribution has drifted from the historical baseline.

You will compare:

- **Expected distribution:** Historical customer proportions, used as the baseline.
- **Actual distribution:** Current production customer proportions.
- **PSI:** A measure of the difference between the two distributions.

## 3. Problem statement

Implement Python functions to validate the distributions, calculate Population Stability Index (PSI), classify the drift level, and return an evaluation result.

Example inputs:

```python
expected = [0.40, 0.30, 0.20, 0.10]
actual   = [0.20, 0.25, 0.30, 0.25]
```

Each position represents the same customer-spending bin in both distributions. For example, `expected[0]` and `actual[0]` must refer to the same spending range.

### PSI formula

\[
PSI = \sum_{i=1}^{n}(A_i-E_i)\ln\left(\frac{A_i}{E_i}\right)
\]

Where:

- \(E_i\): Expected historical proportion for bin \(i\).
- \(A_i\): Actual production proportion for bin \(i\).
- \(n\): Number of corresponding bins.
- \(\ln\): Natural logarithm.

Calculate the contribution for each bin and sum the contributions to obtain PSI.

## 4. Important numerical note about the example

Using the formula above with the example inputs produces:

```text
PSI: 0.3257
Drift Status: Significant Drift
Action: Trigger model investigation
```

The value `0.288` sometimes shown with this example is not the result of the stated formula and input values. Use the formula as the source of truth. Round the PSI result to four decimal places in the implementation; the display may show three or four decimal places.

## 5. Drift interpretation

Use these illustrative operational thresholds:

| PSI value | Interpretation | Suggested action |
|---|---|---|
| Below 0.10 | No significant drift | Continue monitoring |
| 0.10 through 0.25, inclusive | Moderate drift | Investigate distribution changes |
| Above 0.25 | Significant drift | Trigger model investigation |

These thresholds are illustrative operational conventions, not universal statistical rules. A production system should define thresholds appropriate to its data, model, and business risk.

## 6. Functional requirements

Your implementation must:

1. Validate that both distributions are supplied and contain numeric proportions.
2. Reject Boolean values, non-numeric values, negative proportions, and invalid distributions.
3. Confirm that each distribution sums to approximately `1.0`, allowing a small floating-point tolerance.
4. Confirm that the expected and actual distributions have the same number of bins.
5. Handle zero proportions safely so that the logarithm and division do not fail.
6. Calculate PSI using corresponding bins.
7. Return both the PSI value and its drift status.
8. Provide an operational action associated with the drift status.

### Zero-proportion handling

The PSI formula contains a division and logarithm. A zero proportion can therefore cause division-by-zero or logarithm errors.

For this exercise, implement a small positive smoothing value (`epsilon`) for zero proportions. Apply the same documented smoothing policy consistently to both distributions, and renormalize the adjusted distribution so its proportions sum to `1.0` before calculating PSI.

Do not silently ignore zero-valued bins. Do not change non-zero proportions unless required by the documented renormalization step.

Use a small configurable default such as:

```python
epsilon = 1e-6
```

The exact smoothing policy must be applied consistently and covered by tests.

### Binning requirement

The two distributions must represent the same bins in the same order.

- If the inputs have different numbers of bins, reject them for this exercise.
- If raw observations are used in a future extension, both datasets must be transformed using the same bin edges and binning strategy before proportions are calculated.
- Do not compare distributions with different bin definitions or merely match bins by list position when their meanings differ.

## 7. Suggested implementation plan

Implement the following TODOs incrementally. Keep the functions small and test each component before moving to the next one.

### TODO 1 — Validate distributions

Function contract:

```python
def validate_distribution(expected, actual):
    """
    Validate historical and current distributions.

    Check that:
    - Both inputs are valid sequences of proportions.
    - Values are numeric but not Boolean.
    - Values are non-negative.
    - Each distribution sums approximately to 1.0.
    - Both distributions contain the same number of bins.

    Return None when valid.
    Raise ValueError when validation fails.
    """
    pass
```

Consider empty inputs, mismatched lengths, strings, Boolean values, negative values, and distributions that do not sum to approximately `1.0`.

### TODO 2 — Handle zero proportions

Function contract:

```python
def adjust_zero_proportions(distribution, epsilon=1e-6):
    """
    Replace zero proportions using the selected smoothing policy
    and renormalize the distribution.

    Return a new adjusted distribution.
    Do not mutate the input distribution.
    """
    pass
```

Decide how to handle invalid epsilon values. Preserve the relative proportions of non-zero values as far as the chosen smoothing and renormalization policy allows.

### TODO 3 — Calculate PSI

Function contract:

```python
def calculate_psi(expected, actual, epsilon=1e-6):
    """
    Calculate PSI for two aligned distributions.

    Validate inputs, handle zero proportions safely,
    calculate each bin's PSI contribution, and return
    the PSI value rounded to four decimal places.
    """
    pass
```

Use `math.log()` for the natural logarithm.

### TODO 4 — Determine drift status

Function contract:

```python
def get_drift_status(psi):
    """
    Return the drift classification for a PSI value.

    Below 0.10: No significant drift
    0.10 through 0.25: Moderate drift
    Above 0.25: Significant drift
    """
    pass
```

Pay attention to the exact boundary values `0.10` and `0.25`.

### TODO 5 — Integrate the evaluation

Function contract:

```python
def evaluate_drift(expected, actual, epsilon=1e-6):
    """
    Calculate PSI and return the PSI value, drift status,
    and recommended operational action.
    """
    pass
```

Suggested return structure:

```python
{
    "psi": 0.3257,
    "drift_status": "Significant Drift",
    "action": "Trigger model investigation"
}
```

### TODO 6 — Validate bin alignment and edge cases

Confirm that the distributions refer to the same bins in the same order. Reject mismatched bin counts. If you extend the implementation to accept bin labels or bin edges, verify that the expected and actual definitions match exactly.

Test invalid epsilon values, all-zero distributions, zero proportions, and boundary PSI values.

## 8. Expected behavior

For the supplied example:

```python
expected = [0.40, 0.30, 0.20, 0.10]
actual   = [0.20, 0.25, 0.30, 0.25]

result = evaluate_drift(expected, actual)
print(result)
```

Expected result:

```python
{
    "psi": 0.3257,
    "drift_status": "Significant Drift",
    "action": "Trigger model investigation"
}
```

The exact PSI value may be affected slightly by the selected zero-smoothing policy only when zero values are present. The supplied example contains no zeros.

## 9. Suggested project structure

```text
03-psi-data-drift/
├── README.md
├── problem.md
├── solution.py
├── run_checks.py
└── tests/
    ├── __init__.py
    └── test_cases.py
```

### File responsibilities

| File | Responsibility |
|---|---|
| `README.md` | Exercise overview and commands to run tests |
| `problem.md` | Problem statement, formulas, requirements, and TODOs |
| `solution.py` | Your incremental function implementations |
| `run_checks.py` | Runs and reports component-level test results |
| `tests/test_cases.py` | Test cases for each TODO |

## 10. Interview and discussion questions

After completing the implementation, be prepared to explain:

1. What does PSI measure, and how is it used in MLOps monitoring?
2. Why must historical and production distributions use the same bins?
3. Why can zero proportions cause a numerical problem in the PSI formula?
4. What is the difference between data drift and concept drift?
5. Does significant data drift automatically mean that a model must be retrained?
6. Why are PSI thresholds operational conventions rather than universal statistical rules?

## 11. Completion criteria

The exercise is complete when:

- All component tests pass.
- The integrated evaluation returns the expected structure.
- Invalid distributions are rejected.
- Zero proportions are handled safely using a consistent smoothing policy.
- Bin alignment is enforced.
- Drift classifications work at the threshold boundaries.
- You can explain what the PSI result means operationally.
