# Problem 1 — Customer Churn Data Preprocessing

## HackerRank-style coding exercise

**Language:** Python 3  
**Suggested difficulty:** Easy–Medium  
**Suggested time:** 20–25 minutes

### Business scenario

A telecom company wants to prepare customer subscription records for a churn-prediction model. Before model training, the data must be deduplicated, missing numeric values handled, contract types encoded, and a few summary statistics calculated.

### Your task

Complete this function in `solution.py`:

```python
def preprocess_customers(records):
    ...
```

It receives a list of dictionaries. Each record has:

- `customer_id`: unique customer identifier
- `tenure_months`: number of months the customer has been subscribed; may be `None`
- `monthly_charges`: monthly charge; may be `None`
- `contract`: `Monthly`, `Quarterly`, or `Annual`
- `churn`: integer `0` (retained) or `1` (churned)

### Processing rules

Apply these rules in order:

1. **Deduplicate:** Keep the first record for each `customer_id`. Ignore later records with the same ID.
2. **Impute missing numeric values:** For `tenure_months` and `monthly_charges`, replace `None` with the median of the non-missing values in the deduplicated records. If every value for a field is missing, use `0`.
   - For an even number of values, the median is the average of the two middle values.
3. **Encode contract:**
   - `Monthly` → `0`
   - `Quarterly` → `1`
   - `Annual` → `2`
   - Matching is case-insensitive. An unknown or missing contract → `-1`.
4. **Calculate summary values** using the deduplicated and imputed records:
   - `total_customers`: number of remaining records
   - `average_monthly_charges`: arithmetic mean, rounded to 2 decimal places
   - `churn_rate_percent`: percentage of records with `churn == 1`, rounded to 2 decimal places
   - `new_customers`: number of records with `tenure_months <= 6`
5. Return the result in the exact structure below.

### Required return structure

```python
{
    "summary": {
        "total_customers": 5,
        "average_monthly_charges": 510.00,
        "churn_rate_percent": 60.00,
        "new_customers": 2
    },
    "customers": [
        {
            "customer_id": "C101",
            "tenure_months": 12,
            "monthly_charges": 500.0,
            "contract_code": 0,
            "churn": 1
        }
    ]
}
```

The `customers` list must preserve the order of the first occurrence of each customer ID. The example above shows only the first processed record; return one processed record per unique customer.

### Sample input data

```python
SAMPLE_RECORDS = [
    {"customer_id": "C101", "tenure_months": 12, "monthly_charges": 500, "contract": "Monthly", "churn": 1},
    {"customer_id": "C102", "tenure_months": 36, "monthly_charges": 300, "contract": "Annual", "churn": 0},
    {"customer_id": "C103", "tenure_months": 3,  "monthly_charges": 700, "contract": "Monthly", "churn": 1},
    {"customer_id": "C104", "tenure_months": 24, "monthly_charges": 450, "contract": "Annual", "churn": 0},
    {"customer_id": "C105", "tenure_months": 6,  "monthly_charges": 600, "contract": "Quarterly", "churn": 1}
]
```

### Expected sample summary

```text
Total customers: 5
Average monthly charges: 510.00
Churn rate: 60.00%
New customers (tenure <= 6 months): 2
```

### Constraints and assumptions

- `records` is a Python list.
- Each record is a dictionary with a non-empty `customer_id` and a `churn` value of `0` or `1`.
- `tenure_months` and `monthly_charges` are non-negative numbers or `None`.
- Contract values may be unknown or missing.
- An empty input list must return zero-valued summary statistics and an empty `customers` list.
- Do not use external libraries. The exercise is intentionally compatible with the Python 3 standard library available in a typical HackerRank coding question.

### What is assessed

- Correctness on normal and edge-case inputs
- Deduplication and preservation of order
- Median calculation and missing-value handling
- Correct aggregation and rounding
- Runtime and memory efficiency
