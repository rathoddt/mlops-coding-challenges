# Q2. Identify High-Risk Customers Using SQL

## Part 2 — Database / SQL

**Question Type:** SQL Practical Question

### Problem Statement

Consider the following two tables.

#### Table: `customers`

| customer_id | customer_name | tenure_months |
|---|---|---:|
| C001 | Customer A | 8 |
| C002 | Customer B | 36 |
| C003 | Customer C | 12 |
| C004 | Customer D | 48 |

#### Table: `predictions`

| customer_id | model_version | churn_probability | prediction_date |
|---|---|---:|---|
| C001 | v1 | 0.89 | 2026-12-01 |
| C002 | v1 | 0.25 | 2026-12-01 |
| C003 | v2 | 0.91 | 2026-12-02 |
| C004 | v2 | 0.35 | 2026-12-02 |

### Task

Write an SQL query to retrieve customers who satisfy all the following conditions:

1. Have a churn probability greater than or equal to `0.80`.
2. Were evaluated using the **latest prediction available for each customer**.
3. Have tenure below `24` months.

### Expected Output

Return the following columns:

- `customer_id`
- `customer_name`
- `tenure_months`
- `model_version`
- `churn_probability`
- `prediction_date`

Sort the results by `churn_probability` in descending order.

---

## Solution

```sql
WITH latest_predictions AS (
    SELECT
        customer_id,
        model_version,
        churn_probability,
        prediction_date,
        ROW_NUMBER() OVER (
            PARTITION BY customer_id
            ORDER BY prediction_date DESC
        ) AS rn
    FROM predictions
)
SELECT
    c.customer_id,
    c.customer_name,
    c.tenure_months,
    p.model_version,
    p.churn_probability,
    p.prediction_date
FROM customers c
JOIN latest_predictions p
    ON c.customer_id = p.customer_id
WHERE
    p.rn = 1
    AND p.churn_probability >= 0.80
    AND c.tenure_months < 24
ORDER BY
    p.churn_probability DESC;
```

### Expected Result

| customer_id | customer_name | tenure_months | model_version | churn_probability | prediction_date |
|---|---|---:|---|---:|---|
| C003 | Customer C | 12 | v2 | 0.91 | 2026-12-02 |
| C001 | Customer A | 8 | v1 | 0.89 | 2026-12-01 |

### Key SQL Concepts

- `ROW_NUMBER()` assigns a sequential rank to records.
- `PARTITION BY customer_id` ranks predictions separately for each customer.
- `ORDER BY prediction_date DESC` places the latest prediction first.
- `rn = 1` selects only the latest prediction for each customer.
- `JOIN` combines customer details with prediction results.
- `WHERE` applies the churn probability and tenure conditions.

**Important:** Select the latest prediction first, then apply the churn probability filter. This prevents an older high-risk prediction from qualifying a customer whose latest prediction is below the threshold.
