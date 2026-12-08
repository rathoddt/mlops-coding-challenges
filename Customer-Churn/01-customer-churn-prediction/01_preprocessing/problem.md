# Problem 1 — Customer Churn Data Preprocessing

Implement a Python preprocessing pipeline for telecom customer records.

Each record contains `customer_id`, `tenure_months`, `monthly_charges`, `contract`, and `churn`.

Processing requirements:
1. Deduplicate by `customer_id`, keeping the first occurrence and preserving order.
2. Calculate medians for non-missing `tenure_months` and `monthly_charges` after deduplication. For an even count, average the two middle values. If all values are missing, use zero.
3. Impute missing numeric values with their respective medians.
4. Encode contracts case-insensitively: Monthly=0, Quarterly=1, Annual=2. Unknown/missing=-1.
5. Calculate total customers, average monthly charges (2 decimals), churn rate percentage (2 decimals), and new customers (`tenure_months <= 6`).
6. Return `{"summary": ..., "customers": ...}`. Each processed customer has `customer_id`, `tenure_months`, `monthly_charges`, `contract_code`, and `churn`.

Empty input returns zero-valued summary fields and an empty customer list.

Sample data:

```python
[
 {"customer_id":"C101","tenure_months":12,"monthly_charges":500,"contract":"Monthly","churn":1},
 {"customer_id":"C102","tenure_months":36,"monthly_charges":300,"contract":"Annual","churn":0},
 {"customer_id":"C103","tenure_months":3,"monthly_charges":700,"contract":"Monthly","churn":1},
 {"customer_id":"C104","tenure_months":24,"monthly_charges":450,"contract":"Annual","churn":0},
 {"customer_id":"C105","tenure_months":6,"monthly_charges":600,"contract":"Quarterly","churn":1}
]
```

Expected summary: 5 customers, average charges 510.00, churn rate 60.00%, 2 new customers.
