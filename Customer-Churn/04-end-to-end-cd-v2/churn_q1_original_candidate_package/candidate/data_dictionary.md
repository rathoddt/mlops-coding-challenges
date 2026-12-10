# Data dictionary: customers.csv

One row per customer per monthly snapshot (12 snapshots, 2025-01 to 2025-12, 3,000 customers each, 36,000 rows).
The model is scored on the last day of each month, and churn is observed over the following 30 days.

| Column | Type | Description |
|---|---|---|
| customer_id | string | Customer identifier for that snapshot row |
| snapshot_month | string (YYYY-MM) | Month of the snapshot |
| tenure_months | int | Months since the customer joined, at the snapshot |
| plan_type | string | PREPAID, POSTPAID or ENTERPRISE |
| monthly_charge | float | Monthly bill amount at the snapshot (about 3% missing) |
| data_mb_30d | float | Data used in the 30 days before the snapshot |
| calls_30d | int | Calls made in the 30 days before the snapshot |
| support_tickets_90d | int | Support tickets raised in the 90 days before the snapshot |
| late_payments_6m | int | Late payments in the 6 months before the snapshot |
| device_age_months | int | Age of the customer's handset |
| contract_months_left | float | Months left on contract at the snapshot (empty for PREPAID) |
| region | string | Circle code: MH, KA, DL, TN, GJ |
| closure_request_flag | int (0/1) | 1 if the customer raised a closure request (recorded by the CRM in the 30-day outcome window) |
| churn_30d | int (0/1) | Target: 1 if the customer churned within 30 days after the snapshot |
