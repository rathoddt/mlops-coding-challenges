# Q2. SQL: Rollback Readiness Report

NCS ML Ops Engineer Test, section 2 of 27 (Database question). Suggested time: 20 minutes. Weight: 15%.
Allowed engines on the platform: mysql, oracle, tsql, db2, postgresql.

---

# Part A. Candidate-facing material

## Scenario

NimbusTel keeps a model registry. Every deployed model version has a status, and the monitoring job stores AUC readings for each version over time.
Before a release freeze, the on-call engineer needs a **rollback readiness report**: for every model that is currently in production, how does it compare with the version we would roll back to?

## Schema

```sql
CREATE TABLE model_versions (
  model_name         VARCHAR(30) NOT NULL,
  version_no         INT         NOT NULL,
  status             VARCHAR(12) NOT NULL,   -- PRODUCTION, STABLE, FAILED, RETIRED
  deployed_at        TIMESTAMP   NOT NULL,
  training_data_hash VARCHAR(10),
  PRIMARY KEY (model_name, version_no)
);

CREATE TABLE model_metrics (
  model_name  VARCHAR(30)  NOT NULL,
  version_no  INT          NOT NULL,
  metric_date DATE         NOT NULL,
  auc         DECIMAL(4,2) NOT NULL
);
```

- `status` is one of `PRODUCTION`, `STABLE`, `FAILED`, `RETIRED`.
- Each model has at most one `PRODUCTION` version.
- A version can have several rows in `model_metrics` (one per `metric_date`).
- Version numbers are assigned when a model is registered. They do **not** always follow deployment order (a version can be re-deployed after a later one).

## Task

Write one query that returns, for every model that has a `PRODUCTION` version:

| Column | Meaning |
|---|---|
| model_name | Model name |
| prod_version | Version number currently in production |
| prod_auc | AUC on the latest `metric_date` for the production version |
| rollback_version | The most recently deployed `STABLE` version that was deployed **before** the production version. `FAILED` and `RETIRED` versions are never rollback candidates |
| rollback_auc | AUC on the latest `metric_date` for the rollback version |
| auc_drop | `rollback_auc - prod_auc`, rounded to 2 decimals |

Rules:
- If a model has no rollback candidate, return `NULL` for `rollback_version`, `rollback_auc` and `auc_drop`.
- Models without a `PRODUCTION` version must not appear.
- Order the result by `model_name`.
- Use standard SQL that works on all allowed engines (CTEs, `ROW_NUMBER()`, joins). Do not use `LIMIT`, `TOP` or `QUALIFY`.

## Sample data

```sql
INSERT INTO model_versions VALUES ('churn', 1, 'RETIRED', '2025-01-10 09:00:00', 'h1');
INSERT INTO model_versions VALUES ('churn', 2, 'STABLE', '2025-03-05 09:00:00', 'h2');
INSERT INTO model_versions VALUES ('churn', 3, 'FAILED', '2025-05-01 09:00:00', 'h3');
INSERT INTO model_versions VALUES ('churn', 4, 'PRODUCTION', '2025-07-15 09:00:00', 'h4');
INSERT INTO model_versions VALUES ('fraud', 1, 'STABLE', '2025-02-01 09:00:00', 'f1');
INSERT INTO model_versions VALUES ('fraud', 2, 'PRODUCTION', '2025-06-20 09:00:00', 'f2');
INSERT INTO model_versions VALUES ('capacity', 1, 'PRODUCTION', '2025-04-02 09:00:00', 'c1');
INSERT INTO model_versions VALUES ('rev_assurance', 1, 'STABLE', '2025-03-01 09:00:00', 'r1');
INSERT INTO model_versions VALUES ('rev_assurance', 2, 'STABLE', '2025-01-20 09:00:00', 'r2');
INSERT INTO model_versions VALUES ('rev_assurance', 3, 'PRODUCTION', '2025-08-01 09:00:00', 'r3');
INSERT INTO model_versions VALUES ('legacy_scoring', 1, 'RETIRED', '2024-11-01 09:00:00', 'l1');

INSERT INTO model_metrics VALUES ('churn', 2, '2025-03-10', 0.80);
INSERT INTO model_metrics VALUES ('churn', 2, '2025-04-10', 0.79);
INSERT INTO model_metrics VALUES ('churn', 4, '2025-07-20', 0.84);
INSERT INTO model_metrics VALUES ('churn', 4, '2025-09-01', 0.76);
INSERT INTO model_metrics VALUES ('fraud', 1, '2025-02-10', 0.88);
INSERT INTO model_metrics VALUES ('fraud', 2, '2025-07-01', 0.89);
INSERT INTO model_metrics VALUES ('fraud', 2, '2025-08-01', 0.90);
INSERT INTO model_metrics VALUES ('capacity', 1, '2025-05-01', 0.91);
INSERT INTO model_metrics VALUES ('rev_assurance', 1, '2025-04-01', 0.84);
INSERT INTO model_metrics VALUES ('rev_assurance', 2, '2025-02-01', 0.85);
INSERT INTO model_metrics VALUES ('rev_assurance', 3, '2025-08-15', 0.83);
```

## Expected output

| model_name | prod_version | prod_auc | rollback_version | rollback_auc | auc_drop |
|---|---|---|---|---|---|
| capacity | 1 | 0.91 | NULL | NULL | NULL |
| churn | 4 | 0.76 | 2 | 0.79 | 0.03 |
| fraud | 2 | 0.90 | 1 | 0.88 | -0.02 |
| rev_assurance | 3 | 0.83 | 1 | 0.84 | 0.01 |

---

# Part B. Instructor-only material (do not share with candidates)

## Reference solution

```sql
WITH latest_metric AS (
  SELECT m.model_name, m.version_no, m.auc
  FROM model_metrics m
  WHERE m.metric_date = (SELECT MAX(x.metric_date)
                         FROM model_metrics x
                         WHERE x.model_name = m.model_name
                           AND x.version_no = m.version_no)
),
prod AS (
  SELECT model_name, version_no, deployed_at
  FROM model_versions
  WHERE status = 'PRODUCTION'
),
rb AS (
  SELECT s.model_name, s.version_no,
         ROW_NUMBER() OVER (PARTITION BY s.model_name ORDER BY s.deployed_at DESC) AS rn
  FROM model_versions s
  JOIN prod p ON p.model_name = s.model_name AND s.deployed_at < p.deployed_at
  WHERE s.status = 'STABLE'
)
SELECT p.model_name,
       p.version_no AS prod_version,
       pm.auc       AS prod_auc,
       r.version_no AS rollback_version,
       rm.auc       AS rollback_auc,
       ROUND(rm.auc - pm.auc, 2) AS auc_drop
FROM prod p
LEFT JOIN latest_metric pm ON pm.model_name = p.model_name AND pm.version_no = p.version_no
LEFT JOIN rb r             ON r.model_name  = p.model_name AND r.rn = 1
LEFT JOIN latest_metric rm ON rm.model_name = r.model_name AND rm.version_no = r.version_no
ORDER BY p.model_name;
```

## What the sample data tests

| Model | Trap it sets |
|---|---|
| churn | Version 3 is `FAILED` and deployed between the stable version and production, so it must be skipped. Version 2 has two metric rows (0.80 then 0.79), so the latest reading (0.79) must be used, not the first or the average. Version 4 also has two rows (0.84 then 0.76). |
| fraud | Production AUC is higher than the rollback AUC, so `auc_drop` is negative. Version 2 has two rows (0.89 then 0.90). |
| capacity | Only a production version exists, so an inner join would drop it; it needs `LEFT JOIN` and NULLs. |
| rev_assurance | Two stable versions exist, but version 1 was re-deployed (2025-03-01) after version 2 (2025-01-20). The rollback target is the most recently **deployed** stable version, which is version 1, not the highest version number. |
| legacy_scoring | Has no `PRODUCTION` version and must not appear. |

## Common wrong answers

- Choosing the rollback version by `MAX(version_no)` instead of the latest `deployed_at` before production.
- Not restricting the rollback version to `deployed_at` earlier than the production version.
- Including `FAILED` or `RETIRED` versions as candidates.
- Joining `model_metrics` without picking the latest `metric_date` per version, which duplicates rows or averages readings.
- Using an inner join, which drops models with no rollback target.
- Using `LIMIT`, `TOP` or `QUALIFY`, which breaks portability across the five engines.

## Marking guide (15 points)

| Criterion | Points |
|---|---|
| Latest AUC per version picked correctly | 4 |
| Rollback version logic (STABLE only, earlier than production, most recent) | 5 |
| Correct handling of the model with no rollback (NULLs, model retained) | 3 |
| Correct columns, rounding, filtering and ordering | 3 |

## Verification note

I ran the reference query against the sample data in SQLite and it returns exactly the expected output above. I have not run it on mysql, oracle, tsql, db2 or postgresql. The query uses only standard constructs and no `AS` on table aliases, but two portability points need a check on the platform: multi-row `INSERT` is avoided (single-row statements are used because Oracle does not accept multi-row `VALUES`), and on Oracle the string timestamps in the `INSERT` statements may need `TIMESTAMP '...'` and `DATE '...'` literals depending on the session date format.
