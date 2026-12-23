# Q2 (SQL: Rollback Readiness Report): execution and verification steps

Goal: confirm the Q2 reference query returns the expected output, the sample data catches common wrong answers, and the question is ready for the platform's allowed engines (mysql, oracle, tsql, db2, postgresql).
Steps 1 to 3 were run on SQLite and DuckDB. Steps 4 and 5 are checklists for the target engines, which I have not run.

## 1. Prerequisites

- Python 3 (its built-in `sqlite3` module is enough).
- Optional second engine: `python3 -m pip install duckdb`.
- The file `q2.md` in the working folder (it holds the schema, sample data and reference query).

## 2. Run the automated check

Save this script as `verify_q2.py` next to `q2.md`:

```python
"""verify_q2.py: run the Q2 reference query (and five wrong variants) against the sample data in q2.md."""
import re, sqlite3, sys
from pathlib import Path

md = Path(sys.argv[1] if len(sys.argv) > 1 else "q2.md").read_text()
FENCE = "`" * 3   # the three-backtick code fence used in q2.md
ddl, ins, sol = re.findall(FENCE + r"sql\n(.*?)" + FENCE, md, re.S)[:3]
ddl = re.sub(r"--[^\n]*", "", ddl)
sol = sol.strip().rstrip(";")
EXPECTED = [("capacity", 1, 0.91, None, None, None), ("churn", 4, 0.76, 2, 0.79, 0.03),
            ("fraud", 2, 0.9, 1, 0.88, -0.02), ("rev_assurance", 3, 0.83, 1, 0.84, 0.01)]

con = sqlite3.connect(":memory:")
con.executescript(ddl); con.executescript(ins)
print("rows loaded:", con.execute("select count(*) from model_versions").fetchone()[0], "versions,",
      con.execute("select count(*) from model_metrics").fetchone()[0], "metrics")
got = list(con.execute(sol))
for r in got: print(r)
print("REFERENCE:", "PASS" if got == EXPECTED else "FAIL")

wrong = {
    "highest version_no instead of latest deployed_at": sol.replace("ORDER BY s.deployed_at DESC", "ORDER BY s.version_no DESC"),
    "no 'deployed before production' filter": sol.replace(" AND s.deployed_at < p.deployed_at", ""),
    "inner joins (drops models without rollback)": sol.replace("LEFT JOIN rb r  ", "JOIN rb r  ").replace("LEFT JOIN latest_metric rm", "JOIN latest_metric rm"),
    "FAILED allowed as rollback candidate": sol.replace("WHERE s.status = 'STABLE'", "WHERE s.status IN ('STABLE','FAILED')"),
    "earliest metric reading instead of latest": sol.replace("MAX(x.metric_date)", "MIN(x.metric_date)"),
}
for name, q in wrong.items():
    print("CAUGHT    " if list(con.execute(q)) != EXPECTED else "NOT CAUGHT", name)
```

Run it:

```bash

python .\verify_q2.py ".\Q2-SQL-Rollback-Readiness-Report.md"
```

Expected output:

```
rows loaded: 12 versions, 12 metrics
('capacity', 1, 0.91, None, None, None)
('churn', 4, 0.76, 2, 0.79, 0.03)
('fraud', 2, 0.9, 1, 0.88, -0.02)
('rev_assurance', 3, 0.83, 1, 0.84, 0.01)
REFERENCE: PASS
CAUGHT     highest version_no instead of latest deployed_at
CAUGHT     no 'deployed before production' filter
CAUGHT     inner joins (drops models without rollback)
CAUGHT     FAILED allowed as rollback candidate
CAUGHT     earliest metric reading instead of latest
```

`REFERENCE: PASS` means the reference query reproduces the expected table. Five `CAUGHT` lines mean each wrong answer produces a different result from the expected one, so the sample data can tell good answers from bad ones. If any line says `NOT CAUGHT`, the sample data has a gap; fix `q2.md` before using it.

## 3. Check the expected result by hand

| model_name | prod_version | prod_auc | rollback_version | rollback_auc | auc_drop |
|---|---|---|---|---|---|
| capacity | 1 | 0.91 | NULL | NULL | NULL |
| churn | 4 | 0.76 | 2 | 0.79 | 0.03 |
| fraud | 2 | 0.90 | 1 | 0.88 | -0.02 |
| rev_assurance | 3 | 0.83 | 1 | 0.84 | 0.01 |

Walk through each row once so you can explain it to a panel:

| Model | Why this answer |
|---|---|
| churn | Version 4 is production (latest AUC 0.76). Candidates earlier than production: version 1 (`RETIRED`), version 2 (`STABLE`), version 3 (`FAILED`). Only version 2 qualifies; its latest AUC is 0.79 (not 0.80). Version 5 is `STABLE` but deployed after production, so it is excluded. |
| fraud | Version 1 is the only earlier `STABLE` version. Production AUC is higher, so `auc_drop` is negative. |
| capacity | No earlier stable version, so the rollback columns are `NULL` but the row stays (left join). |
| rev_assurance | Versions 1 and 2 are both `STABLE`; version 1 was re-deployed on 2025-03-01, after version 2 (2025-01-20), so version 1 is the target. |
| legacy_scoring | No production version, so it does not appear. |

## 4. Run on the platform's engines

The platform lets candidates choose mysql, oracle, tsql, db2 or postgresql, so check the schema script and expected output on each engine you intend to allow. For each engine:

1. Create the two tables, load the sample data, run the reference query.
2. Compare with the table in step 3.

Adjustments to check before you start:

| Engine | What to check |
|---|---|
| postgresql | Should run as written. |
| mysql | CTEs and `ROW_NUMBER()` need MySQL 8.0 or later. |
| oracle | Multi-row `INSERT ... VALUES` is not used (single-row statements only). String timestamps may need `TIMESTAMP '2025-03-05 09:00:00'` and `DATE '2025-03-10'` literals, or an `ALTER SESSION` for the date format. |
| tsql | In SQL Server, `TIMESTAMP` is a row-version type and cannot hold a date. In the schema script, change `deployed_at TIMESTAMP` to `DATETIME2`. |
| db2 | Should run as written; if the string timestamps are rejected, use `TIMESTAMP('2025-03-05 09:00:00')`. |

Result formatting differs between engines, so compare numbers rather than text:
- SQLite shows `0.9`; engines with `DECIMAL(4,2)` columns show `0.90`.
- If the platform compares output as text, check how it treats `0.9` against `0.90` and `NULL` against empty, and set the expected output to match each engine you allow.

## 5. Set up the question on the platform

I could not check HackerRank's Database question screens from here, so treat this as a checklist:

1. Paste the `CREATE TABLE` statements and the single-row `INSERT` statements from `q2.md` into the schema or setup section.
2. Paste the task text (columns, rules, ordering) as the problem statement; do not paste the "Instructor-only" part.
3. Use the expected output table above as the sample test case.
4. Make sure the result is compared with the exact column names (`model_name`, `prod_version`, `prod_auc`, `rollback_version`, `rollback_auc`, `auc_drop`) and the `ORDER BY model_name` rule.
5. Dry run on the platform with the reference query (expect a pass) and with one of the wrong variants from the script (expect a fail).
6. Suggested time limit: 20 minutes. Marking guide (15 points) is in `q2.md`.

## 6. Sign-off checklist

- [ ] `verify_q2.py` prints `REFERENCE: PASS` and five `CAUGHT` lines
- [ ] Expected table matches step 3
- [ ] Schema and data load on every engine you allow (step 4)
- [ ] Number formatting and `NULL` handling checked on each engine
- [ ] Platform dry runs done with the reference and a wrong variant (step 5)
