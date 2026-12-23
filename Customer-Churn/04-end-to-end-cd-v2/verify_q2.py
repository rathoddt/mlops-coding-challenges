"""verify_q2.py: run the Q2 reference query (and five wrong variants) against the sample data in Q2-SQL- Rollback-Readiness-Report.md."""
import re, sqlite3, sys
from pathlib import Path

md = Path(sys.argv[1] if len(sys.argv) > 1 else "Q2-SQL- Rollback-Readiness-Report.md").read_text()
FENCE = "`" * 3   # the three-backtick code fence used in Q2-SQL- Rollback-Readiness-Report.md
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