"""Runs all tests and reports status by TODO component."""
import unittest
from collections import defaultdict
from tests import test_cases

class Result(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.rows = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.rows.append((test, "PASS", ""))
    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.rows.append((test, "FAIL", str(err[1]).splitlines()[0]))
    def addError(self, test, err):
        super().addError(test, err)
        typ, value, _ = err
        status = "NOT IMPLEMENTED" if issubclass(typ, NotImplementedError) else "ERROR"
        self.rows.append((test, status, str(value)))

def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_cases)
    result = Result()
    suite.run(result)
    grouped = defaultdict(list)
    for test, status, detail in result.rows:
        grouped[getattr(test, "component", "Other")].append((test, status, detail))

    print("\n" + "=" * 88)
    print("CUSTOMER CHURN — INCREMENTAL VALIDATION")
    print("=" * 88)
    totals = {"PASS":0, "FAIL":0, "NOT IMPLEMENTED":0, "ERROR":0}
    for component, rows in grouped.items():
        statuses = [x[1] for x in rows]
        overall = "PASS" if all(s == "PASS" for s in statuses) else (
            "ERROR" if "ERROR" in statuses else
            "FAIL" if "FAIL" in statuses else "NOT IMPLEMENTED"
        )
        print(f"\n{component}: {overall} ({statuses.count('PASS')}/{len(rows)} tests passed)")
        for test, status, detail in rows:
            totals[status] += 1
            print(f"  [{status:16}] {test._testMethodName}")
            if detail and status != "PASS":
                print(f"                   {detail}")
    count = len(result.rows)
    # print("\\n" + "-" * 88)
    print("\n" + "=" * 88)
    print("TOTAL: {} | PASS: {} | FAIL: {} | NOT IMPLEMENTED: {} | ERROR: {}".format(
        count, totals["PASS"], totals["FAIL"], totals["NOT IMPLEMENTED"], totals["ERROR"]))
    if totals["FAIL"] or totals["ERROR"]:
        print("OVERALL: FIX FAILURES/ERRORS")
    elif totals["NOT IMPLEMENTED"]:
        print("OVERALL: IN PROGRESS — implement remaining components")
    else:
        print("OVERALL: ALL COMPONENT AND INTEGRATION TESTS PASSED")

if __name__ == "__main__":
    main()
