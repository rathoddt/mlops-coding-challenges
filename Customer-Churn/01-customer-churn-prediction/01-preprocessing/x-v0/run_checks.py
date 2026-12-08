"""
Clean HackerRank-style test report.

Statuses:
  PASS             Test executed and passed.
  FAIL             Test executed but an assertion failed.
  NOT IMPLEMENTED  The solution raised NotImplementedError.
  ERROR            Unexpected runtime/programming error.

Run:
    python run_checks.py
"""

import io
import unittest
from solution import preprocess_customers
import test_cases


class StatusResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.rows = []

    def startTest(self, test):
        super().startTest(test)
        self.current_test = test

    def addSuccess(self, test):
        super().addSuccess(test)
        self.rows.append((test._testMethodName, "PASS", ""))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        message = str(err[1]).splitlines()[0] if err[1] else "Assertion failed"
        self.rows.append((test._testMethodName, "FAIL", message))

    def addError(self, test, err):
        super().addError(test, err)
        error_type, error_value, _ = err
        if issubclass(error_type, NotImplementedError):
            status = "NOT IMPLEMENTED"
            message = str(error_value) or "Implementation is pending"
        else:
            status = "ERROR"
            message = f"{error_type.__name__}: {error_value}"
        self.rows.append((test._testMethodName, status, message))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.rows.append((test._testMethodName, "SKIPPED", reason))


def run_functional_tests():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_cases)
    result = StatusResult()
    suite.run(result)

    print("\n" + "=" * 78)
    print("FUNCTIONAL TEST REPORT")
    print("=" * 78)
    print(f"{'TEST CASE':52} {'STATUS':18} DETAILS")
    print("-" * 78)

    for name, status, details in result.rows:
        print(f"{name:52} {status:18} {details}")

    counts = {}
    for _, status, _ in result.rows:
        counts[status] = counts.get(status, 0) + 1

    print("-" * 78)
    print(
        f"TOTAL: {len(result.rows)} | "
        f"PASS: {counts.get('PASS', 0)} | "
        f"FAIL: {counts.get('FAIL', 0)} | "
        f"NOT IMPLEMENTED: {counts.get('NOT IMPLEMENTED', 0)} | "
        f"ERROR: {counts.get('ERROR', 0)}"
    )
    return counts


def check_sample_output():
    records = test_cases.SAMPLE_RECORDS
    result = preprocess_customers(records)

    expected = {
        "total_customers": 5,
        "average_monthly_charges": 510.00,
        "churn_rate_percent": 60.00,
        "new_customers": 2,
    }

    if not isinstance(result, dict):
        raise AssertionError("Function must return the required result dictionary.")

    actual = result.get("summary")
    if actual != expected:
        raise AssertionError(f"Expected summary {expected}; received {actual}")

    print("\n[SAMPLE OUTPUT] PASS")
    print(f"Total customers: {actual['total_customers']}")
    print(f"Average monthly charges: {actual['average_monthly_charges']:.2f}")
    print(f"Churn rate: {actual['churn_rate_percent']:.2f}%")
    print(f"New customers: {actual['new_customers']}")


def main():
    print("=" * 78)
    print("CUSTOMER CHURN PREPROCESSING — VALIDATION")
    print("=" * 78)

    counts = run_functional_tests()

    if counts.get("FAIL", 0) or counts.get("ERROR", 0) or counts.get("NOT IMPLEMENTED", 0):
        print("\nOVERALL STATUS: IN PROGRESS")
        print("Complete the pending TODOs or fix failing test cases, then rerun.")
        return

    try:
        check_sample_output()
    except NotImplementedError as exc:
        print(f"\n[SAMPLE OUTPUT] NOT IMPLEMENTED — {exc}")
        print("\nOVERALL STATUS: IN PROGRESS")
        return
    except Exception as exc:
        print(f"\n[SAMPLE OUTPUT] FAIL — {type(exc).__name__}: {exc}")
        print("\nOVERALL STATUS: FAIL")
        return

    print("\nOVERALL STATUS: ALL FUNCTIONAL TESTS AND OUTPUT CHECKS PASSED")


if __name__ == "__main__":
    main()
