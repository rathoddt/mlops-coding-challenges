"""Run tests and display a compact status report by TODO."""
import unittest
from collections import defaultdict
from tests.test_cases import (
    TestTodo1Accuracy, TestTodo2Precision, TestTodo3Recall,
    TestTodo4F1Score, TestTodo5Integration, TestTodo6Validation,
)

TEST_CLASSES = [
    TestTodo1Accuracy, TestTodo2Precision, TestTodo3Recall,
    TestTodo4F1Score, TestTodo5Integration, TestTodo6Validation,
]

class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes = {}
    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes[test] = "PASS"
    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes[test] = "FAIL"
    def addError(self, test, err):
        # Keep the report compact; classify errors without printing tracebacks.
        self.outcomes[test] = (
            "NOT IMPLEMENTED" if err[0].__name__ == "NotImplementedError" else "ERROR"
        )

class RecordingRunner(unittest.TextTestRunner):
    resultclass = RecordingResult

def main():
    suite = unittest.TestSuite()
    tests_by_class = {}
    for cls in TEST_CLASSES:
        tests = list(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
        tests_by_class[cls] = tests
        suite.addTests(tests)

    result = RecordingRunner(stream=None, verbosity=0).run(suite)
    print("\n" + "=" * 88)
    print("MODEL PERFORMANCE EVALUATION — INCREMENTAL VALIDATION")
    print("=" * 88)

    totals = defaultdict(int)
    for cls in TEST_CLASSES:
        tests = tests_by_class[cls]
        statuses = [result.outcomes.get(test, "NOT RUN") for test in tests]
        passed = statuses.count("PASS")
        failed = statuses.count("FAIL")
        pending = statuses.count("NOT IMPLEMENTED")
        errors = statuses.count("ERROR")
        status = "PASS" if passed == len(tests) else (
            "NOT IMPLEMENTED" if pending == len(tests) else "IN PROGRESS"
        )
        print(f"\n{cls.component}: {status} ({passed}/{len(tests)} tests passed)")
        for test, test_status in zip(tests, statuses):
            print(f"  [{test_status:16}] {test._testMethodName}")
        totals["total"] += len(tests)
        totals["passed"] += passed
        totals["failed"] += failed
        totals["pending"] += pending
        totals["errors"] += errors

    print("\n" + "-" * 88)
    print(f"TOTAL: {totals['total']} | PASS: {totals['passed']} | FAIL: {totals['failed']} | NOT IMPLEMENTED: {totals['pending']} | ERROR: {totals['errors']}")
    if totals["passed"] == totals["total"]:
        print("OVERALL: ALL COMPONENT AND INTEGRATION TESTS PASSED")
    else:
        print("OVERALL: IN PROGRESS — implement or fix the remaining components")

if __name__ == "__main__":
    main()
