
import unittest
import io

from tests.test_cases import (
    TestLoadData,
    TestValidateData,
    TestPreprocessData,
    TestTrainModel,
    TestEvaluateModel,
    TestValidateModel,
    TestPromoteModel,
)


# =========================================================
# TEST CONFIGURATION
# =========================================================

TEST_COMPONENTS = [
    ("TODO 1 — Data ingestion", TestLoadData),
    ("TODO 2 — Data validation", TestValidateData),
    ("TODO 3 — Data preprocessing", TestPreprocessData),
    ("TODO 4 — Model training", TestTrainModel),
    ("TODO 5 — Model evaluation", TestEvaluateModel),
    ("TODO 6 — Model validation gate", TestValidateModel),
    ("TODO 7 — Model promotion", TestPromoteModel),
]


# =========================================================
# COMPONENT TEST EXECUTION
# =========================================================

def run_component_tests(name, test_class):

    suite = unittest.TestLoader().loadTestsFromTestCase(test_class)

    result = unittest.TestResult()
    suite.run(result)

    total = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)

    passed = total - failures - errors - skipped

    if failures > 0:
        status = "FAIL"
    elif errors > 0:
        status = "ERROR"
    else:
        status = "PASS"

    print(
        f"{name}: {status} "
        f"({passed}/{total} tests passed)"
    )

    # Display concise failure details
    for test, _ in result.failures:
        print(f"  [FAIL] {test.id()}")

    for test, _ in result.errors:
        print(f"  [ERROR] {test.id()}")

    return {
        "total": total,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
    }


# =========================================================
# MAIN TEST RUNNER
# =========================================================

def main():

    print("=" * 88)
    print("CUSTOMER CHURN — END-TO-END ML PIPELINE")
    print("INCREMENTAL VALIDATION")
    print("=" * 88)
    print()

    overall = {
        "total": 0,
        "passed": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
    }

    for name, test_class in TEST_COMPONENTS:

        component_result = run_component_tests(
            name,
            test_class
        )

        for key in overall:
            overall[key] += component_result[key]

        print()

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print("-" * 88)

    not_implemented = 0

    print(
        f"TOTAL: {overall['total']} | "
        f"PASS: {overall['passed']} | "
        f"FAIL: {overall['failures']} | "
        f"NOT IMPLEMENTED: {not_implemented} | "
        f"ERROR: {overall['errors']} | "
        f"SKIPPED: {overall['skipped']}"
    )

    if overall["failures"] == 0 and overall["errors"] == 0:

        print("OVERALL: ALL COMPONENT AND INTEGRATION TESTS PASSED")

    else:

        print("OVERALL: IN PROGRESS — implement or fix remaining components")

    print("-" * 88)


if __name__ == "__main__":
    main()
