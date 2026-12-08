
import unittest

from tests.test_cases import (
    TestTodo1DistributionValidation,
    TestTodo2ZeroProportionAdjustment,
    TestTodo3PSICalculation,
    TestTodo4DriftClassification,
    TestTodo5DriftEvaluation,
    TestTodo6EdgeCases,
)


TEST_COMPONENTS = [
    ("TODO 1 — Distribution validation", TestTodo1DistributionValidation),
    ("TODO 2 — Zero proportion adjustment", TestTodo2ZeroProportionAdjustment),
    ("TODO 3 — PSI calculation", TestTodo3PSICalculation),
    ("TODO 4 — Drift classification", TestTodo4DriftClassification),
    ("TODO 5 — Integrated drift evaluation", TestTodo5DriftEvaluation),
    ("TODO 6 — Bin alignment and edge cases", TestTodo6EdgeCases),
]


def run_component_tests(test_class):
    """Run all tests belonging to one TODO component."""

    suite = unittest.TestLoader().loadTestsFromTestCase(test_class)
    result = unittest.TestResult()

    suite.run(result)

    total = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)

    passed = total - failures - errors - skipped

    return {
        "total": total,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "failure_details": result.failures,
        "error_details": result.errors,
    }


def display_component_result(name, result):
    """Display test results for one component."""

    total = result["total"]
    passed = result["passed"]
    failures = result["failures"]
    errors = result["errors"]
    skipped = result["skipped"]

    if total == 0:
        status = "NOT IMPLEMENTED"
    elif failures > 0:
        status = "FAIL"
    elif errors > 0:
        status = "ERROR"
    elif skipped > 0:
        status = "IN PROGRESS"
    else:
        status = "PASS"

    print(f"\n{name}: {status} ({passed}/{total} tests passed)")

    for test_name, _ in result["failure_details"]:
        print(f"  [FAIL            ] {test_name}")

    for test_name, _ in result["error_details"]:
        print(f"  [ERROR           ] {test_name}")

    return status


def main():
    print("=" * 88)
    print("PSI DATA DRIFT — INCREMENTAL VALIDATION")
    print("=" * 88)

    total_tests = 0
    total_passed = 0
    total_failures = 0
    total_errors = 0
    total_skipped = 0
    component_statuses = []

    for name, test_class in TEST_COMPONENTS:

        result = run_component_tests(test_class)

        total_tests += result["total"]
        total_passed += result["passed"]
        total_failures += result["failures"]
        total_errors += result["errors"]
        total_skipped += result["skipped"]

        status = display_component_result(name, result)
        component_statuses.append(status)

    print("\n" + "-" * 88)
    print(
        f"TOTAL: {total_tests} | "
        f"PASS: {total_passed} | "
        f"FAIL: {total_failures} | "
        f"NOT IMPLEMENTED: 0 | "
        f"ERROR: {total_errors} | "
        f"SKIPPED: {total_skipped}"
    )

    if (
        total_tests > 0
        and total_passed == total_tests
        and total_failures == 0
        and total_errors == 0
        and total_skipped == 0
    ):
        print("OVERALL: ALL COMPONENT AND INTEGRATION TESTS PASSED")
    else:
        print("OVERALL: IN PROGRESS — implement or fix the remaining components")

    print("-" * 88)


if __name__ == "__main__":
    main()
