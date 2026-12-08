"""
Run this file after implementing solution.py.

1. Executes functional tests.
2. If all tests pass, checks the sample output.
3. Runs a lightweight runtime check on a generated dataset.

Usage:
    python run_checks.py
"""

import random
import time
import unittest

from solution import preprocess_customers
import test_cases


def run_functional_tests():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_cases)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def check_sample_output():
    records = test_cases.SAMPLE_RECORDS
    result = preprocess_customers(records)

    expected_summary = {
        "total_customers": 5,
        "average_monthly_charges": 510.00,
        "churn_rate_percent": 60.00,
        "new_customers": 2,
    }

    if not isinstance(result, dict):
        raise AssertionError("Return value must be a dictionary.")
    if result.get("summary") != expected_summary:
        raise AssertionError(
            f"Summary mismatch. Expected {expected_summary}, got {result.get('summary')}"
        )

    print("\n[SAMPLE OUTPUT CHECK] PASSED")
    print(f"Total customers: {result['summary']['total_customers']}")
    print(f"Average monthly charges: {result['summary']['average_monthly_charges']:.2f}")
    print(f"Churn rate: {result['summary']['churn_rate_percent']:.2f}%")
    print(f"New customers (tenure <= 6 months): {result['summary']['new_customers']}")


def check_runtime():
    # 20,000 unique records plus duplicate rows: enough to catch obviously
    # inefficient implementations without imposing a strict machine-dependent SLA.
    random.seed(7)
    records = []
    for i in range(20_000):
        records.append({
            "customer_id": f"C{i}",
            "tenure_months": random.randint(0, 120),
            "monthly_charges": round(random.uniform(100, 1500), 2),
            "contract": random.choice(["Monthly", "Quarterly", "Annual"]),
            "churn": random.randint(0, 1),
        })

    # Add duplicates to verify that the implementation handles them efficiently.
    records.extend(records[:2_000])

    start = time.perf_counter()
    result = preprocess_customers(records)
    elapsed = time.perf_counter() - start

    if result["summary"]["total_customers"] != 20_000:
        raise AssertionError("Runtime dataset check failed: duplicate handling is incorrect.")
    if elapsed > 3.0:
        raise AssertionError(
            f"Runtime check failed: {elapsed:.3f}s exceeds the 3.0s local target."
        )

    print(f"\n[RUNTIME CHECK] PASSED — {elapsed:.3f} seconds for 22,000 input rows")
    print("[NOTE] Runtime varies by machine; 3 seconds is a local practice target, not a HackerRank limit.")


if __name__ == "__main__":
    print("=== CUSTOMER CHURN PREPROCESSING: VALIDATION ===")
    if not run_functional_tests():
        print("\nFunctional tests failed. Fix solution.py and run again.")
        raise SystemExit(1)

    print("\nAll functional tests passed.")
    try:
        check_sample_output()
        check_runtime()
    except Exception as exc:
        print(f"\n[OUTPUT/RUNTIME CHECK] FAILED — {exc}")
        raise SystemExit(1)

    print("\nSUCCESS: All tests, output checks, and runtime checks passed.")
