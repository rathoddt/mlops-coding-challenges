# Customer Churn — Incremental Test Template

Run from this folder:

```powershell
python test_runner.py
```

The runner executes component tests and full-pipeline integration tests. All tests live in one file: `tests/test_cases.py`.

Statuses:
- PASS: all tests for the component passed.
- FAIL: assertion mismatch.
- NOT IMPLEMENTED: function raised `NotImplementedError`.
- ERROR: unexpected exception.
- BLOCKED: reserved for tests whose prerequisites are unavailable.

No status flags or hardcoded TODO completion messages are used. The runner determines status by executing tests.

Implement one function at a time in `solution.py`, rerun the same command, and watch its component status change. The complete pipeline tests will pass only when `preprocess_customers()` is integrated.
