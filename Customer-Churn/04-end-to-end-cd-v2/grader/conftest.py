"""Weighted scoring plugin. Prints SCORE: x/100 and writes score.json."""
import json, os
import pytest

_points, _results = {}, {}

def pytest_configure(config):
    config.addinivalue_line("markers", "points(n): weight of this test")

def pytest_collection_modifyitems(items):
    for it in items:
        m = it.get_closest_marker("points")
        _points[it.nodeid] = m.args[0] if m else 0

def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.failed):
        _results[report.nodeid] = report.passed and report.when == "call"

def pytest_sessionfinish(session, exitstatus):
    total = sum(_points.values())
    earned = sum(p for n, p in _points.items() if _results.get(n))
    detail = {n.split("::")[-1]: {"points": p, "passed": bool(_results.get(n))} for n, p in _points.items()}
    print(f"\nSCORE: {earned}/{total}")
    with open(os.environ.get("SCORE_OUT", "score.json"), "w") as f:
        json.dump({"score": earned, "total": total, "tests": detail}, f, indent=2)
