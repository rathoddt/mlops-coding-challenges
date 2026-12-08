"""All TODO component tests and integration tests are maintained in this file."""
import unittest
from solution import (
    deduplicate_customers, calculate_median, impute_missing_values,
    encode_contract, calculate_summary, preprocess_customers
)

SAMPLE = [
    {"customer_id":"C101","tenure_months":12,"monthly_charges":500,"contract":"Monthly","churn":1},
    {"customer_id":"C102","tenure_months":36,"monthly_charges":300,"contract":"Annual","churn":0},
    {"customer_id":"C103","tenure_months":3,"monthly_charges":700,"contract":"Monthly","churn":1},
    {"customer_id":"C104","tenure_months":24,"monthly_charges":450,"contract":"Annual","churn":0},
    {"customer_id":"C105","tenure_months":6,"monthly_charges":600,"contract":"Quarterly","churn":1},
]

class TestTODO1Deduplication(unittest.TestCase):
    component = "TODO 1 — Deduplication"
    def test_removes_duplicates_and_preserves_order(self):
        rows = [{"customer_id":x,"v":i} for i,x in enumerate(["C","A","B","A"])]
        out = deduplicate_customers(rows)
        self.assertEqual([r["customer_id"] for r in out], ["C","A","B"])
    def test_keeps_first_record(self):
        rows = [{"customer_id":"A","v":1},{"customer_id":"A","v":2}]
        self.assertEqual(deduplicate_customers(rows)[0]["v"], 1)
    def test_empty_input(self):
        self.assertEqual(deduplicate_customers([]), [])
    def test_does_not_mutate_input(self):
        rows = [{"customer_id":"A"},{"customer_id":"A"}]
        before = [dict(x) for x in rows]
        deduplicate_customers(rows)
        self.assertEqual(rows, before)

class TestTODO2Median(unittest.TestCase):
    component = "TODO 2 — Median calculation"
    def test_odd_count(self): self.assertEqual(calculate_median([10,30,20]), 20)
    def test_even_count(self): self.assertEqual(calculate_median([10,20,30,40]), 25)
    def test_ignores_none(self): self.assertEqual(calculate_median([10,None,30]), 20)
    def test_all_missing(self): self.assertEqual(calculate_median([None,None]), 0)
    def test_empty(self): self.assertEqual(calculate_median([]), 0)

class TestTODO3Imputation(unittest.TestCase):
    component = "TODO 3 — Missing-value imputation"
    def test_median_imputation(self):
        rows = [
            {"customer_id":"A","tenure_months":10,"monthly_charges":100,"contract":"Monthly","churn":0},
            {"customer_id":"B","tenure_months":None,"monthly_charges":None,"contract":"Annual","churn":1},
            {"customer_id":"C","tenure_months":30,"monthly_charges":300,"contract":"Annual","churn":0},
        ]
        out = impute_missing_values(rows)
        self.assertEqual(out[1]["tenure_months"], 20)
        self.assertEqual(out[1]["monthly_charges"], 200)
    def test_does_not_mutate_input(self):
        rows = [{"customer_id":"A","tenure_months":None,"monthly_charges":10,"contract":"Monthly","churn":0}]
        before = [dict(x) for x in rows]
        impute_missing_values(rows)
        self.assertEqual(rows, before)

class TestTODO4Encoding(unittest.TestCase):
    component = "TODO 4 — Contract encoding"
    def test_known_values(self):
        self.assertEqual([encode_contract(x) for x in ["Monthly","Quarterly","Annual"]], [0,1,2])
    def test_case_insensitive(self):
        self.assertEqual([encode_contract(x) for x in ["mOnThLy","QUARTERLY","annual"]], [0,1,2])
    def test_unknown_and_missing(self):
        self.assertEqual(encode_contract("Two-year"), -1)
        self.assertEqual(encode_contract(None), -1)

class TestTODO5Summary(unittest.TestCase):
    component = "TODO 5 — Summary statistics"
    def test_summary(self):
        rows = [
            {"customer_id":"A","tenure_months":12,"monthly_charges":500.0,"contract_code":0,"churn":1},
            {"customer_id":"B","tenure_months":36,"monthly_charges":300.0,"contract_code":2,"churn":0},
            {"customer_id":"C","tenure_months":3,"monthly_charges":700.0,"contract_code":0,"churn":1},
        ]
        self.assertEqual(calculate_summary(rows), {
            "total_customers":3,"average_monthly_charges":500.0,
            "churn_rate_percent":66.67,"new_customers":1
        })
    def test_empty(self):
        self.assertEqual(calculate_summary([]), {
            "total_customers":0,"average_monthly_charges":0.0,
            "churn_rate_percent":0.0,"new_customers":0
        })

class TestTODO6Integration(unittest.TestCase):
    component = "TODO 6 — Complete pipeline"
    def test_sample_pipeline(self):
        out = preprocess_customers(SAMPLE)
        self.assertEqual(out["summary"], {
            "total_customers":5,"average_monthly_charges":510.0,
            "churn_rate_percent":60.0,"new_customers":2
        })
        self.assertEqual([r["contract_code"] for r in out["customers"]], [0,2,0,2,1])
    def test_empty_pipeline(self):
        self.assertEqual(preprocess_customers([]), {
            "summary":{"total_customers":0,"average_monthly_charges":0.0,
                       "churn_rate_percent":0.0,"new_customers":0},
            "customers":[]
        })

if __name__ == "__main__":
    unittest.main(verbosity=2)
