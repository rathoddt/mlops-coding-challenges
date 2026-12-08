"""Functional tests. Do not modify these tests while solving the exercise."""

import unittest
from solution import preprocess_customers


SAMPLE_RECORDS = [
    {"customer_id": "C101", "tenure_months": 12, "monthly_charges": 500, "contract": "Monthly", "churn": 1},
    {"customer_id": "C102", "tenure_months": 36, "monthly_charges": 300, "contract": "Annual", "churn": 0},
    {"customer_id": "C103", "tenure_months": 3, "monthly_charges": 700, "contract": "Monthly", "churn": 1},
    {"customer_id": "C104", "tenure_months": 24, "monthly_charges": 450, "contract": "Annual", "churn": 0},
    {"customer_id": "C105", "tenure_months": 6, "monthly_charges": 600, "contract": "Quarterly", "churn": 1},
]


class ChurnPreprocessingTests(unittest.TestCase):

    def test_sample_summary_and_encoding(self):
        result = preprocess_customers(SAMPLE_RECORDS)
        self.assertEqual(
            result["summary"],
            {
                "total_customers": 5,
                "average_monthly_charges": 510.00,
                "churn_rate_percent": 60.00,
                "new_customers": 2,
            },
        )
        self.assertEqual(
            [r["contract_code"] for r in result["customers"]],
            [0, 2, 0, 2, 1],
        )

    def test_duplicate_keeps_first_record_and_order(self):
        records = [
            {"customer_id": "A", "tenure_months": 10, "monthly_charges": 100, "contract": "Monthly", "churn": 0},
            {"customer_id": "B", "tenure_months": 20, "monthly_charges": 200, "contract": "Annual", "churn": 1},
            {"customer_id": "A", "tenure_months": 99, "monthly_charges": 999, "contract": "Annual", "churn": 1},
        ]
        result = preprocess_customers(records)
        self.assertEqual([r["customer_id"] for r in result["customers"]], ["A", "B"])
        self.assertEqual(result["customers"][0]["monthly_charges"], 100.0)
        self.assertEqual(result["summary"]["total_customers"], 2)

    def test_missing_values_use_median(self):
        records = [
            {"customer_id": "A", "tenure_months": 10, "monthly_charges": 100, "contract": "Monthly", "churn": 0},
            {"customer_id": "B", "tenure_months": None, "monthly_charges": None, "contract": "Quarterly", "churn": 1},
            {"customer_id": "C", "tenure_months": 30, "monthly_charges": 300, "contract": "Annual", "churn": 0},
        ]
        result = preprocess_customers(records)
        self.assertEqual(result["customers"][1]["tenure_months"], 20)
        self.assertEqual(result["customers"][1]["monthly_charges"], 200.0)
        self.assertEqual(result["summary"]["average_monthly_charges"], 200.0)

    def test_even_count_median(self):
        records = [
            {"customer_id": "A", "tenure_months": 10, "monthly_charges": 100, "contract": "Monthly", "churn": 0},
            {"customer_id": "B", "tenure_months": None, "monthly_charges": None, "contract": "Annual", "churn": 1},
            {"customer_id": "C", "tenure_months": 30, "monthly_charges": 300, "contract": "Annual", "churn": 0},
            {"customer_id": "D", "tenure_months": 40, "monthly_charges": 400, "contract": "Quarterly", "churn": 0},
            {"customer_id": "E", "tenure_months": 50, "monthly_charges": 500, "contract": "Monthly", "churn": 0},
        ]
        result = preprocess_customers(records)
        self.assertEqual(result["customers"][1]["tenure_months"], 35)
        self.assertEqual(result["customers"][1]["monthly_charges"], 350.0)

    def test_all_numeric_values_missing_fall_back_to_zero(self):
        records = [
            {"customer_id": "A", "tenure_months": None, "monthly_charges": None, "contract": None, "churn": 0},
            {"customer_id": "B", "tenure_months": None, "monthly_charges": None, "contract": "unknown", "churn": 1},
        ]
        result = preprocess_customers(records)
        for customer in result["customers"]:
            self.assertEqual(customer["tenure_months"], 0)
            self.assertEqual(customer["monthly_charges"], 0.0)
            self.assertEqual(customer["contract_code"], -1)
        self.assertEqual(result["summary"]["average_monthly_charges"], 0.0)
        self.assertEqual(result["summary"]["new_customers"], 2)

    def test_contract_encoding_is_case_insensitive(self):
        records = [
            {"customer_id": "A", "tenure_months": 7, "monthly_charges": 10, "contract": "mOnThLy", "churn": 0},
            {"customer_id": "B", "tenure_months": 8, "monthly_charges": 20, "contract": "QUARTERLY", "churn": 0},
            {"customer_id": "C", "tenure_months": 9, "monthly_charges": 30, "contract": "annual", "churn": 1},
        ]
        result = preprocess_customers(records)
        self.assertEqual([r["contract_code"] for r in result["customers"]], [0, 1, 2])

    def test_unknown_contract(self):
        records = [
            {"customer_id": "A", "tenure_months": 7, "monthly_charges": 10, "contract": "Two-year", "churn": 0},
        ]
        result = preprocess_customers(records)
        self.assertEqual(result["customers"][0]["contract_code"], -1)

    def test_empty_input(self):
        self.assertEqual(
            preprocess_customers([]),
            {
                "summary": {
                    "total_customers": 0,
                    "average_monthly_charges": 0.0,
                    "churn_rate_percent": 0.0,
                    "new_customers": 0,
                },
                "customers": [],
            },
        )

    def test_original_input_is_not_mutated(self):
        records = [
            {"customer_id": "A", "tenure_months": None, "monthly_charges": 10, "contract": "Monthly", "churn": 0},
        ]
        before = [dict(row) for row in records]
        preprocess_customers(records)
        self.assertEqual(records, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
