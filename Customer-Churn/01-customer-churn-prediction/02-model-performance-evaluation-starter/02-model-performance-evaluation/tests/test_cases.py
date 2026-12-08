"""Single test module for all incremental TODOs."""
import unittest

from solution import (
    calculate_accuracy, calculate_precision, calculate_recall,
    calculate_f1_score, calculate_metrics, validate_counts,
)

class TestTodo1Accuracy(unittest.TestCase):
    component = "TODO 1 — Accuracy"
    def test_sample_accuracy(self):
        self.assertEqual(calculate_accuracy(180, 700, 50, 70), 0.88)
    def test_perfect_accuracy(self):
        self.assertEqual(calculate_accuracy(10, 10, 0, 0), 1.0)
    def test_zero_total_returns_zero(self):
        self.assertEqual(calculate_accuracy(0, 0, 0, 0), 0.0)

class TestTodo2Precision(unittest.TestCase):
    component = "TODO 2 — Precision"
    def test_sample_precision(self):
        self.assertEqual(calculate_precision(180, 50), 0.7826)
    def test_no_false_positives(self):
        self.assertEqual(calculate_precision(10, 0), 1.0)
    def test_zero_predicted_positives_returns_zero(self):
        self.assertEqual(calculate_precision(0, 0), 0.0)

class TestTodo3Recall(unittest.TestCase):
    component = "TODO 3 — Recall"
    def test_sample_recall(self):
        self.assertEqual(calculate_recall(180, 70), 0.72)
    def test_no_false_negatives(self):
        self.assertEqual(calculate_recall(10, 0), 1.0)
    def test_zero_actual_positives_returns_zero(self):
        self.assertEqual(calculate_recall(0, 0), 0.0)

class TestTodo4F1Score(unittest.TestCase):
    component = "TODO 4 — F1-score"
    def test_sample_f1(self):
        self.assertEqual(calculate_f1_score(0.7826, 0.72), 0.75)
    def test_equal_precision_recall(self):
        self.assertEqual(calculate_f1_score(0.8, 0.8), 0.8)
    def test_both_zero_returns_zero(self):
        self.assertEqual(calculate_f1_score(0.0, 0.0), 0.0)

class TestTodo5Integration(unittest.TestCase):
    component = "TODO 5 — Integrated metrics"
    def test_sample_metrics(self):
        self.assertEqual(calculate_metrics(180, 700, 50, 70), {
            "accuracy": 0.88, "precision": 0.7826,
            "recall": 0.72, "f1_score": 0.75,
        })
    def test_all_zero_counts(self):
        self.assertEqual(calculate_metrics(0, 0, 0, 0), {
            "accuracy": 0.0, "precision": 0.0,
            "recall": 0.0, "f1_score": 0.0,
        })
    def test_output_keys(self):
        self.assertEqual(set(calculate_metrics(1, 1, 1, 1)),
                         {"accuracy", "precision", "recall", "f1_score"})

class TestTodo6Validation(unittest.TestCase):
    component = "TODO 6 — Validation and edge cases"
    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            validate_counts(1, -1, 0, 0)
    def test_float_count_rejected(self):
        with self.assertRaises(ValueError):
            validate_counts(1.5, 2, 0, 0)
    def test_boolean_count_rejected(self):
        with self.assertRaises(ValueError):
            validate_counts(True, 2, 0, 0)
    def test_valid_counts_accepted(self):
        self.assertIsNone(validate_counts(180, 700, 50, 70))

if __name__ == "__main__":
    unittest.main()
