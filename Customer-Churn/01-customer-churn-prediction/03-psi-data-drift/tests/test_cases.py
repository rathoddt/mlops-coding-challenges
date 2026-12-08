
import unittest

from solution import (
    validate_distribution,
    adjust_zero_proportions,
    calculate_psi,
    get_drift_status,
    evaluate_drift,
)


class TestTodo1DistributionValidation(unittest.TestCase):
    component = "TODO 1 — Validate distributions"

    def test_valid_distributions(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.20, 0.25, 0.30, 0.25]
        self.assertIsNone(validate_distribution(expected, actual))

    def test_distribution_not_summing_to_one(self):
        expected = [0.40, 0.30, 0.20, 0.20]
        actual = [0.20, 0.25, 0.30, 0.25]
        with self.assertRaises(ValueError):
            validate_distribution(expected, actual)

    def test_negative_proportion_rejected(self):
        expected = [0.40, -0.10, 0.30, 0.40]
        actual = [0.20, 0.25, 0.30, 0.25]
        with self.assertRaises(ValueError):
            validate_distribution(expected, actual)

    def test_mismatched_bin_count_rejected(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.50, 0.50]
        with self.assertRaises(ValueError):
            validate_distribution(expected, actual)

    def test_empty_distribution_rejected(self):
        with self.assertRaises(ValueError):
            validate_distribution([], [])


class TestTodo2ZeroProportionAdjustment(unittest.TestCase):
    component = "TODO 2 — Handle zero proportions"

    def test_zero_proportion_adjusted(self):
        distribution = [0.50, 0.30, 0.20, 0.00]
        result = adjust_zero_proportions(distribution)

        self.assertTrue(all(value > 0 for value in result))

    def test_adjusted_distribution_sums_to_one(self):
        distribution = [0.50, 0.30, 0.20, 0.00]
        result = adjust_zero_proportions(distribution)

        self.assertAlmostEqual(sum(result), 1.0, places=6)

    def test_original_distribution_not_modified(self):
        distribution = [0.50, 0.30, 0.20, 0.00]
        original = distribution.copy()

        adjust_zero_proportions(distribution)

        self.assertEqual(distribution, original)

    def test_distribution_without_zeros(self):
        distribution = [0.40, 0.30, 0.20, 0.10]
        result = adjust_zero_proportions(distribution)

        self.assertEqual(result, distribution)


class TestTodo3PSICalculation(unittest.TestCase):
    component = "TODO 3 — Calculate PSI"

    def test_sample_psi(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.20, 0.25, 0.30, 0.25]

        result = calculate_psi(expected, actual)

        self.assertAlmostEqual(result, 0.3257, places=4)

    def test_identical_distributions(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.40, 0.30, 0.20, 0.10]

        result = calculate_psi(expected, actual)

        self.assertEqual(result, 0.0)

    def test_zero_proportions_handled(self):
        expected = [0.50, 0.30, 0.20, 0.00]
        actual = [0.40, 0.30, 0.20, 0.10]

        result = calculate_psi(expected, actual)

        self.assertIsInstance(result, float)
        self.assertGreaterEqual(result, 0.0)

    def test_invalid_distribution_rejected(self):
        expected = [0.50, 0.30, 0.20]
        actual = [0.20, 0.30, 0.50, 0.00]

        with self.assertRaises(ValueError):
            calculate_psi(expected, actual)


class TestTodo4DriftClassification(unittest.TestCase):
    component = "TODO 4 — Determine drift status"

    def test_no_significant_drift(self):
        self.assertEqual(
            get_drift_status(0.05),
            "No significant drift"
        )

    def test_lower_boundary_moderate_drift(self):
        self.assertEqual(
            get_drift_status(0.10),
            "Moderate Drift"
        )

    def test_moderate_drift(self):
        self.assertEqual(
            get_drift_status(0.20),
            "Moderate Drift"
        )

    def test_upper_boundary_moderate_drift(self):
        self.assertEqual(
            get_drift_status(0.25),
            "Moderate Drift"
        )

    def test_significant_drift(self):
        self.assertEqual(
            get_drift_status(0.30),
            "Significant Drift"
        )


class TestTodo5DriftEvaluation(unittest.TestCase):
    component = "TODO 5 — Integrate drift evaluation"

    def test_significant_drift_evaluation(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.20, 0.25, 0.30, 0.25]

        result = evaluate_drift(expected, actual)

        self.assertEqual(
            result["drift_status"],
            "Significant Drift"
        )
        self.assertEqual(
            result["action"],
            "Trigger model investigation"
        )

    def test_identical_distribution_evaluation(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.40, 0.30, 0.20, 0.10]

        result = evaluate_drift(expected, actual)

        self.assertEqual(result["psi"], 0.0)
        self.assertEqual(
            result["drift_status"],
            "No significant drift"
        )

    def test_result_contains_required_keys(self):
        expected = [0.40, 0.30, 0.20, 0.10]
        actual = [0.20, 0.25, 0.30, 0.25]

        result = evaluate_drift(expected, actual)

        self.assertIn("psi", result)
        self.assertIn("drift_status", result)
        self.assertIn("action", result)


class TestTodo6EdgeCases(unittest.TestCase):
    component = "TODO 6 — Bin alignment and edge cases"

    def test_boolean_proportion_rejected(self):
        expected = [True, 0.30, 0.20, 0.10]
        actual = [0.20, 0.25, 0.30, 0.25]

        with self.assertRaises(ValueError):
            validate_distribution(expected, actual)

    def test_string_proportion_rejected(self):
        expected = [0.40, "0.30", 0.20, 0.10]
        actual = [0.20, 0.25, 0.30, 0.25]

        with self.assertRaises(ValueError):
            validate_distribution(expected, actual)

    def test_all_zero_distribution_rejected(self):
        expected = [0.0, 0.0, 0.0, 0.0]
        actual = [0.20, 0.25, 0.30, 0.25]

        with self.assertRaises(ValueError):
            validate_distribution(expected, actual)

    def test_invalid_epsilon_rejected(self):
        distribution = [0.50, 0.30, 0.20, 0.00]

        with self.assertRaises(ValueError):
            adjust_zero_proportions(distribution, epsilon=0)

    def test_negative_epsilon_rejected(self):
        distribution = [0.50, 0.30, 0.20, 0.00]

        with self.assertRaises(ValueError):
            adjust_zero_proportions(distribution, epsilon=-0.001)


if __name__ == "__main__":
    unittest.main()
