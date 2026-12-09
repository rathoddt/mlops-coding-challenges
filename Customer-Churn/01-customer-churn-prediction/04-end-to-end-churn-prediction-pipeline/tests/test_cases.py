
import unittest
import copy

from solution import (
    load_data,
    validate_data,
    preprocess_data,
    train_model,
    evaluate_model,
    validate_model,
    promote_model,
)


# ---------------------------------------------------------
# Shared test data
# ---------------------------------------------------------

def sample_records():
    """Generate deterministic customer churn records."""
    records = []

    for i in range(20):
        records.append({
            "customer_id": f"C{i + 1:03d}",
            "tenure_months": (i % 12) + 1,
            "monthly_charges": 40.0 + (i * 2),
            "support_calls": i % 5,
            "churn": i % 2,
        })

    return records


def sample_metrics():
    return {
        "accuracy": 0.89,
        "precision": 0.81,
        "recall": 0.78,
        "f1": 0.79,
    }


def production_metrics():
    return {
        "accuracy": 0.86,
        "precision": 0.78,
        "recall": 0.76,
        "f1": 0.75,
    }


class DummyModel:
    """Simple model used to test evaluation and promotion."""

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, X):
        return self.predictions


# ---------------------------------------------------------
# TODO 1 — Data ingestion
# ---------------------------------------------------------

class TestLoadData(unittest.TestCase):

    def test_load_valid_records(self):
        records = sample_records()

        result = load_data(records)

        self.assertEqual(result, records)
        self.assertEqual(len(result), 20)

    def test_load_data_returns_copy(self):
        records = sample_records()

        result = load_data(records)

        self.assertIsNot(result, records)

    def test_load_data_does_not_modify_original(self):
        records = sample_records()
        original = copy.deepcopy(records)

        result = load_data(records)
        result[0]["tenure_months"] = 999

        self.assertEqual(records, original)

    def test_empty_records_rejected(self):
        with self.assertRaises(ValueError):
            load_data([])

    def test_invalid_input_type_rejected(self):
        with self.assertRaises(ValueError):
            load_data("customer records")


# ---------------------------------------------------------
# TODO 2 — Data validation
# ---------------------------------------------------------

class TestValidateData(unittest.TestCase):

    def test_valid_records(self):
        records = sample_records()

        result = validate_data(records)

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 20)

    def test_missing_required_field(self):
        records = sample_records()
        del records[0]["customer_id"]

        with self.assertRaises(ValueError):
            validate_data(records)

    def test_duplicate_customer_id(self):
        records = sample_records()
        records[1]["customer_id"] = records[0]["customer_id"]

        with self.assertRaises(ValueError):
            validate_data(records)

    def test_invalid_churn_label(self):
        records = sample_records()
        records[0]["churn"] = 2

        with self.assertRaises(ValueError):
            validate_data(records)

    def test_negative_tenure_rejected(self):
        records = sample_records()
        records[0]["tenure_months"] = -5

        with self.assertRaises(ValueError):
            validate_data(records)

    def test_boolean_numeric_value_rejected(self):
        records = sample_records()
        records[0]["tenure_months"] = True

        with self.assertRaises(ValueError):
            validate_data(records)

    def test_invalid_monthly_charges_rejected(self):
        records = sample_records()
        records[0]["monthly_charges"] = float("nan")

        with self.assertRaises(ValueError):
            validate_data(records)


# ---------------------------------------------------------
# TODO 3 — Data preprocessing
# ---------------------------------------------------------

class TestPreprocessData(unittest.TestCase):

    def setUp(self):
        self.records = sample_records()

    def test_preprocessing_returns_required_keys(self):
        result = preprocess_data(self.records)

        required_keys = {
            "X_train",
            "y_train",
            "X_test",
            "y_test",
        }

        self.assertEqual(set(result.keys()), required_keys)

    def test_training_features_match_labels(self):
        result = preprocess_data(self.records)

        self.assertEqual(
            len(result["X_train"]),
            len(result["y_train"])
        )

    def test_test_features_match_labels(self):
        result = preprocess_data(self.records)

        self.assertEqual(
            len(result["X_test"]),
            len(result["y_test"])
        )

    def test_train_test_split_contains_all_records(self):
        result = preprocess_data(self.records)

        total_records = (
            len(result["X_train"]) +
            len(result["X_test"])
        )

        self.assertEqual(total_records, len(self.records))

    def test_customer_id_not_used_as_feature(self):
        result = preprocess_data(self.records)

        for row in result["X_train"] + result["X_test"]:
            if isinstance(row, dict):
                self.assertNotIn("customer_id", row)

    def test_preprocessing_is_reproducible(self):
        first_result = preprocess_data(self.records)
        second_result = preprocess_data(self.records)

        self.assertEqual(first_result, second_result)


# ---------------------------------------------------------
# TODO 4 — Model training
# ---------------------------------------------------------

class TestTrainModel(unittest.TestCase):

    def setUp(self):
        self.train_data = {
            "X_train": [
                [12, 79.5, 3],
                [36, 55.0, 1],
                [8, 90.0, 4],
                [48, 45.0, 0],
            ],
            "y_train": [1, 0, 1, 0],
        }

    def test_train_returns_model(self):
        model = train_model(self.train_data)

        self.assertIsNotNone(model)

    def test_trained_model_has_predict_method(self):
        model = train_model(self.train_data)

        self.assertTrue(callable(getattr(model, "predict", None)))

    def test_model_predicts_binary_labels(self):
        model = train_model(self.train_data)

        predictions = model.predict(self.train_data["X_train"])

        self.assertEqual(len(predictions), len(self.train_data["X_train"]))

        for prediction in predictions:
            self.assertIn(prediction, (0, 1))


# ---------------------------------------------------------
# TODO 5 — Model evaluation
# ---------------------------------------------------------

class TestEvaluateModel(unittest.TestCase):

    def test_evaluation_returns_required_metrics(self):
        model = DummyModel([1, 0, 1, 0])

        test_data = {
            "X_test": [[1], [2], [3], [4]],
            "y_test": [1, 1, 0, 0],
        }

        result = evaluate_model(model, test_data)

        required_keys = {
            "accuracy",
            "precision",
            "recall",
            "f1",
        }

        self.assertEqual(set(result.keys()), required_keys)

    def test_metric_calculations(self):
        model = DummyModel([1, 0, 1, 0])

        test_data = {
            "X_test": [[1], [2], [3], [4]],
            "y_test": [1, 1, 0, 0],
        }

        result = evaluate_model(model, test_data)

        self.assertAlmostEqual(result["accuracy"], 0.50)
        self.assertAlmostEqual(result["precision"], 0.50)
        self.assertAlmostEqual(result["recall"], 0.50)
        self.assertAlmostEqual(result["f1"], 0.50)

    def test_perfect_predictions(self):
        model = DummyModel([1, 0, 1, 0])

        test_data = {
            "X_test": [[1], [2], [3], [4]],
            "y_test": [1, 0, 1, 0],
        }

        result = evaluate_model(model, test_data)

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 1.0)

    def test_zero_denominator_handled(self):
        model = DummyModel([0, 0, 0, 0])

        test_data = {
            "X_test": [[1], [2], [3], [4]],
            "y_test": [0, 0, 0, 0],
        }

        result = evaluate_model(model, test_data)

        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)

    def test_prediction_count_mismatch(self):
        model = DummyModel([1, 0])

        test_data = {
            "X_test": [[1], [2], [3]],
            "y_test": [1, 0, 1],
        }

        with self.assertRaises(ValueError):
            evaluate_model(model, test_data)


# ---------------------------------------------------------
# TODO 6 — Model validation gate
# ---------------------------------------------------------

class TestValidateModel(unittest.TestCase):

    def test_candidate_approved(self):
        result = validate_model(
            sample_metrics(),
            production_metrics()
        )

        self.assertTrue(result["approved"])

    def test_candidate_f1_below_threshold(self):
        candidate = sample_metrics()
        candidate["f1"] = 0.70

        result = validate_model(candidate, production_metrics())

        self.assertFalse(result["approved"])

    def test_candidate_f1_equal_to_production(self):
        candidate = sample_metrics()
        candidate["f1"] = 0.75

        result = validate_model(candidate, production_metrics())

        self.assertFalse(result["approved"])

    def test_candidate_recall_below_production(self):
        candidate = sample_metrics()
        candidate["recall"] = 0.70

        result = validate_model(candidate, production_metrics())

        self.assertFalse(result["approved"])

    def test_candidate_f1_exactly_at_minimum(self):
        candidate = sample_metrics()
        candidate["f1"] = 0.75

        production = production_metrics()
        production["f1"] = 0.70

        result = validate_model(candidate, production)

        self.assertTrue(result["approved"])

    def test_candidate_f1_higher_and_recall_equal(self):
        candidate = sample_metrics()
        candidate["recall"] = 0.76

        result = validate_model(candidate, production_metrics())

        self.assertTrue(result["approved"])

    def test_missing_metric_rejected(self):
        candidate = sample_metrics()
        del candidate["f1"]

        with self.assertRaises(ValueError):
            validate_model(candidate, production_metrics())

    def test_invalid_metric_range_rejected(self):
        candidate = sample_metrics()
        candidate["f1"] = 1.5

        with self.assertRaises(ValueError):
            validate_model(candidate, production_metrics())

    def test_non_numeric_metric_rejected(self):
        candidate = sample_metrics()
        candidate["f1"] = "0.80"

        with self.assertRaises(ValueError):
            validate_model(candidate, production_metrics())


# ---------------------------------------------------------
# TODO 7 — Model promotion or rejection
# ---------------------------------------------------------

class TestPromoteModel(unittest.TestCase):

    def test_approved_candidate_is_promoted(self):
        candidate_model = object()
        validation_result = {
            "approved": True,
            "reasons": [],
        }

        result = promote_model(candidate_model, validation_result)

        self.assertIs(result, candidate_model)

    def test_rejected_candidate_retains_production_model(self):
        candidate_model = object()
        production_model = object()

        validation_result = {
            "approved": False,
            "reasons": ["Candidate F1 did not improve"],
            "production_model": production_model,
        }

        result = promote_model(candidate_model, validation_result)

        self.assertIs(result, production_model)

    def test_rejected_candidate_without_production_model(self):
        candidate_model = object()

        validation_result = {
            "approved": False,
            "reasons": ["Candidate failed validation"],
        }

        with self.assertRaises(ValueError):
            promote_model(candidate_model, validation_result)


# ---------------------------------------------------------
# Test runner
# ---------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
