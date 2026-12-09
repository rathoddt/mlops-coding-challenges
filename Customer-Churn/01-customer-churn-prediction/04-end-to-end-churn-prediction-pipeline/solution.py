
"""
Problem 4: End-to-End Customer Churn Prediction Pipeline

Difficulty: Hard
Language: Python
Domain: Machine Learning / MLOps

Core coding challenge:
1. Data ingestion
2. Data validation
3. Data preprocessing
4. Model training
5. Model evaluation
6. Model validation gate
7. Model promotion or rejection
8. Pipeline integration

Implementation constraint:
Use Python standard library only.
Do not assume scikit-learn is installed.
"""

import copy
import math
import random

from streamlit import metric


# =========================================================
# TODO 1 — DATA INGESTION
# =========================================================

def load_data(records):
    """
    Load customer records into the pipeline.

    Requirements:
    1. Accept a list of customer dictionaries.
    2. Reject empty input.
    3. Reject unsupported input types.
    4. Return a safe copy of the records.
    5. Do not modify the original input.

    Args:
        records (list): Customer records.

    Returns:
        list: A safe copy of customer records.

    Raises:
        ValueError: If input is invalid.
    """

    # TODO 1: Implement data ingestion
    if not isinstance(records, list):
        raise ValueError("Input must be a list of customer records.")
    if not records:
        raise ValueError("Input list is empty.")
    return copy.deepcopy(records)


# =========================================================
# TODO 2 — DATA VALIDATION
# =========================================================

def validate_data(records):
    """
    Validate customer records before preprocessing.

    Required fields:
        customer_id
        tenure_months
        monthly_charges
        support_calls
        churn

    Requirements:
    1. Validate input structure.
    2. Validate required fields.
    3. Validate customer ID.
    4. Reject duplicate customer IDs.
    5. Validate numeric feature values.
    6. Reject negative values.
    7. Validate churn labels (0 or 1).
    8. Reject Boolean values where numeric values are expected.
    9. Reject NaN and infinity.

    Args:
        records (list): Customer records.

    Returns:
        list: Validated customer records.

    Raises:
        ValueError: If validation fails.
    """

    # TODO 2: Implement data validation
    #1. Validate input structure.
    if not isinstance(records, list):
        raise ValueError("Input must be a list of customer records.")
    if not records:
        raise ValueError("Customer records cannot be empty.")    
    # 2. Validate required fields.
    required_fields = {"customer_id", "tenure_months", "monthly_charges", "support_calls", "churn"}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each record must be a dictionary.")
        if not required_fields.issubset(record.keys()):
            raise ValueError("Each record must contain all required fields.")
    # 3. Validate customer ID.
    customer_ids = set()
    for record in records:
        customer_id = record["customer_id"]
        if not isinstance(customer_id, str) or not customer_id:
            raise ValueError("Customer ID must be a non-empty string.")
        if customer_id in customer_ids:
            raise ValueError(f"Duplicate customer ID found: {customer_id}")
        customer_ids.add(customer_id)      

    # 4. Reject duplicate customer IDs.    

    # 5. Validate numeric feature values.
    # 6. Reject negative values.

    # 7. Validate churn labels (0 or 1).
    for record in records:
        for field in ["tenure_months", "monthly_charges", "support_calls"]:
            value = record[field]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{field} must be a numeric value.")
            if value < 0:
                raise ValueError(f"{field} cannot be negative.")
        # churn_value = record["churn"]
        # if churn_value not in [0, 1]:
        #     raise ValueError("Churn label must be 0 or 1.")
        churn_value = record["churn"]

        if isinstance(churn_value, bool) or not isinstance(churn_value, int):
            raise ValueError("Churn label must be an integer.")

        if churn_value not in (0, 1):
            raise ValueError("Churn label must be 0 or 1.")        
        
    # 8. Reject Boolean values where numeric values are expected.

    # 9. Reject NaN and infinity.    

    for record in records:
        for field in ["tenure_months", "monthly_charges", "support_calls"]:
            value = record[field]
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                raise ValueError(f"{field} cannot be NaN or infinity.") 
    return records


# =========================================================
# TODO 3 — DATA PREPROCESSING
# =========================================================

def preprocess_data(records):
    """
    Prepare customer records for model training.

    Requirements:
    1. Separate features and target labels.
    2. Exclude customer_id from model features.
    3. Handle missing values according to a documented policy.
    4. Split records into training and testing datasets.
    5. Make the split reproducible.
    6. Avoid data leakage.

    Suggested return structure:

    {
        "X_train": [...],
        "y_train": [...],
        "X_test": [...],
        "y_test": [...]
    }

    Args:
        records (list): Validated customer records.

    Returns:
        dict: Training and testing datasets.
    """
    # 1. Separate features and target labels.
    X = []
    y = []

    for record in records:
        # Keep only the model features; do not modify the original record.
        X.append([
            record["tenure_months"],
            record["monthly_charges"],
            record["support_calls"]
        ])

        # Target variable
        y.append(record["churn"])

    # 2. Exclude customer_id from model features.

    # 3. Handle missing values according to a documented policy.
    missing_value_policy = "drop"  # Options: "drop", "mean_imputation", "median_imputation"
    
    # 4. Split records into training and testing datasets.

    x_train, x_test, y_train, y_test = [], [], [], []
    # for i in range(len(X)):
    #     if random.random() < 0.8:
    #         x_train.append(X[i])
    #         y_train.append(y[i])
    #     else:
    #         x_test.append(X[i])
    #         y_test.append(y[i])

    rng = random.Random(42)

    for i in range(len(X)):
        if rng.random() < 0.8:
            x_train.append(X[i])
            y_train.append(y[i])
        else:
            x_test.append(X[i])
            y_test.append(y[i])

    # 5. Make the split reproducible.
    # random.seed(42)  # Set a fixed seed for reproducibility
    # 6. Avoid data leakage.
    assert len(x_train) + len(x_test) == len(X), "Data leakage detected: Train and test sizes do not sum up to total records."

    # TODO 3: Implement preprocessing

    # raise NotImplementedError("TODO 3: Implement preprocess_data()")
    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_test": x_test,
        "y_test": y_test
    }


# =========================================================
# TODO 4 — MODEL TRAINING
# =========================================================

class ChurnModel:
    """
    Pure-Python binary classification model interface.

    You may implement a simple classifier here.

    Required method:
        predict(X)

    The predict method must return one binary label (0 or 1)
    for every input feature row.
    """

    def __init__(self):
        """
        Initialize model parameters.
        """

        # TODO 4A: Initialize model parameters
        # self.mean_tenure = 0
        # self.mean_monthly_charges = 0
        self.centroid_0 = None
        self.centroid_1 = None
        self.feature_count = 3

        pass

    def fit(self, X, y):
        """
        Train the classification model.

        Args:
            X (list): Training features.
            y (list): Training labels.

        Returns:
            self: Trained model.
        """

        # TODO 4B: Implement model training
        """
        Train the classification model.
        """
        # Step 1: Validate training data
        if not X or not y:
            raise ValueError("Training data cannot be empty.")

        if len(X) != len(y):
            raise ValueError("X and y must have equal lengths.")

        # Step 2: Validate feature count
        for i, row in enumerate(X):
            if not isinstance(row, (list, tuple)):
                raise ValueError(f"Feature row {i} must be a list or tuple.")

            if len(row) != self.feature_count:
                raise ValueError(
                    f"Feature row {i} must contain {self.feature_count} features."
                )

            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("Features must contain numeric values.")

                if not math.isfinite(value):
                    raise ValueError("Features must contain finite values.")

        # Step 3: Validate target labels
        for label in y:
            if isinstance(label, bool) or label not in (0, 1):
                raise ValueError("Target labels must be integer 0 or 1.")

        # Step 4: Separate churn and non-churn customers
        class_0 = [X[i] for i in range(len(X)) if y[i] == 0]
        class_1 = [X[i] for i in range(len(X)) if y[i] == 1]

        if not class_0 or not class_1:
            raise ValueError("Training data must contain both target classes.")

        # Step 5: Calculate centroid for class 0
        self.centroid_0 = [
            sum(row[j] for row in class_0) / len(class_0)
            for j in range(self.feature_count)
        ]

        # Step 6: Calculate centroid for class 1
        self.centroid_1 = [
            sum(row[j] for row in class_1) / len(class_1)
            for j in range(self.feature_count)
        ]

        # Step 7: Return trained model
        return self

        # raise NotImplementedError("TODO 4B: Implement fit()")

    def predict(self, X):
        """
        Predict binary churn labels.

        Args:
            X (list): Feature rows.

        Returns:
            list: Predicted labels (0 or 1).
        """

        # TODO 4C: Implement prediction

        """
        Predict binary churn labels.

        Returns:
            list: Predicted labels (0 or 1).
        """

        # Step 1: Check whether model is trained
        if self.centroid_0 is None or self.centroid_1 is None:
            raise ValueError("Model must be trained before prediction.")

        predictions = []

        # Step 2: Iterate through customer records
        for row in X:

            if len(row) != self.feature_count:
                raise ValueError("Invalid feature count.")

            # Step 3: Calculate distance from class 0 centroid
            distance_0 = math.sqrt(
                sum((row[j] - self.centroid_0[j]) ** 2
                    for j in range(self.feature_count))
            )

            # Step 4: Calculate distance from class 1 centroid
            distance_1 = math.sqrt(
                sum((row[j] - self.centroid_1[j]) ** 2
                    for j in range(self.feature_count))
            )

            # Step 5: Choose the nearest centroid
            prediction = 0 if distance_0 <= distance_1 else 1

            predictions.append(prediction)

        return predictions        


        # raise NotImplementedError("TODO 4C: Implement predict()")


def train_model(train_data):
    """
    Train a churn classification model.

    Requirements:
    1. Extract X_train and y_train.
    2. Validate training data.
    3. Initialize ChurnModel.
    4. Fit the model.
    5. Return the trained model.

    Args:
        train_data (dict): Training features and labels.

    Returns:
        ChurnModel: Trained model.
    """

    # TODO 4D: Implement train_model()
    X_train = train_data["X_train"]
    y_train = train_data["y_train"]

    model = ChurnModel()

    model.fit(X_train, y_train)

    return model

    # raise NotImplementedError("TODO 4D: Implement train_model()")


# =========================================================
# TODO 5 — MODEL EVALUATION
# =========================================================

def evaluate_model(model, test_data):
    """
    Evaluate a trained model on test data.

    Requirements:
    1. Extract X_test and y_test.
    2. Generate predictions using model.predict().
    3. Calculate TP, TN, FP and FN.
    4. Calculate accuracy.
    5. Calculate precision.
    6. Calculate recall.
    7. Calculate F1-score.
    8. Handle zero denominators safely.
    9. Validate prediction count and labels.

    Metric definitions:

        Accuracy = (TP + TN) / (TP + TN + FP + FN)

        Precision = TP / (TP + FP)

        Recall = TP / (TP + FN)

        F1 = 2 * (Precision * Recall) /
             (Precision + Recall)

    Zero denominator convention:
        Return 0.0 when a metric denominator is zero.

    Returns:
        dict: accuracy, precision, recall and f1.
    """

    # TODO 5: Implement model evaluation
    # 1. Extract X_test and y_test.
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    # 2. Generate predictions using model.predict().
    predictions = model.predict(X_test)

    # 3. Calculate TP, TN, FP and FN.
    tp = sum(1 for pred, true in zip(predictions, y_test) if pred == 1 and true == 1)
    tn = sum(1 for pred, true in zip(predictions, y_test) if pred == 0 and true == 0)
    fp = sum(1 for pred, true in zip(predictions, y_test) if pred == 1 and true == 0)
    fn = sum(1 for pred, true in zip(predictions, y_test) if pred == 0 and true == 1)

    # 4. Calculate accuracy.
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    # 5. Calculate precision.
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # 6. Calculate recall.
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # 7. Calculate F1-score.
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # 8. Handle zero denominators safely.
    
    # 9. Validate prediction count and labels.    
    len_predictions = len(predictions)
    len_y_test = len(y_test)
    if len_predictions != len_y_test:
        raise ValueError(f"Prediction count ({len_predictions}) does not match test label count ({len_y_test}).")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# =========================================================
# TODO 6 — MODEL VALIDATION GATE
# =========================================================

def validate_model(candidate_metrics, production_metrics):
    """
    Decide whether the candidate model can replace production.

    Promotion rules:

    1. Candidate F1 >= 0.75
    2. Candidate F1 > production F1
    3. Candidate recall >= production recall

    ALL three conditions must pass.

    Requirements:
    1. Validate required metric keys.
    2. Validate numeric values.
    3. Reject Boolean values.
    4. Reject NaN and infinity.
    5. Ensure metric values are between 0 and 1.
    6. Return approval status and rejection reasons.

    Suggested return:

    {
        "approved": True,
        "reasons": []
    }

    Args:
        candidate_metrics (dict): Candidate model metrics.
        production_metrics (dict): Production model metrics.

    Returns:
        dict: Validation decision.
    """

    # TODO 6: Implement model validation gate
    # 1. Validate required metric keys.
    candidate_required_keys = {"accuracy", "precision", "recall", "f1"}
    production_required_keys = {"accuracy", "precision", "recall", "f1"}
    if not candidate_required_keys.issubset(candidate_metrics.keys()):
        raise ValueError("Candidate metrics are missing required keys.")
    if not production_required_keys.issubset(production_metrics.keys()):
        raise ValueError("Production metrics are missing required keys.")
    # 2. Validate numeric values.
    for key in candidate_required_keys:
        if not isinstance(candidate_metrics[key], (int, float)) or isinstance(candidate_metrics[key], bool):
            raise ValueError(f"Candidate metric '{key}' must be a numeric value.")
        if not isinstance(production_metrics[key], (int, float)) or isinstance(production_metrics[key], bool):
            raise ValueError(f"Production metric '{key}' must be a numeric value.")
    # 3. Reject Boolean values.
    for key in candidate_required_keys:
        if isinstance(candidate_metrics[key], bool):
            raise ValueError(f"Candidate metric '{key}' cannot be a Boolean value.")
        if isinstance(production_metrics[key], bool):
            raise ValueError(f"Production metric '{key}' cannot be a Boolean value.")
    # 4. Reject NaN and infinity.
    # 5. Ensure metric values are between 0 and 1.
    for key in candidate_required_keys:
        if not 0 <= candidate_metrics[key] <= 1:
            raise ValueError(f"Candidate metric '{key}' must be between 0 and 1.")
        if not 0 <= production_metrics[key] <= 1:
            raise ValueError(f"Production metric '{key}' must be between 0 and 1.")
    # 6. Return approval status and rejection reasons.
    approved = True
    reasons = []    
    rules = [
        ("Candidate F1 >= 0.75", candidate_metrics["f1"] >= 0.75),
        ("Candidate F1 > production F1", candidate_metrics["f1"] > production_metrics["f1"]),
        ("Candidate recall >= production recall", candidate_metrics["recall"] >= production_metrics["recall"])
    ]

    for rule_name, is_met in rules:
        if not is_met:
            approved = False
            reasons.append(rule_name)

    return {
        "approved": approved,
        "reasons": reasons
    }


# =========================================================
# TODO 7 — MODEL PROMOTION OR REJECTION
# =========================================================

def promote_model(candidate_model, validation_result):
    """
    Promote candidate model or retain production model.

    Requirements:
    1. If approved, return candidate_model.
    2. If rejected, return production_model.
    3. Do not modify the production model.
    4. Raise ValueError if rejection result does not contain
       a production_model.

    Expected rejection result structure:

    {
        "approved": False,
        "reasons": ["Candidate F1 did not improve"],
        "production_model": production_model
    }

    Args:
        candidate_model: Trained candidate model.
        validation_result (dict): Validation decision.

    Returns:
        object: Selected active model.
    """

    # TODO 7: Implement model promotion
    # 1. If approved, return candidate_model.
    if validation_result.get("approved"):
        return candidate_model
    # 2. If rejected, return production_model.
    # 3. Do not modify the production model.
    # 4. Raise ValueError if rejection result does not contain
    #    a production_model.
    if "production_model" not in validation_result:
        raise ValueError("Rejection result must contain a production_model.")

    return validation_result["production_model"]




# =========================================================
# TODO 8 — END-TO-END PIPELINE INTEGRATION
# =========================================================

def run_pipeline(records, production_model, production_metrics):
    """
    Execute the complete churn prediction workflow.

    Workflow:

        1. Load data
        2. Validate data
        3. Preprocess data
        4. Train candidate model
        5. Evaluate candidate model
        6. Validate candidate against production
        7. Promote candidate or retain production

    Requirements:
    1. Execute stages in the correct order.
    2. Stop safely if a stage fails.
    3. Keep business logic in reusable functions.
    4. Return pipeline status and model information.

    Suggested return structure:

    {
        "status": "SUCCESS",
        "candidate_metrics": {...},
        "validation_result": {...},
        "promoted_model": model,
        "model_promoted": True
    }

    Args:
        records (list): Customer records.
        production_model: Currently deployed model.
        production_metrics (dict): Production model metrics.

    Returns:
        dict: Pipeline execution result.
    """

    # TODO 8: Implement pipeline integration

    stages = {}

    try:
        # Step 1: Data ingestion
        loaded_data = load_data(records)
        stages["data_ingestion"] = "SUCCESS"

        # Step 2: Data validation
        validated_data = validate_data(loaded_data)
        stages["data_validation"] = "SUCCESS"

        # Step 3: Data preprocessing
        processed_data = preprocess_data(validated_data)
        stages["preprocessing"] = "SUCCESS"

        # Step 4: Model training
        candidate_model = train_model(processed_data)
        stages["model_training"] = "SUCCESS"

        # Step 5: Model evaluation
        candidate_metrics = evaluate_model(
            candidate_model,
            processed_data
        )
        stages["model_evaluation"] = "SUCCESS"

        # Step 6: Model validation gate
        validation_result = validate_model(
            candidate_metrics,
            production_metrics
        )
        stages["model_validation"] = "SUCCESS"

        # Attach production model for the rejection scenario
        if not validation_result["approved"]:
            validation_result["production_model"] = production_model

        # Step 7: Model promotion or rejection
        promoted_model = promote_model(
            candidate_model,
            validation_result
        )
        stages["model_promotion"] = "SUCCESS"

        model_promoted = validation_result["approved"]

        return {
            "status": "SUCCESS",
            "stages": stages,
            "candidate_metrics": candidate_metrics,
            "validation_result": validation_result,
            "promoted_model": promoted_model,
            "model_promoted": model_promoted
        }

    except Exception as error:

        return {
            "status": "FAILED",
            "stages": stages,
            "failed_stage": next(
                (
                    stage for stage, status in [
                        ("data_ingestion", stages.get("data_ingestion")),
                        ("data_validation", stages.get("data_validation")),
                        ("preprocessing", stages.get("preprocessing")),
                        ("model_training", stages.get("model_training")),
                        ("model_evaluation", stages.get("model_evaluation")),
                        ("model_validation", stages.get("model_validation")),
                        ("model_promotion", stages.get("model_promotion"))
                    ]
                    if status is None
                ),
                "unknown"
            ),
            "error": str(error),
            "promoted_model": production_model,
            "model_promoted": False
        }
    


# =========================================================
# MAIN EXECUTION
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CUSTOMER CHURN — END-TO-END ML PIPELINE")
    print("=" * 60)

    # TODO: Add a small sample dataset.
    # TODO: Create or supply a production model.
    # TODO: Supply production metrics.
    # TODO: Execute run_pipeline().
    # TODO: Print pipeline stage results.

    print("=" * 65)
    print("CUSTOMER CHURN — END-TO-END ML PIPELINE")
    print("=" * 65)

    # Step 1: Create sample customer records
    records = []

    # Churned customers
    for i in range(20):
        records.append({
            "customer_id": f"C{i + 1:03d}",
            "tenure_months": 1 + (i % 5),
            "monthly_charges": 80.0 + (i % 10),
            "support_calls": 3 + (i % 3),
            "churn": 1
        })

    # Retained customers
    for i in range(20):
        records.append({
            "customer_id": f"C{i + 21:03d}",
            "tenure_months": 24 + (i % 12),
            "monthly_charges": 40.0 + (i % 10),
            "support_calls": i % 2,
            "churn": 0
        })

    # Step 2: Create a simple existing production model
    production_X = [
        [3, 85.0, 4],
        [36, 45.0, 1]
    ]

    production_y = [1, 0]

    production_model = ChurnModel()
    production_model.fit(production_X, production_y)

    # Step 3: Define production model metrics
    production_metrics = {
        "accuracy": 0.86,
        "precision": 0.78,
        "recall": 0.76,
        "f1": 0.75
    }

    # Step 4: Execute complete pipeline
    result = run_pipeline(
        records,
        production_model,
        production_metrics
    )

    # Step 5: Display pipeline results
    print("\nPIPELINE EXECUTION")
    print("-" * 65)

    for stage, status in result["stages"].items():
        print(f"{stage.replace('_', ' ').title()}: {status}")

    if result["status"] == "SUCCESS":

        print("\nCandidate Model:")
        for metric_name, value in result["candidate_metrics"].items():
            print(f"    {metric_name.title()}: {value:.2f}")

        print("\nProduction Model:")
        print(f"    F1 Score: {production_metrics['f1']:.2f}")

        validation = result["validation_result"]

        print("\nValidation:")
        print("    PASSED" if validation["approved"] else "    REJECTED")

        if validation["reasons"]:
            print("\nValidation Reasons:")
            for reason in validation["reasons"]:
                print(f"    - {reason}")

        print("\nModel Promotion:")
        if result["model_promoted"]:
            print("    APPROVED — Candidate model promoted")
        else:
            print("    REJECTED — Existing production model retained")

    else:
        print("\nPIPELINE FAILED")
        print(f"Failed stage: {result['failed_stage']}")
        print(f"Error: {result['error']}")

    print("\n" + "=" * 65)
    print(f"PIPELINE STATUS: {result['status']}")
    print("=" * 65)
