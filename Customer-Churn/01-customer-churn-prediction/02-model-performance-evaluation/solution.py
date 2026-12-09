"""Implement the model evaluation functions incrementally."""

def calculate_accuracy(tp, tn, fp, fn):
    """TODO 1: How many predictions were correct overall?
               Calculate accuracy, rounded to 4 decimal places.               
    """
    # Step 1: Calculate total predictions
    # Step 2: Calculate correct predictions
    # Step 3: Calculate accuracy
    # Step 4: Round to 4 decimal places    

    total_predictions = tp + tn + fp + fn
    if total_predictions == 0:
        return 0.0
    correct_predictions = tp + tn
    accuracy = correct_predictions / total_predictions
    return round(accuracy, 4)

    

def calculate_precision(tp, fp):
    """TODO 2: Of customers predicted to churn, how many actually churned?.
               Calculate precision, rounded to 4 decimal places."""
    # print("Calculating precision...")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return round(precision, 4)


def calculate_recall(tp, fn):
    """TODO 3: Of customers who actually churned, how many did the model identify?
               Calculate recall, rounded to 4 decimal places."""
    # print("Calculating recall...")
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return round(recall, 4)

def calculate_f1_score(precision, recall):
    """TODO 4: What is the harmonic mean of precision and recall?
    Calculate F1-score, rounded to 4 decimal places."""
    # print("Calculating F1-score...")
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return round(f1_score, 4)

def calculate_metrics(tp, tn, fp, fn):
    """TODO 5: Integrate all metrics and return a dictionary."""
    print("Calculating metrics...")
    accuracy = calculate_accuracy(tp, tn, fp, fn)
    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)
    f1_score = calculate_f1_score(precision, recall)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }


def validate_counts(*counts):
    """Validate non-negative integer counts (booleans excluded)."""

    for count in counts:

        # Reject Boolean values (bool is a subclass of int)
        if isinstance(count, bool):
            raise ValueError("Boolean values are not valid counts")

        # Reject non-integer values, including floats
        if not isinstance(count, int):
            raise ValueError("All counts must be integers")

        # Reject negative integers
        if count < 0:
            raise ValueError("All counts must be non-negative")