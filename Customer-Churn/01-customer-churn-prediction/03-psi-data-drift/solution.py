
"""
Problem 3: Detect Data Drift Using PSI
Domain: MLOps Monitoring
Business Case: Customer Churn Prediction

Implement each function incrementally.
Follow the TODO sequence and validate using run_checks.py.
"""

import math


# ============================================================
# TODO 1: Validate distributions
# ============================================================

def validate_distribution(expected, actual):
    """
    Validate historical and current distributions.

    Requirements:
    1. Both inputs must be valid sequences.
    2. Values must be numeric (Boolean values excluded).
    3. Values must be non-negative.
    4. Each distribution must sum approximately to 1.0.
    5. Both distributions must have the same number of bins.

    Returns:
        None when valid.

    Raises:
        ValueError when validation fails.
    """

    # Step 1: Validate input types
    if not isinstance(expected, (list, tuple)) or not isinstance(actual, (list, tuple)):
        raise ValueError("Both expected and actual distributions must be lists or tuples")
    # Step 2: Check distributions are not empty
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("Distributions cannot be empty")
    # Step 3: Check both distributions have equal bin counts
    if len(expected) != len(actual):
        raise ValueError("Distributions must have the same number of bins")
    # Step 4: Validate individual proportions
    for i, val in enumerate(expected):
        if not isinstance(val, (int, float)):
            raise ValueError(f"Expected distribution value at index {i} must be numeric")
        if val < 0:
            raise ValueError(f"Expected distribution value at index {i} must be non-negative")
    for i, val in enumerate(actual):
        if not isinstance(val, (int, float)):
            raise ValueError(f"Actual distribution value at index {i} must be numeric")
        if val < 0:
            raise ValueError(f"Actual distribution value at index {i} must be non-negative")
    # Step 5: Validate distribution sums
    expected_sum = sum(expected)
    actual_sum = sum(actual)
    if abs(expected_sum - 1.0) > 1e-6:
        raise ValueError("Expected distribution must sum approximately to 1.0")
    if abs(actual_sum - 1.0) > 1e-6:
        raise ValueError("Actual distribution must sum approximately to 1.0")

    return None


# ============================================================
# TODO 2: Handle zero proportions
# ============================================================

def adjust_zero_proportions(distribution, epsilon=1e-6):
    """
    Safely adjust zero proportions using epsilon smoothing.

    Requirements:
    1. Replace zero values with a small positive value.
    2. Renormalize the adjusted distribution.
    3. Do not modify the original input.
    4. Validate epsilon.

    Parameters:
        distribution: List of proportions.
        epsilon: Small positive smoothing value.

    Returns:
        A new adjusted distribution.
    """

    # Step 1: Validate epsilon
    if not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("Epsilon must be a positive numeric value")
    # Step 2: Create a copy of the distribution
    adjusted_distribution = list(distribution)
    # Step 3: Replace zero values with epsilon
    for i in range(len(adjusted_distribution)):
        if adjusted_distribution[i] == 0:
            adjusted_distribution[i] = epsilon
    # Step 4: Calculate adjusted total
    adjusted_total = sum(adjusted_distribution)
    # Step 5: Normalize all values
    for i in range(len(adjusted_distribution)):
        adjusted_distribution[i] /= adjusted_total
    # Step 6: Return the adjusted distribution

    return adjusted_distribution


# ============================================================
# TODO 3: Calculate PSI
# ============================================================

def calculate_psi(expected, actual, epsilon=1e-6):
    """
    Calculate Population Stability Index.

    Formula:
        PSI = sum((A_i - E_i) * ln(A_i / E_i))

    Requirements:
    1. Validate both distributions.
    2. Handle zero proportions safely.
    3. Calculate PSI contribution for every bin.
    4. Sum all contributions.
    5. Round result to four decimal places.

    Returns:
        PSI value as a float.
    """

    # Step 1: Validate distributions
    validate_distribution(expected, actual)
    # Step 2: Adjust zero proportions
    expected = adjust_zero_proportions(expected, epsilon)
    actual = adjust_zero_proportions(actual, epsilon)
    # Step 3: Initialize PSI accumulator
    psi = 0.0
    # Step 4: Iterate through corresponding bins
    for e_val, a_val in zip(expected, actual):
        # Step 5: Calculate each bin's PSI contribution
        if e_val > 0 and a_val > 0:
            psi += (a_val - e_val) * math.log(a_val / e_val)
    # Step 6: Sum contributions

    # Step 7: Round and return PSI

    return round(psi, 4)

    # ============================================================
# TODO 4: Determine drift status
# ============================================================

def get_drift_status(psi):
    """
    Classify drift based on PSI.

    Thresholds:
        PSI < 0.10          : No significant drift
        0.10 <= PSI <= 0.25 : Moderate Drift
        PSI > 0.25          : Significant Drift

    Returns:
        Drift status as a string.
    """

    # Step 1: Validate PSI input
    if not isinstance(psi, (int, float)):
        raise TypeError("PSI must be a number")

    # Step 2: Check for no significant drift
    if psi < 0.10:
        return "No significant drift"

    # Step 3: Check for moderate drift
    if 0.10 <= psi <= 0.25:
        return "Moderate Drift"

    # Step 4: Check for significant drift
    return "Significant Drift"


# ============================================================
# TODO 5: Integrate drift evaluation
# ============================================================

def evaluate_drift(expected, actual, epsilon=1e-6):
    """
    Integrate PSI calculation and drift classification.

    Returns:
        Dictionary containing:
        - psi
        - drift_status
        - action
    """

    # Step 1: Calculate PSI
    psi = calculate_psi(expected, actual, epsilon)
    # Step 2: Determine drift status
    drift_status = get_drift_status(psi)
    # Step 3: Select recommended operational action
    if drift_status == "No significant drift":
        action = "Monitor"
    elif drift_status == "Moderate Drift":
        action = "Investigate"
    else:
        action = "Trigger model investigation"
    # Step 4: Return result dictionary
    return {
        "psi": psi,
        "drift_status": drift_status,
        "action": action
    }


# ============================================================
# TODO 6: Bin alignment and edge cases
# ============================================================

def validate_bins(expected, actual, expected_bins=None, actual_bins=None):
    """
    Validate that expected and actual distributions use
    consistent bin definitions and ordering.

    Requirements:
    1. Both distributions must have matching bin counts.
    2. If bin labels are supplied, they must match.
    3. Reject inconsistent bin definitions.

    Returns:
        None when valid.

    Raises:
        ValueError when bin alignment is invalid.
    """

    # Step 1: Check distribution lengths
    if len(expected) != len(actual):
        raise ValueError("Expected and actual distributions must have the same number of bins")
    # Step 2: Check whether bin labels were supplied
    if expected_bins is not None and actual_bins is not None:
        if len(expected_bins) != len(actual_bins):
            raise ValueError("Expected and actual bin labels must have the same length")
        if expected_bins != actual_bins:
            raise ValueError("Expected and actual bin labels must match exactly")
    # Step 3: Compare expected and actual bin definitions
    
    # Step 4: Reject mismatched bins

    # raise NotImplementedError("TODO 6: Implement validate_bins")


# ============================================================
# Main execution example
# ============================================================

if __name__ == "__main__":

    expected = [0.40, 0.30, 0.20, 0.10]
    actual = [0.20, 0.25, 0.30, 0.25]

    result = evaluate_drift(expected, actual)

    print("\nPOPULATION STABILITY INDEX — DATA DRIFT REPORT")
    print("=" * 55)
    print(f"PSI: {result['psi']}")
    print(f"Drift Status: {result['drift_status']}")
    print(f"Action: {result['action']}")
