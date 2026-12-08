"""Implement the components incrementally. Keep function names/signatures unchanged."""

def deduplicate_customers(records):
    """TODO 1: Keep first occurrence per customer_id, preserving order."""
    unique_customers = []
    seen_ids = set()
    for customer in records:
        if customer["customer_id"] not in seen_ids:
            unique_customers.append(customer)
            seen_ids.add(customer["customer_id"])
    return unique_customers


def calculate_median(values):
    """TODO 2: Median of non-None values; return 0 if no values exist."""
    raise NotImplementedError


def impute_missing_values(records):
    """TODO 3: Return copied records with missing numeric fields imputed."""
    raise NotImplementedError


def encode_contract(contract):
    """TODO 4: Monthly=0, Quarterly=1, Annual=2, unknown/missing=-1."""
    raise NotImplementedError


def calculate_summary(records):
    """TODO 5: Calculate required summary from processed customer records."""
    raise NotImplementedError


def preprocess_customers(records):
    """TODO 6: Integrate all steps and return summary plus processed customers."""
    raise NotImplementedError
