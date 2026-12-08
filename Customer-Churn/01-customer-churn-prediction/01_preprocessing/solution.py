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
    non_none_values = [v for v in values if v is not None]
    if not non_none_values:
        return 0
    non_none_values.sort()
    n = len(non_none_values)
    if n % 2 == 1:
        return non_none_values[n // 2]
    else:
        return (non_none_values[n // 2 - 1] + non_none_values[n // 2]) / 2


def impute_missing_values(records):
    """TODO 3: Return copied records with missing numeric fields imputed."""
    tenure_values = [r["tenure_months"] for r in records if r["tenure_months"] is not None]
    charges_values = [r["monthly_charges"] for r in records if r["monthly_charges"] is not None]
    median_tenure = calculate_median(tenure_values)
    median_charges = calculate_median(charges_values)
    imputed_records = []
    for r in records:
        new_record = r.copy()
        if new_record["tenure_months"] is None:
            new_record["tenure_months"] = median_tenure
        if new_record["monthly_charges"] is None:
            new_record["monthly_charges"] = median_charges
        imputed_records.append(new_record)
    return imputed_records  
    


def encode_contract(contract):
    """TODO 4: Monthly=0, Quarterly=1, Annual=2, unknown/missing=-1.
    Use these hints:
    - First, check whether contract is None.
    - Normalize the contract string to lowercase.
    - Use the dictionary mapping.
    - Return -1 for unknown or missing values.""" 
    if contract is None:
        return -1
    contract = contract.lower()
    contract =contract.strip()  # Remove leading/trailing whitespace
    contract_mapping = {
        "monthly": 0,
        "quarterly": 1,
        "annual": 2,
    }

    contract_code = contract_mapping.get(contract, -1)
  
    return contract_code



def calculate_summary(records):
    """TODO 5: Calculate required summary from processed customer records.
    Implement calculate_summary(records) using these four metrics:
    1. Total customer count.
    2. Average monthly charges, rounded to two decimals.
    3. Churn rate percentage, rounded to two decimals.
    4. Number of new customers (tenure_months <= 6).
    """
    total_customers = len(records)
    if total_customers == 0:
        return {
            "total_customers": 0,
            "average_monthly_charges": 0.0,
            "churn_rate_percent": 0.0,
            "new_customers": 0
        }
    average_monthly_charges = round(sum(r["monthly_charges"] for r in records) / total_customers, 2)
    churn_count = sum(r["churn"] for r in records)
    churn_rate_percent = round((churn_count / total_customers) * 100, 2)
    new_customers = sum(1 for r in records if r["tenure_months"] <= 6)
    return {
        "total_customers": total_customers,
        "average_monthly_charges": average_monthly_charges,
        "churn_rate_percent": churn_rate_percent,
        "new_customers": new_customers
    }
    


def preprocess_customers(records):
    """TODO 6: Integrate all steps and return summary plus processed customers.
    Think about these steps:
        1. Call deduplicate_customers(records).
        2. Call impute_missing_values() on the deduplicated records.
        3. Add contract_code to each processed customer using encode_contract().
        4. Call calculate_summary() on the processed customers.
        5. Return a dictionary containing summary and customers.
    """
    deduplicated_records = deduplicate_customers(records)
    imputed_records = impute_missing_values(deduplicated_records)
    for r in imputed_records:
        r["contract_code"] = encode_contract(r.get("contract"))
    summary = calculate_summary(imputed_records)
    return {
        "summary": summary,
        "customers": imputed_records
    }   