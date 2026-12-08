"""
Your implementation goes here.

Keep the function name and signature unchanged:
    preprocess_customers(records)

Return the structure specified in problem.md.
"""
def deduplicate_customers(records):
    unique_customers = []
    seen_ids = set()

    for customer in records:
        if customer["customer_id"] not in seen_ids:
            unique_customers.append(customer)
            seen_ids.add(customer["customer_id"])

    return unique_customers

def preprocess_customers(records):
    # TODO 1a: Deduplicate by customer_id, keeping the first occurrence.
    unique_customers = deduplicate_customers(records)

    # TODO 2: Calculate medians for tenure_months and monthly_charges.
    # TODO 3: Impute missing values.
    # TODO 4: Encode contract types.
    # TODO 5: Calculate summary statistics.
    # TODO 6: Return {"summary": ..., "customers": ...}.
    raise NotImplementedError("Implement preprocess_customers(records)")

