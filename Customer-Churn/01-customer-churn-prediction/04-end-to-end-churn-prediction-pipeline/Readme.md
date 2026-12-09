# Problem 4: Build an End-to-End Churn Prediction Pipeline

**Difficulty:** Hard \| **Language:** Python \| **Domain:** ML Pipeline
/ MLOps

## 1. Business scenario

A telecom company wants to automate customer churn prediction. Data
scientists currently prepare customer data, train classification models,
evaluate them, and decide manually whether a new model should replace
the production model. The ML Operations team needs a reusable, testable
pipeline that makes this process repeatable and prevents an
underperforming candidate from replacing the production model.

## 2. Problem statement

Implement a simplified end-to-end Python pipeline with these stages:

1.  Data ingestion
2.  Data validation and preprocessing
3.  Model training
4.  Model evaluation
5.  Model validation gate
6.  Model promotion or rejection

Implement these public functions:

``` python
def load_data(records):
    pass

def validate_data(records):
    pass

def preprocess_data(records):
    pass

def train_model(train_data):
    pass

def evaluate_model(model, test_data):
    pass

def validate_model(candidate_metrics, production_metrics):
    pass

def promote_model(candidate_model, validation_result):
    pass
```

You may add helper functions, but preserve the public function names and
documented contracts.

## 3. Input data contract

For this coding exercise, `records` is a non-empty Python list of
dictionaries. Each dictionary represents one customer and contains:

  Field               Type      Description
  ------------------- --------- -----------------------------------------
  `customer_id`       string    Unique customer identifier
  `tenure_months`     integer   Subscription duration in months
  `monthly_charges`   number    Monthly customer charge
  `support_calls`     integer   Support calls in the observation period
  `churn`             integer   Target: `1` = churned, `0` = retained

Example:

``` python
records = [
    {
        "customer_id": "C001",
        "tenure_months": 12,
        "monthly_charges": 79.50,
        "support_calls": 3,
        "churn": 1
    },
    {
        "customer_id": "C002",
        "tenure_months": 36,
        "monthly_charges": 55.00,
        "support_calls": 1,
        "churn": 0
    }
]
```

This is an illustrative input shape, not a sufficient training dataset.
A usable dataset must contain enough records and both target classes.

### Validation rules

At minimum:

-   Input must be a non-empty list of dictionaries.
-   Every record must contain all required fields.
-   `customer_id` must be a non-empty string.
-   `tenure_months` and `support_calls` must be non-negative integers.
-   `monthly_charges` must be a finite, non-negative number.
-   `churn` must be integer `0` or `1`.
-   Reject Boolean values where numeric or integer values are expected
    (`bool` is a subclass of `int` in Python).
-   Reject duplicate customer IDs.
-   Do not silently allow missing or invalid values into training.

Use clear exceptions such as `ValueError`. Do not silently discard
invalid records unless you document and test that policy.

## 4. Pipeline implementation requirements

### TODO 1 --- Data ingestion

**Function:** `load_data(records)`

-   Accept the supplied records.
-   Return a safe working copy so later stages do not unexpectedly
    mutate caller-owned input.
-   Reject empty or unsupported input.
-   For this exercise, records are already supplied in memory.
    CSV/database ingestion is an optional extension.

### TODO 2 --- Data validation

**Function:** `validate_data(records)`

-   Validate the input structure, required fields, types, and allowed
    ranges.
-   Reject duplicate customer IDs and invalid target labels.
-   Choose and document one return contract: for example, return
    validated records or a validation result. Use it consistently.

### TODO 3 --- Preprocessing

**Function:** `preprocess_data(records)`

-   Separate model features from the target label.
-   Do not use `customer_id` as a model feature.
-   Handle missing values according to an explicit policy.
-   Create a reproducible train/test split using a fixed seed or a
    documented deterministic strategy.
-   Avoid data leakage: fit imputation/scaling parameters using training
    data only, then apply them to test data.

Suggested output:

``` python
{
    "X_train": [...],
    "y_train": [...],
    "X_test": [...],
    "y_test": [...]
}
```

You may choose another structure if it is documented and consistently
used.

### TODO 4 --- Model training

**Function:** `train_model(train_data)`

-   Train a binary classification model using the training features and
    labels.
-   Return a model object that can predict labels for unseen feature
    rows.
-   Keep training separate from evaluation.

**Dependency constraint:** Do not assume scikit-learn is installed.
Choose one approach and state it explicitly in your implementation:

1.  Use a supplied pure-Python model interface/class with a documented
    `fit` and `predict` contract; or
2.  Implement a simple logistic regression model in pure Python.

The starter code and tests must define the selected approach. Do not
leave the model implementation or input format ambiguous.

### TODO 5 --- Model evaluation

**Function:** `evaluate_model(model, test_data)`

Calculate:

\[ Accuracy = `\frac{TP + TN}{TP + TN + FP + FN}`{=tex} \]

\[ Precision = `\frac{TP}{TP + FP}`{=tex} \]

\[ Recall = `\frac{TP}{TP + FN}`{=tex} \]

\[ F1 = 2
`\times `{=tex}`\frac{Precision \times Recall}{Precision + Recall}`{=tex}
\]

Return a dictionary with these keys:

``` python
{
    "accuracy": 0.89,
    "precision": 0.81,
    "recall": 0.78,
    "f1": 0.79
}
```

Handle zero denominators safely. For this exercise, use `0.0` when a
metric's denominator is zero. Use unrounded values for comparisons;
round only for display or when explicitly required by tests.

### TODO 6 --- Model validation gate

**Function:** `validate_model(candidate_metrics, production_metrics)`

Approve the candidate only when **all three** conditions are true:

1.  Candidate F1-score is at least `0.75`.
2.  Candidate F1-score is strictly greater than production F1-score.
3.  Candidate recall is greater than or equal to production recall.

If any condition fails, reject the candidate and retain the current
production model.

Validate that the required metrics exist and are numeric, finite, and
within `[0.0, 1.0]`.

Suggested result:

``` python
{
    "approved": True,
    "reasons": []
}
```

For rejection, include useful reasons identifying failed conditions.
Document and test the reason format.

### TODO 7 --- Model promotion or rejection

**Function:** `promote_model(candidate_model, validation_result)`

-   If approved, return the candidate model.
-   If rejected, return the existing production model unchanged.
-   To keep the required signature, include the current production model
    in the validation result on the rejection path:

``` python
{
    "approved": False,
    "reasons": ["Candidate F1-score did not improve"],
    "production_model": production_model
}
```

For this coding exercise, promotion means selecting the active model
object. It does not deploy to an endpoint or modify an external
registry.

### TODO 8 --- Pipeline integration

Add a pipeline orchestration function or a `main` block that executes
the stages in order:

``` text
Load -> Validate -> Preprocess -> Train -> Evaluate
     -> Validate candidate -> Promote or retain champion
```

The pipeline should stop safely if a required stage fails. Return or
print clear stage outcomes. Keep business logic in the reusable
functions rather than putting everything in the orchestration code.

## 5. Model promotion rules

  Rule                Approval condition
  ------------------- ----------------------------------------
  Minimum quality     Candidate F1 \>= 0.75
  Improvement         Candidate F1 \> production F1
  Recall protection   Candidate recall \>= production recall

All three conditions must pass.

Example:

  Metric        Candidate   Production
  ----------- ----------- ------------
  Accuracy           0.89         0.86
  Precision          0.81         0.78
  Recall             0.78         0.76
  F1-score           0.79         0.75

The candidate passes all three conditions.

## 6. Expected output

For the example metrics above, output should be similar to:

``` text
========================================
CUSTOMER CHURN — ML PIPELINE
========================================
Data ingestion: SUCCESS
Data validation: SUCCESS
Preprocessing: SUCCESS
Model training: SUCCESS

Candidate Model:
    Accuracy: 0.89
    Precision: 0.81
    Recall: 0.78
    F1 Score: 0.79

Production Model:
    F1 Score: 0.75

Validation: PASSED
Model Promotion: APPROVED
========================================
```

Exact formatting is not important unless a test explicitly checks it.
The returned values and promotion decision are important.

## 7. Required edge-case tests

Test at least:

-   Empty input and unsupported input types.
-   Missing required fields and duplicate IDs.
-   Invalid numeric values, `NaN`, infinity, and negative values.
-   Boolean values supplied where integers/numbers are expected.
-   Invalid churn labels.
-   Dataset with only one target class.
-   Empty training or test partition.
-   Prediction count not matching test-label count.
-   Zero denominators in evaluation metrics.
-   Missing, non-numeric, non-finite, or out-of-range metrics.
-   Candidate F1 exactly `0.75`.
-   Candidate F1 equal to production F1.
-   Candidate recall below production recall.
-   Rejected candidate leaves the production model unchanged.

## 8. Suggested project structure

``` text
04-end-to-end-churn-prediction-pipeline/
├── README.md
├── problem.md
├── solution.py
├── run_checks.py
└── tests/
    ├── __init__.py
    └── test_cases.py
```

-   `README.md`: Full problem description, data contract, requirements,
    and MLOps extension.
-   `problem.md`: Concise candidate-facing problem and TODO checklist.
-   `solution.py`: Function implementations.
-   `run_checks.py`: Incremental test runner.
-   `tests/test_cases.py`: Unit and integration tests.

## 9. Production MLOps extension: Kubeflow, Model Registry, DVC, and Git

**Yes. These tools fit this workflow, but each has a distinct
responsibility.** They are an advanced extension; the core Python coding
challenge must run without them.

  -----------------------------------------------------------------------
  Capability              Tool                    Responsibility
  ----------------------- ----------------------- -----------------------
  Code versioning         Git                     Version source code,
                                                  tests, pipeline
                                                  definitions, and
                                                  configuration

  Data versioning         DVC                     Version dataset
                                                  references/content and
                                                  connect data to remote
                                                  storage

  Pipeline orchestration  Kubeflow Pipelines      Orchestrate ingestion,
                                                  validation,
                                                  preprocessing,
                                                  training, evaluation,
                                                  and promotion
                                                  components

  Experiment tracking     MLflow or compatible    Record parameters,
                          tracker                 metrics, artifacts, and
                                                  run metadata

  Model registry          MLflow Model Registry   Manage model versions,
                          or compatible registry  metadata, and approved
                                                  production
                                                  references/aliases

  Model serving           KServe or another       Deploy and expose the
                          serving platform        approved model for
                                                  inference
  -----------------------------------------------------------------------

### 9.1 Reference architecture

``` text
                 Git Repository
          (code, tests, pipeline config)
                       |
                       v
               Kubeflow Pipelines
                       |
       +---------------+----------------+
       |               |                |
       v               v                v
 Data Ingestion  Data Validation  Preprocessing
       |               |                |
       +---------------+----------------+
                       |
                       v
                 Model Training
                       |
                       v
                Model Evaluation
                       |
                       v
                Validation Gate
                       |
                 +-----+-----+
                 |           |
                PASS         FAIL
                 |           |
                 v           v
          Model Registry  Retain Champion
          new version     unchanged
                 |
                 v
             Model Serving

 DVC: dataset versions and data references
 Experiment tracking: parameters, metrics, artifacts, run metadata
```

### 9.2 Git --- code versioning

Version:

-   Preprocessing, training, evaluation, and validation code.
-   Kubeflow pipeline/component definitions.
-   Configuration and promotion thresholds.
-   Unit and integration tests.

A Git commit identifies the code version used for a run. Do not commit
credentials, secrets, or large raw datasets.

### 9.3 DVC --- data versioning

DVC can track dataset versions while keeping large data files outside
ordinary Git history. For example:

``` bash
dvc init
dvc add data/customer_churn.csv
git add data/customer_churn.csv.dvc .gitignore
git commit -m "Track customer churn dataset"
```

Configure a DVC remote for actual data storage. Associate the dataset
version or fingerprint with each model training run.

### 9.4 Kubeflow Pipelines --- orchestration

Wrap the Python stages as reusable components:

-   `load_data`
-   `validate_data`
-   `preprocess_data`
-   `train_model`
-   `evaluate_model`
-   `validate_model`
-   `promote_model`

Kubeflow Pipelines orchestrates component execution, dependencies, and
artifact passing. The Python functions in this exercise become the
business logic wrapped by those components.

### 9.5 Model Registry --- model lifecycle

Store model versions and metadata such as:

-   Model name and version.
-   Training run ID.
-   Git commit.
-   DVC dataset version or data fingerprint.
-   Evaluation metrics and validation decision.
-   Model artifact location.

Conceptual lifecycle:

``` text
Candidate Model -> Evaluation -> Validation Gate
                                  |
                     +------------+------------+
                     |                         |
                    PASS                       FAIL
                     |                         |
             Register new version       Keep Champion
             / update Champion alias    unchanged
```

A registry manages model lifecycle and metadata; it is not the same
thing as pipeline orchestration. Kubeflow Pipelines does not
automatically provide every model-registry capability.

## 10. Recommended implementation phases

### Phase A --- Python coding challenge

Implement and test the functions using the supplied input contract and
model interface. The core should run locally with the Python standard
library.

### Phase B --- Reproducibility

Add Git code versioning, DVC data versioning, fixed random seeds, and
run metadata.

### Phase C --- Experiment tracking and registry

Record parameters, metrics, and model artifacts. Register candidate
versions and preserve the production champion when validation fails.

### Phase D --- Kubeflow orchestration

Wrap the Python stages as Kubeflow components. Pass data/model artifacts
between stages and make the validation gate control the promotion path.

### Phase E --- Deployment and monitoring

Deploy the approved model using a serving platform. Monitor operational
health, feature drift, and model quality when labels become available.
Use findings to inform controlled retraining.

## 11. Acceptance criteria

-   All public functions follow their documented contracts.
-   Invalid input is rejected safely.
-   Preprocessing is reproducible and avoids data leakage.
-   The model predicts on the test dataset.
-   Accuracy, precision, recall, and F1 are calculated correctly.
-   All three promotion conditions are enforced.
-   A rejected candidate leaves the production model unchanged.
-   Unit and integration tests pass.
-   Core tests do not require Kubeflow, DVC, Git services, MLflow, or
    scikit-learn to be installed.

## 12. Interview discussion

1.  Why must preprocessing parameters be learned from training data
    only?
2.  Why is recall important in churn prediction?
3.  Why compare a candidate with the production champion?
4.  Why might higher accuracy still produce an unsuitable model?
5.  What is the difference between Git and DVC?
6.  What does Kubeflow Pipelines orchestrate?
7.  How does experiment tracking differ from a model registry?
8.  How do you ensure a failed candidate cannot replace production?
9.  How can you trace a deployed model to its code commit and dataset
    version?
10. How would you automate retraining without automatically promoting
    every new model?

------------------------------------------------------------------------

**Scope distinction:** This exercise tests Python pipeline design and
model-promotion logic. Kubeflow, DVC, Git, experiment tracking, registry
integration, and serving are production-oriented extensions. Complete
and test the core workflow before adding infrastructure dependencies.
