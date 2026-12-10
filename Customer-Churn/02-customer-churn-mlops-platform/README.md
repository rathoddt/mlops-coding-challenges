# Problem 5 --- Production-Grade Customer Churn MLOps Platform

**Difficulty:** Medium--Hard\
**Project type:** MLOps capstone\
**Business domain:** Telecommunications / Customer Retention\
**Approach:** Python-first coding challenge, followed by real MLOps tool
integrations.

## 1. Project overview

A telecommunications company has approximately **2 million active
customers**. Its data science team has developed a customer-churn
prediction model and wants to operationalize it across
customer-retention operations.

The current process has several weaknesses:

-   Training datasets are not versioned.
-   Previous model results cannot be reliably reproduced.
-   Engineers can overwrite model artifacts.
-   There is no centralized model registry.
-   Retraining is mostly manual.
-   Model performance is not continuously monitored.
-   There is no reliable rollback mechanism.
-   Teams may use inconsistent model versions.

The goal is to build an MLOps workflow that manages the churn model
throughout its lifecycle: data preparation, training, experiment
tracking, registration, validation, promotion, deployment, monitoring,
retraining and rollback.

This extends Problem 4. Problem 4 focuses on building a working
end-to-end ML pipeline; Problem 5 focuses on making it reproducible,
governable and operationally reliable.

## 2. Learning objectives

By completing this project, you will practise how to:

1.  Version source code and pipeline definitions with Git.
2.  Version datasets and model artifacts with DVC.
3.  Implement a reproducible ML training workflow.
4.  Train and evaluate logistic regression without requiring
    scikit-learn.
5.  Record experiment parameters, metrics and artifact references.
6.  Build a model registry and manage model versions.
7.  Compare a candidate model with the production champion.
8.  Orchestrate workflow stages with Kubeflow Pipelines.
9.  Monitor model performance and feature distribution.
10. Trigger retraining and roll back a model when required.

## 3. Target MLOps workflow

``` text
Git source control
       |
       v
DVC dataset versioning
       |
       v
Data ingestion and validation
       |
       v
Feature preprocessing
       |
       v
Model training
       |
       v
Experiment tracking
       |
       v
Model evaluation
       |
       v
Model registry
       |
       v
Champion / challenger validation
       |
       +---- Rejected ----> Retain production champion
       |
       v
Model promotion
       |
       v
Deployment
       |
       v
Production monitoring
       |
       +---- Degradation / drift ----> Retraining workflow
       |
       +---- Failed release ----------> Rollback
```

### Technology responsibilities

  -----------------------------------------------------------------------
  Technology                          Responsibility
  ----------------------------------- -----------------------------------
  Git                                 Source-code versioning, branches,
                                      commits and release tags

  DVC                                 Dataset and model-artifact
                                      versioning

  Python                              Data validation, feature
                                      processing, training, evaluation
                                      and lifecycle logic

  Experiment tracking                 Record parameters, metrics, run
                                      identifiers and artifact references

  Model registry                      Register model versions and track
                                      lifecycle stages

  Kubeflow Pipelines                  Orchestrate repeatable ML workflow
                                      components

  Monitoring                          Track model quality, feature
                                      distribution and retraining signals
  -----------------------------------------------------------------------

The initial registry may be implemented as a lightweight Python
component. Integration with MLflow Model Registry or another registry
can be added later.

## 4. Model specification

### 4.1 Algorithm

Implement **binary logistic regression using pure Python**. The core
coding challenge must not assume that scikit-learn or NumPy is
installed.

Requirements:

-   Use the sigmoid function to convert a linear score into a
    probability.
-   Use gradient descent to learn model parameters.
-   Make learning rate and epoch count configurable.
-   Make the classification threshold configurable.
-   Ensure deterministic training for identical inputs and
    configuration.
-   Make model parameters serializable so a trained model can be saved
    and loaded.

Illustrative interface:

``` python
model = LogisticRegression(
    learning_rate=0.01,
    epochs=1000,
    threshold=0.5
)

model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
predictions = model.predict(X_test)
```

The final implementation must follow the function signatures and
contracts defined in `problem.md` and the tests.

### 4.2 Input format

Each customer has three numeric features, in this exact order:

1.  `tenure_months`
2.  `monthly_charges`
3.  `support_calls`

Target: - `1` --- Customer churned. - `0` --- Customer retained.

Example:

``` python
training_data = {
    "X": [
        [12, 79.50, 3],
        [36, 45.00, 1],
        [6, 95.00, 7],
        [48, 35.00, 0]
    ],
    "y": [1, 0, 1, 0]
}
```

`X` and `y` must have equal lengths. Each feature row must contain
exactly three values in the documented order.

### 4.3 Input validation

At minimum, validate:

-   Empty training data.
-   Mismatched feature and label counts.
-   Rows with an incorrect number of features.
-   Non-numeric feature values.
-   Boolean values supplied where numeric values are expected.
-   NaN or infinite feature values.
-   Labels other than integer `0` or `1`.
-   Invalid learning rates, epoch counts or thresholds.
-   Prediction requests made before training.

Raise clear exceptions rather than silently accepting malformed input.

### 4.4 Evaluation metrics

Evaluate using accuracy, precision, recall and F1 score.

Recall is important because false negatives represent customers who
churn but were not identified. Precision also matters because retention
teams have limited capacity to contact customers. Do not rely on
accuracy alone when comparing models.

## 5. Implementation modules

  -----------------------------------------------------------------------
  Module                  Challenge               Expected outcome
  ----------------------- ----------------------- -----------------------
  1                       Git-based code          Track code,
                          versioning              configuration and
                                                  pipeline changes

  2                       DVC data versioning     Reproduce training
                                                  datasets and track
                                                  artifact versions

  3                       Model training          Implement pure Python
                                                  logistic regression

  4                       Experiment tracking     Record parameters,
                                                  metrics and run
                                                  metadata

  5                       Model registry          Register, list and
                                                  retrieve model versions

  6                       Kubeflow orchestration  Define pipeline
                                                  components and
                                                  execution dependencies

  7                       Model promotion         Apply
                                                  champion--challenger
                                                  validation rules

  8                       Deployment lifecycle    Support deployment
                                                  state, monitoring and
                                                  rollback
  -----------------------------------------------------------------------

### Coding versus infrastructure

Keep these activities distinct:

-   Python functions and classes are validated with automated tests.
-   Git and DVC are exercised with their actual command-line workflows.
-   Kubeflow work includes pipeline component and orchestration
    definitions.
-   Registry behaviour is first implemented and tested locally; a real
    registry integration is a later extension.

Do not claim that a remote DVC operation or Kubeflow execution succeeded
unless it was actually configured and run.

## 6. Additional MLOps coding challenges

  ----------------------------------------------------------------------------
  Problem           Challenge              Difficulty        Python concepts
  ----------------- ---------------------- ----------------- -----------------
  6                 Identify missing and   Easy              Dictionaries,
                    stale customer records                   dates

  7                 Detect model           Medium            Metrics,
                    performance                              calculations
                    degradation                              

  8                 Implement automated    Medium            Conditional logic
                    retraining triggers                      

  9                 Implement              Medium--Hard      Sorting, metrics
                    champion--challenger                     
                    comparison                               

  10                Implement model        Medium            Classes,
                    version registry                         dictionaries

  11                Implement model        Hard              State management
                    rollback mechanism                       

  12                Detect feature         Hard              Statistics
                    distribution drift                       

  13                Identify unfair churn  Hard              Grouped metrics
                    predictions across                       
                    customer groups                          
  ----------------------------------------------------------------------------

These exercises should remain independently testable. Where an exercise
overlaps with a capstone module, the standalone problem should focus on
the core algorithm or data structure, while the capstone demonstrates
its use in the wider workflow.

## 7. Example exercise --- Automated Retraining Trigger

### Problem

Given daily model-performance metrics, determine whether the production
model should be retrained.

### Input

``` python
daily_metrics = [
    {"day": 1, "accuracy": 0.92},
    {"day": 2, "accuracy": 0.91},
    {"day": 3, "accuracy": 0.88},
    {"day": 4, "accuracy": 0.84},
    {"day": 5, "accuracy": 0.79}
]
```

### Rules

-   Baseline accuracy is the first day's accuracy.
-   Current accuracy is the latest day's accuracy.
-   Retraining threshold is 10% relative degradation.
-   Trigger retraining when degradation is greater than or equal to the
    threshold.

### Calculation

``` text
Degradation = ((Baseline Accuracy - Current Accuracy)
               / Baseline Accuracy) * 100

             = ((0.92 - 0.79) / 0.92) * 100
             = 14.13%
```

### Expected output

``` text
Baseline Accuracy: 0.92
Current Accuracy: 0.79
Performance Degradation: 14.13%
Retraining Required: YES
```

**Extension:** A production monitoring system should not rely on
accuracy alone. Extend the exercise to monitor precision, recall and F1,
and account for changes in customer population and feature
distributions.

## 8. Repository structure

``` text
Customer-Churn/
│
├── 01-customer-churn-prediction/
│   ├── 01-preprocessing/
│   ├── 02-model-performance-evaluation/
│   ├── 03-psi-data-drift/
│   └── 04-end-to-end-churn-prediction-pipeline/
│
└── 02-customer-churn-mlops-platform/
    ├── README.md
    ├── problem.md
    ├── requirements.txt
    ├── config/
    │   └── model_config.yaml
    ├── data/
    │   └── .gitignore
    ├── src/
    │   ├── data/
    │   ├── features/
    │   ├── models/
    │   ├── experiments/
    │   ├── registry/
    │   ├── monitoring/
    │   └── deployment/
    ├── pipelines/
    │   └── churn_training_pipeline.py
    ├── tests/
    ├── dvc.yaml
    ├── params.yaml
    └── solution.py
```

## 9. Recommended implementation phases

Implement one TODO at a time, run the relevant tests, review the output
and then proceed.

### Phase 1 --- Core model

-   Define the model interface and input contract.
-   Implement sigmoid and logistic regression.
-   Implement gradient descent.
-   Implement probability and class predictions.
-   Add model serialization and deserialization.
-   Validate model behaviour with unit tests.

### Phase 2 --- Reproducibility

-   Initialize and use Git for source control.
-   Track meaningful code and configuration changes.
-   Initialize DVC.
-   Track the training dataset and its versions.
-   Record dataset and code references with each training run.

### Phase 3 --- Model lifecycle

-   Record experiment parameters and metrics.
-   Implement a model registry.
-   Register and retrieve model versions.
-   Compare candidate and production models.
-   Implement promotion and rollback rules.

### Phase 4 --- Workflow orchestration

-   Split the workflow into reusable pipeline components.
-   Define component inputs and outputs.
-   Build the Kubeflow Pipeline.
-   Define stage dependencies and artifact passing.
-   Execute and inspect a pipeline run in a configured environment.

### Phase 5 --- Production operations

-   Monitor model performance.
-   Detect feature distribution drift.
-   Implement retraining triggers.
-   Compare candidate and champion models.
-   Roll back a failed or degraded release.
-   Record lifecycle events for auditability.

## 10. Development and validation principles

1.  **Incremental implementation:** Complete one TODO before moving to
    the next.
2.  **Test-driven validation:** Run focused tests after each component
    and the full test suite after integration.
3.  **Reproducibility:** Identical code, data and configuration should
    produce reproducible results within the defined implementation.
4.  **Explicit contracts:** Document function inputs, outputs,
    exceptions and side effects.
5.  **No hidden dependencies:** The core model must work without
    scikit-learn or NumPy.
6.  **Artifact traceability:** A registered model should be traceable to
    its training data, configuration and source-code version.
7.  **Safe promotion:** A candidate must pass defined validation rules
    before becoming production.
8.  **Rollback readiness:** Preserve the previous production version and
    its metadata.
9.  **Operational honesty:** Distinguish local simulations and unit
    tests from actual infrastructure execution.
10. **Auditability:** Record important training, registration,
    promotion, deployment and rollback events.

## 11. Definition of completion

The capstone is complete when:

-   The pure Python logistic regression model trains and predicts
    successfully.
-   Input validation and automated tests pass.
-   Model parameters can be serialized and restored.
-   Git tracks source code and configuration history.
-   DVC can reproduce the selected dataset version in the configured
    environment.
-   Experiment metadata and metrics are recorded.
-   Model versions can be registered and retrieved.
-   Candidate models are evaluated against a production champion.
-   Promotion and rejection decisions are traceable.
-   Kubeflow pipeline definitions represent the intended workflow and
    have been executed in a configured environment.
-   Monitoring and retraining rules work on test scenarios.
-   A previous model can be restored through the rollback mechanism.

## 12. Scope and environment strategy

Build the project in two layers.

### Layer A --- Coding-assessment friendly core

-   Pure Python model implementation.
-   Data validation and preprocessing.
-   Metrics and model comparison.
-   Experiment metadata structures.
-   Lightweight model registry.
-   Promotion, monitoring and rollback logic.
-   Unit and integration tests.

### Layer B --- Real MLOps integrations

-   Git repository and release workflow.
-   DVC dataset and artifact tracking.
-   Kubeflow Pipelines definitions and execution.
-   Optional integration with MLflow Model Registry or another registry.
-   Deployment and monitoring integration.

This layered approach keeps the Python exercises portable while allowing
the project to grow into a practical MLOps platform.

------------------------------------------------------------------------

**Project outcome:** A reproducible and testable customer-churn ML
lifecycle, progressing from a coding-assessment-friendly implementation
to an orchestrated MLOps workflow with data versioning, model
governance, promotion, monitoring and rollback.
