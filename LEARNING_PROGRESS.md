# Learning progress

Learning concepts remain **not confirmed understood** until the student personally confirms them.

## Development stages

1. Foundation and data preparation — implemented and executed; student review pending
2. Regression — implemented and executed; student review pending
3. Classification — implemented and executed; student review pending
4. Optimization and explainability — pending
5. Application and deployment preparation — pending

## Stage 1 data snapshot

- Official source: NYC Open Data 311 Service Requests from 2020 to Present, `erm2-nwe9`
- Downloaded sample: 70,333 rows, 15 returned columns, timestamps from 2023-01-01 00:02 UTC to 2023-09-30 23:59 UTC
- Scope: Water System and Street Light Condition across all boroughs
- Valid duration targets: 66,307
- Delay threshold: 6.4833 hours, the eligible training median, project-defined
- Recurrence targets: 23,741 positive, 34,775 negative, 11,817 unknown

## Stage 1 audit correction made during Stage 2

The audit found 1,914 duration training labels with closure after the validation creation boundary and 1,384 validation labels with closure after the test creation boundary. The shared chronological splitter now purges closure-derived labels until closure was observable at the next partition cutoff. Stage 3 then found that the previous 8.3167-hour delay cutoff was computed before the training closure purge. It was recalculated from the final eligible duration training partition as 6.4833 hours and all delay labels and partitions were regenerated. Recurrence definitions and matching logic did not change.

- Resolution and delay partitions: train 37,870, validation 11,877, test 13,262
- Recurrence partitions: train 28,547, validation 3,364, test 11,704, with closure plus 30 days required by the next boundary
- Stage 2 training and audit code reads training and validation only. It does not load or score the final test partition.

## Stage 2 regression results

- 55 model configurations across 10 experiment families
- Primary comparison metric: validation MAE in hours
- Median baseline: 44.194 hours validation MAE, 98.221 hours validation RMSE, R-squared -0.185
- Log1p linear regression: 44.201 hours validation MAE, 95.002 hours validation RMSE, R-squared -0.109
- RBF SVR: 44.311 hours validation MAE, 95.242 hours validation RMSE, R-squared -0.114; trained on 2,000 training records
- No fitted regressor beat the median baseline on validation MAE. No production model is selected.
- Regressors and transformations report raw negative prediction counts. A clipped nonnegative MAE is also recorded for comparison.
- MAPE excludes actual durations under one hour. RMSLE is computed with predictions clipped to nonnegative values.
- All comparison records, subgroup metrics, and visualizations are based on validation data. The final test partition is not evaluated.
- 20 serialized model artifacts and model metadata were generated under `models/regression/`
- Machine-readable results are in `reports/regression/regression_comparison.csv`, `regression_comparison.json`, `regression_summary.json`, and `subgroup_evaluation.csv`
- 31 figures were generated under `reports/figures/regression/`

## Regression experiment families

- Mean and median DummyRegressor baselines
- NumPy least-squares simple regression and Scikit-learn simple and multiple LinearRegression
- NumPy batch, stochastic, and mini-batch gradient descent; Scikit-learn SGDRegressor
- Polynomial degrees 1, 2, and 3 with numeric-only expansion
- Ridge, Lasso, and Elastic Net configurations
- KNN with Euclidean/Manhattan distance, uniform/distance weights, and k values 5, 15, and 31
- Single DecisionTreeRegressor configurations with depth limits
- Linear, polynomial, and RBF SVR using 2,000-row training-only subsets
- Raw versus log1p-transformed target regression with expm1 inversion

## Verification

- Python 3.10.11 and project libraries verified in `.venv`
- Stage 1 audit passed, including feature/target row counts, split order, label availability, and absence of missing transformed inputs
- Notebooks 06 through 14 executed in order. No notebook cells ended with an error.
- All Stage 1 and Stage 2 tests passed before Stage 3: **18 passed**
- Model serialization, loading, finite predictions, and repeatability were checked
- No regression test partition metrics were computed

## Notebook order

1. `01_dataset_understanding.ipynb`
2. `02_data_cleaning.ipynb`
3. `03_exploratory_data_analysis.ipynb`
4. `04_feature_engineering.ipynb`
5. `05_data_preprocessing.ipynb`
6. `06_regression_fundamentals_and_baseline.ipynb`
7. `07_linear_and_multiple_regression.ipynb`
8. `08_gradient_descent.ipynb`
9. `09_polynomial_regression.ipynb`
10. `10_regularized_regression.ipynb`
11. `11_knn_regression.ipynb`
12. `12_decision_tree_regression.ipynb`
13. `13_support_vector_regression.ipynb`
14. `14_regression_metrics_and_comparison.ipynb`

## Stage 3 classification experiments

- Eligibility audit passed without loading final test partitions. Delay splits: 37,870 training (18,942 class 0; 18,928 class 1) and 11,877 validation (6,180 class 0; 5,697 class 1). Recurrence splits: 28,547 training (17,741 class 0; 10,806 class 1) and 3,364 validation (2,329 class 0; 1,035 class 1). Unknown recurrence rows remain excluded.
- Implemented and executed binary baselines, logistic regression (L1/L2 and NumPy GD), KNN, compatible Gaussian/Bernoulli/MultinomialNB, decision trees, LinearSVC and subset kernel SVC, SGD, imbalance comparisons, and training-derived duration-tertile multiclass experiments.
- Each binary target has 49 tested configurations. The best delay validation model is a depth-10 Gini tree (average precision 0.6773, F1 0.5873, balanced accuracy 0.6380); its dummy baseline average precision is 0.4797. The best recurrence validation model is MultinomialNB (average precision 0.5547, F1 0.5037, balanced accuracy 0.6494); its dummy baseline average precision is 0.3077.
- Five multiclass configurations were evaluated. KNN with k=15 had the leading macro F1 of 0.4427. Training-only duration tertile boundaries are 0.5833 and 23.8 hours.
- Training-only logistic imbalance comparisons had small effects. For recurrence, random undersampling reached AP 0.5441 and balanced accuracy 0.6398 versus original-distribution AP 0.5427 and balanced accuracy 0.6209. For delay, all four strategies had AP near 0.588; random oversampling was not a material improvement over the original distribution.
- Validation threshold tables use the five values 0.20, 0.35, 0.50, 0.65, and 0.80. They are exploratory and do not select a final threshold. Nineteen category, borough, and month subgroup rows met the minimum subgroup size of 10.
- **39** light-theme classification figures were generated. All **41** serialized binary and multiclass artifacts were smoke-tested on validation inputs with valid predictions and probability checks where available.
- Threshold comparisons use validation probabilities and are exploratory. Subgroup results use validation rows. No production model or threshold is selected; no final test metrics are produced.
- Notebooks 15 through 24 are the Stage 3 execution sequence. Reports, metadata, models, and figures are generated under the classification artifact folders and ignored by Git.
- All tests pass: **25 passed**. All ten notebooks, 15 through 24, executed without cell errors. Model comparison results and full score tables are machine-readable under `reports/classification/`. Learning concepts remain unconfirmed until the student says otherwise.

## Stage 4 implementation status

- Implemented and executed advanced as-of features, custom label-availability purging, training-only feature selection, regression/classification searches, imbalance comparisons, calibration, thresholds, conformal intervals, explainability, model freezing, inference, and aggregate artifacts.
- The selected duration model improved validation MAE to 42.689 hours versus 44.194 for the global median; final test MAE was 503.895 hours, demonstrating a large temporal/target-tail shift. Test interval coverage was 61.06% for nominal 80% and 72.12% for nominal 90%.
- Frozen delay and recurrence test average precision was 0.8280 and 0.5163 versus prior-dummy baselines of 0.6451 and 0.4821. Recurrence's first purged temporal fold retained only 96 training rows, so its CV model ranking is unstable.
- The final test was evaluated once after the frozen manifest. No model selection or threshold changes occurred after test results were observed. Stage 5 is not started.
- Full suite: **32 passed**. All notebooks 25–35 executed. Stage 4 reports and limitations are in `reports/final/` and `docs/stage4_model_card.md`.
- Concepts are not marked understood. Mark them understood only after Sapna confirms.

After you review a concept, tell me if you understand it. Nothing above is marked understood until you confirm it.
