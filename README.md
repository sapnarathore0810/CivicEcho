# CivicEcho

CivicEcho is a supervised-learning project using official NYC 311 service requests to study resolution duration, delay, and reported recurrence. Recurrence means a similar report was submitted again. It does not prove the original issue remained unresolved.

## Current status

Stage 1 data preparation, Stage 2 regression experiments, and Stage 3 classification experiments are implemented and executed. Validation is the latest partition used for model comparisons; the final test partition has not been loaded or scored. No production model has been selected.

The source is [NYC 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9), API dataset `erm2-nwe9`. NYC documents 44 available columns. CivicEcho downloaded a 15-column subset with **70,333 rows** from January 1 through September 30, 2023, selecting Water System and Street Light Condition reports across all five boroughs. See `data/processed/stage1_summary.json` for snapshot details.

### Stage 1 targets

- 66,307 records have valid nonnegative resolution durations in hours.
- Delay uses a 6.4833-hour eligible-training median as a project-defined threshold, not an official service deadline. The Stage 3 audit corrected an earlier 8.3167-hour cutoff that was derived before the closure-availability purge.
- Recurrence labels include 23,741 positives, 34,775 negatives, and 11,817 unknowns.
- Closure-derived train labels are purged unless closed by the next partition boundary. This audit correction changed resolution and delay split sizes to 37,870 / 11,877 / 13,262. Recurrence splits remain 28,547 / 3,364 / 11,704 and require closure plus 30 days before the next boundary.

### Stage 2 regression snapshot

The experiment suite evaluated **55 configurations** across dummy baselines, simple and multiple linear regression, NumPy gradient descent, SGDRegressor, polynomial regression, Ridge, Lasso, Elastic Net, KNN, decision trees, SVR, and a log1p target transform. The strongest validation MAE was the **median DummyRegressor at 44.194 hours**. Log1p linear regression had 44.201 hours, and RBF SVR had 44.311 hours using a 2,000-row training subset. No fitted model improved on the median baseline under the primary metric. R-squared values were mostly negative. These validation results are not a final production selection.

MAPE excludes validation observations below one hour to limit small-denominator distortion. Raw predictions remain in the comparison, with a separate nonnegative-clipped MAE for reference. Training and prediction times are local estimator timings and do not include input preprocessing.

Artifacts include 20 serialized regression models, comparison tables, subgroup errors, metadata, and 31 regression figures. Results are stored locally under `models/regression/`, `reports/regression/`, and `reports/figures/regression/` and are ignored by Git.

### Stage 3 classification snapshot

Delay and recurrence are evaluated independently using training and validation only. Unknown recurrence labels remain excluded. The corrected delay threshold is derived from the final eligible duration-training partition. Current validation partitions contain 37,870 delay training rows / 11,877 validation rows and 28,547 recurrence training rows / 3,364 validation rows. Validation positive prevalence is 47.97% for delay and 30.77% for recurrence.

Implemented families include three dummy baselines, L1/L2 logistic regression, NumPy batch gradient descent, KNN, Gaussian/Bernoulli/Multinomial Naive Bayes on compatible representations, single decision trees, linear and kernel SVM, SGD, training-only class weighting/resampling, and separate duration-tertile multiclass experiments. Each binary comparison contains 49 configurations; the multiclass comparison contains five. The leading validation average precision is 0.6773 for a depth-10 Gini tree on delay and 0.5547 for MultinomialNB on recurrence. Dummy baselines are at the respective validation prevalence (0.4797 and 0.3077). The top multiclass macro F1 is 0.4427 for distance-weighted KNN with k=15. Comparisons, validation scores, subgroup tables, thresholds, metadata, and light-theme figures are written under `reports/classification/` and `reports/figures/classification/`; experimental pipelines are under `models/classification/`. No final model or decision threshold is selected.

## Project objectives and planned features

Learn from a reproducible real-data workflow, prepare leakage-aware regression and classification targets, compare models, and later provide explanations and an interactive website. Future predictions should include resolution duration, delay risk, reported recurrence, reliability, and explanatory factors.

## Future website architecture

The final application is planned with React and Vite, Tailwind CSS, FastAPI, Python/scikit-learn, and Plotly or Recharts. It will use responsive light-theme layouts with off-white backgrounds, pastel blue/lavender/mint accents, white rounded cards, subtle shadows, Inter or Poppins typography, and restrained animation. Planned pages are Home, Complaint Prediction, City Analytics, Model Performance, Prediction Insights, and About. This application work is reserved for Stage 5.

## Reproduction

Use the existing `.venv` interpreter:

```powershell
.\.venv\Scripts\python.exe -m src.build_stage1
.\.venv\Scripts\python.exe -m src.train_regression --families baseline simple linear gradient polynomial regularized knn tree svr target_transform --finalize
.\.venv\Scripts\python.exe -m src.train_classification --audit --families baseline logistic knn naive_bayes tree svm sgd imbalance --multiclass --finalize
.\.venv\Scripts\python.exe -m pytest -q
```

Stage 2 notebooks 06 through 14 and Stage 3 notebooks 15 through 24 contain the executed experiments. Run notebooks in numerical order. Notebook 24 writes the consolidated classification comparison and subgroup results. The Stage 1 notebooks remain 01 through 05.

The verified environment uses Python 3.10.11. To recreate it if needed:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data and model limitations

The dataset covers requests directed to city agencies and its contents can change. This sample is category-filtered and cannot represent all NYC requests or other cities. Coordinates can be missing or approximate. Agency closure is not proof of physical remediation. The duration distribution is strongly right-skewed and includes genuine long-duration cases. Several regression approaches produce negative raw predictions. The comparison reports these before optional nonnegative clipping. Kernel SVR uses a reproducible subset because of its computational cost.

The existing `LICENSE` and Git remote are preserved. Changes are not committed or pushed automatically.
