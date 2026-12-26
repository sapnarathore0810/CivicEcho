# CivicEcho

## Stage 5 website

The Stage 5 application is available under `app/`. It includes a React/Vite frontend and a FastAPI backend that uses the frozen models and generated Stage 4 artifacts.

### Local startup

Backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd app\frontend
npm install
npm run dev
```

The frontend development server proxies `/api` requests to `http://127.0.0.1:8000`.

The Stage 5.1 fixes improve City Analytics resilience, chart schema handling, map marker limits, page-level error boundaries, loading and retry states, favicon/title/route scroll behavior, and explanation artifact mapping.

### Stage 5.1 verification

- Python ML tests: `32 passed`
- Frontend production build: passed
- Frontend lint: passed with React set-state-in-effect warnings
- Browser verification: City Analytics remained mounted after asynchronous loading and a six-second stability wait; Prediction Insights populated global SHAP mean-absolute-artifact values
- Current remaining concern: the frontend bundle remains above Vite's 500 KB warning threshold

## Stage 5.2

The existing full-stack application was extended in place:

- Premium light-theme home, architecture and project showcase sections were added.
- Complaint prediction includes example/reset controls, supported-category and borough selectors, location presets, numerical intervals and local reference-replacement explanations.
- City Analytics includes source aggregate filters, loading/error/retry states and a privacy-conscious aggregate map.
- Model Performance uses tabs and saved Stage 2/3/4/final-test artifacts instead of a raw manifest as its primary interface.
- Prediction Insights maps global SHAP mean-absolute artifacts and preserves recent local prediction explanations in session storage.
- Heavy analytics charts and maps are lazy-loaded. The production build no longer reports the 500 KB chunk warning.
- Frontend lint passes without set-state-in-effect warnings.

### Stage 5.2 verification performed

- Python: 32 tests passed.
- FastAPI smoke: health, analytics, models, insights and prediction endpoints returned 200.
- Frontend lint: passed.
- Frontend production build: passed.
- Browser: City Analytics remained mounted for 30 seconds, charts and aggregate map rendered, and no document-level horizontal overflow was observed.
- Responsive browser pass: no document-level horizontal overflow at 375, 768, 1024 and 1440 px across all six routes.
- Screenshot: About page captured from the running application.

The full browser matrix and console history should be treated as partial: automated browser tooling was available, but complete console/network evidence for all routes and every interaction was not captured.

CivicEcho is a supervised-learning project using official NYC 311 service requests to study resolution duration, delay, and reported recurrence. Recurrence means a similar report was submitted again. It does not prove the original issue remained unresolved.

## Current status

Stages 1 through 4 are implemented. Stage 4 froze three development-selected model systems and performed the authorized one-time final test evaluation. No Stage 5 server or frontend has been implemented.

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

## Stage 4 optimization and frozen evaluation

The Stage 4 audit preserved the chronological partitions and confirmed target availability, recurrence's complete post-closure 30-day window, strict past-only history, no request IDs in model features, and disjoint partitions. The eligible delay cutoff remains 6.4833 hours and is project-defined, not an official service deadline. The 33 engineered inputs include submission-time categorical/geographic fields, cyclical time features, past 7/14/30-day activity, and earlier observed closure aggregates. History covers only 2023-01-01 through 2023-09-30.

Feature selectors (variance, correlation, F/ANOVA, mutual information, chi-square, L1, and RFE) were fit on a deterministic 5,000-row training-only sample and evaluated on separate validation data. They were experiments; the frozen regression model uses the complete enhanced schema. The selected L1 regression experiment reached validation MAE 42.332 hours. The leading delay selector was correlation filtering at AP 0.6918; the leading recurrence selector was chi-square at AP 0.5950. These do not replace temporal-search candidates.

Three purged rolling-origin folds were used for model searches. Regression fold MAE was 73.24 ± 18.05 hours for enhanced Huber-loss SGD; validation MAE was 42.689 hours (RMSE 94.916). It improved on the global training median (44.194 validation MAE) and category/borough median (43.649). Since fold variation is large, the frozen rule uses the one-standard-error CV shortlist and selects its lowest validation-MAE candidate. The selected parameters are Huber loss and alpha 0.0001. Raw negative predictions were counted (937 in validation); inference clips duration estimates at zero.

Delay selected a depth-15 entropy tree with minimum leaf size 100 (purged-fold AP 0.7574 ± 0.0078, validation AP 0.6597). Recurrence selected balanced logistic regression with C=0.1 (purged-fold AP 0.5597 ± 0.1090, validation AP 0.4221). After the actual 30-day purge, the first recurrence fold retained only 96 training rows. Its three-fold ranking is especially unstable and is a stated limitation. The held-out test was not used to change this selection.

Outer-validation calibration selected isotonic delay probabilities and sigmoid recurrence probabilities. F1 thresholds are 0.26 for delay and 0.39 for recurrence. Validation F1 at those thresholds is 0.6612 and 0.5024. Split-conformal duration radii are 51.96 hours (80%) and 136.93 hours (90%); validation coverage was 80.01% and 90.01%.

The model-selection manifest was frozen before test access (SHA-256 `33c609f26212531abb5c213f49f423991d731b89316c345867d7bb315f77fca9`). Test sizes were 13,262 duration, 13,262 delay, and 11,704 known recurrence rows.

| Target | Frozen test result | Frozen baseline | Interpretation |
| --- | ---: | ---: | --- |
| Duration | MAE 503.895 h; RMSE 2,287.913 h; median AE 19.153 h | Global median MAE 509.726 h; category/borough median 508.464 h | Long-tail and temporal shift dominate mean error; R² is -0.0474. |
| Delay | AP 0.8280; F1 0.7955; balanced accuracy 0.6072 | Prior dummy AP 0.6451 (test prevalence) | Ranking improves on the prevalence baseline; recall is 0.9150. |
| Recurrence | AP 0.5163; F1 0.4144; balanced accuracy 0.5273 | Prior dummy AP 0.4821 (test prevalence) | Improvement over prevalence is modest; recall is 0.3420. |

Duration interval coverage fell to 61.06% (nominal 80%) and 72.12% (nominal 90%) on test. This confirms that coverage did not hold under the observed temporal shift. No model or threshold was changed after this one-time evaluation.

Stage 4 added reusable feature, temporal-validation, selection, optimization, calibration, uncertainty, diagnostics, explainability, freezing, evaluation, inference, and website-artifact modules under `src/`. Final bundles are under ignored `models/final/`. SHAP, LIME, permutation/native importance and partial-dependence outputs are under `reports/final/` and `reports/figures/explainability/`. Nineteen aggregated Stage 5 integration JSON artifacts are under `reports/final/`; geographic cells are rounded to 0.01 degrees and require at least five requests. The aggregation writes no individual identifiers.

All Stage 4 notebooks 25–35 executed in order. The full suite passed: **32 passed**. A real inference smoke request returned predictions in historical-demonstration mode for 2023-10-01; current NYC service performance is unvalidated. Stage 5 remains separate.

## Reproduction

Use the existing `.venv` interpreter:

```powershell
.\.venv\Scripts\python.exe -m src.build_stage1
.\.venv\Scripts\python.exe -m src.train_regression --families baseline simple linear gradient polynomial regularized knn tree svr target_transform --finalize
.\.venv\Scripts\python.exe -m src.train_classification --audit --families baseline logistic knn naive_bayes tree svm sgd imbalance --multiclass --finalize
.\.venv\Scripts\python.exe -m pytest -q
```

Stage 2 notebooks 06 through 14 and Stage 3 notebooks 15 through 24 contain the executed experiments. Run notebooks in numerical order. Notebook 24 writes the consolidated classification comparison and subgroup results. The Stage 1 notebooks remain 01 through 05.

Stage 4 notebooks 25 through 35 contain optimization, diagnostics, calibration, explanation, model freeze, inference smoke and the one-time final test. Notebook 35 has an explicit guard and must not be rerun. Aggregate website artifacts can be regenerated without evaluating the test partition:

```powershell
.\.venv\Scripts\python.exe -c "from src.website_artifacts import build_website_artifacts; print(build_website_artifacts())"
```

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
