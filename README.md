# CivicEcho

### Smarter Insights. Better Cities.

CivicEcho is an AI-powered civic intelligence platform built with real NYC 311 service-request data. It explores resolution duration, delay risk and reported recurrence through trained machine learning systems and an interactive full-stack web application.

---

## Technology badges

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
  <img alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="SHAP" src="https://img.shields.io/badge/SHAP-Explainability-7C3AED">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white">
</p>

<p>
  <img alt="React" src="https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB">
  <img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white">
  <img alt="Vite" src="https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white">
  <img alt="Tailwind CSS" src="https://img.shields.io/badge/Tailwind_CSS-38B2AC?logo=tailwindcss&logoColor=white">
  <img alt="Recharts" src="https://img.shields.io/badge/Recharts-FF6384">
  <img alt="Leaflet" src="https://img.shields.io/badge/Leaflet-199900?logo=leaflet&logoColor=white">
</p>

<p>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Pytest" src="https://img.shields.io/badge/Pytest-0A9EDC?logo=pytest&logoColor=white">
</p>

---

## Project overview

CivicEcho combines a leakage-aware machine-learning workflow with a responsive React, FastAPI and scikit-learn application.

| Snapshot | Value |
|---|---:|
| Historical NYC 311 records | 70,333 |
| Primary prediction systems | 3 |
| Supported complaint categories | 2 |
| Python tests | 32 passing |

> **Recurrence** means another similar report was submitted. It is not evidence that the original condition persisted or was unresolved.

---

## Key features

- 🔮 Frozen-model predictions for resolution duration, delay risk and reported recurrence
- 📈 Historical City Analytics with filters and privacy-conscious geographic aggregates
- 🧭 Strictly past-only historical feature processing
- 🧪 Model Performance views for validation and final-test results
- 💡 Prediction Insights with global importance and local reference-replacement explanations
- 🗺️ Interactive aggregate map and responsive dashboards
- 🎯 Clear uncertainty, calibration and decision-threshold context

---

## Website showcase

### 🏠 Homepage

The CivicEcho landing page introduces the project, prediction capabilities and responsible historical-use context.

<div align="center">
  <img src="docs/assets/screenshots/homepage.png" alt="CivicEcho homepage" width="100%">
</div>

### 📝 Complaint prediction

The prediction workspace supports complaint and location inputs and presents model-backed estimates and uncertainty.

<div align="center">
  <img src="docs/assets/screenshots/complaint-prediction.png" alt="CivicEcho complaint prediction" width="100%">
</div>

### 📊 City analytics

Historical aggregate trends and geographic patterns provide a city-level view of the 2023 sample.

<div align="center">
  <img src="docs/assets/screenshots/city-analytics.png" alt="CivicEcho city analytics" width="100%">
</div>

### 🤖 Model performance

Model performance presents validation, test and baseline context for the project's trained systems.

<div align="center">
  <img src="docs/assets/screenshots/model-performance.png" alt="CivicEcho model performance" width="100%">
</div>

### 💡 Prediction insights

Prediction Insights surfaces global feature importance and model-specific explanation context.

<div align="center">
  <img src="docs/assets/screenshots/prediction-insights.png" alt="CivicEcho prediction insights" width="100%">
</div>

---

## Dataset overview

Source: [NYC 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9), NYC Open Data dataset `erm2-nwe9`.

| Item | Detail |
|---|---|
| Snapshot | 70,333 records |
| Coverage | January 1–September 30, 2023 |
| Source subset | 15 columns |
| Supported categories | Water System; Street Light Condition |
| Geography | All five NYC boroughs in the source sample |
| Valid nonnegative duration targets | 66,307 |

The Stage 1 snapshot contains 23,741 recurrence positives, 34,775 negatives and 11,817 unknown recurrence labels. Closure-derived targets use label-availability purging, while recurrence additionally requires the 30-day post-closure observation horizon.

---

## Machine Learning implementation

### Data preparation

- API and bounded dataset collection
- Cleaning and missing-value handling
- Exploratory data analysis
- Submission-time feature engineering
- Chronological splitting and leakage prevention
- Closure-derived label availability purging

### Modeling

| Area | Implemented work |
|---|---|
| Regression | Dummy baselines, linear and NumPy gradient-descent models, polynomial/regularized models, KNN, trees, SVR and log1p target experiments |
| Classification | Dummy baselines, logistic regression, KNN, compatible Naive Bayes variants, decision trees, SVM, SGD and multiclass experiments |
| Optimization | Purged temporal validation, hyperparameter and feature-selection searches, imbalance comparisons and probability calibration |
| Explainability | SHAP artifacts, permutation/native importance, LIME/local explanations and reference-replacement sensitivity |

Model artifacts are serialized with Joblib. SHAP and reference replacement are reported separately to avoid presenting sensitivity values as additive SHAP contributions or causal effects.

---

## Model performance

### Frozen final test

| Target | Final test result | Baseline/comparison |
|---|---|---|
| Resolution duration | MAE **503.895 h**; RMSE **2,287.913 h**; R² **-0.0474** | Global median MAE 509.726 h; category/borough median MAE 508.464 h |
| Delay | AP **0.8280**; F1 **0.7955**; recall **0.9150**; ROC-AUC **0.7430** | Dummy-prior AP 0.6451 |
| Recurrence | AP **0.5163**; F1 **0.4144**; recall **0.3420**; ROC-AUC **0.5499** | Dummy-prior AP 0.4821 |

Average precision is a ranking metric, not accuracy.

### Selected development models

| Target | Selection | Development result |
|---|---|---|
| Resolution duration | `SGDRegressor-enhanced`, Huber loss, alpha `0.0001` | Validation MAE 42.689 h; RMSE 94.916 h |
| Delay | Depth-15 entropy decision tree, min leaf 100; isotonic calibration | Purged-CV AP 0.7574 ± 0.0078; validation AP 0.6597 |
| Recurrence | Balanced logistic regression, C `0.1`; sigmoid calibration | Frozen threshold 0.39 |

The project delay cutoff is approximately **6.4833 hours**, derived from eligible training data. It is not an official NYC service deadline.

Nominal 80% and 90% prediction intervals achieved 61.06% and 72.12% test coverage, respectively. These intervals are historical diagnostics, not guarantees.

<details>
<summary>Additional validation context</summary>

- Stage 2, Stage 3, cross-validation and development-validation metrics are separate from final-test metrics.
- The final regression test MAE and RMSE remain poor despite a small improvement over the global median baseline.
- Temporal distribution shift and long-tail durations materially affected regression and interval performance.
- Recurrence temporal-fold ranking was unstable, particularly because the first recurrence fold retained only 96 training rows after purging.
- No final model or threshold was changed after the frozen one-time test evaluation.

</details>

---

## Explainable AI

Saved artifacts include SHAP summaries, permutation/native importance and local LIME outputs. CivicEcho presents model-specific reference-replacement sensitivity separately.

- SHAP values describe saved model explanations and are not treated as additive local prediction guarantees.
- Reference replacement indicates sensitivity to replacing one input with a training/reference value.
- Neither method establishes causation.
- Recurrence explanations describe a repeated-report proxy, not physical persistence or unresolved conditions.

---

## System architecture

```mermaid
flowchart LR
    A[React frontend] --> B[FastAPI backend]
    B --> C[Input validation]
    C --> D[Feature engineering]
    D --> E[Trained ML pipelines]
    E --> F[Predictions and explanations]
    F --> G[Web interface]
    H[Saved JSON artifacts] --> B
```

---

## ML workflow

```mermaid
flowchart LR
    A[NYC Open Data] --> B[Data collection]
    B --> C[Cleaning]
    C --> D[EDA]
    D --> E[Feature engineering]
    E --> F[Chronological splitting]
    F --> G[Regression and classification]
    G --> H[Optimization]
    H --> I[Final evaluation]
    I --> J[Explainability]
    J --> K[Website integration]
```

---

## Repository structure

```text
app/
  backend/
  frontend/
docs/
models/
notebooks/
reports/
src/
tests/
```

Large datasets and serialized model artifacts may remain local and Git-excluded.

---

## Installation and execution

### Clone

```powershell
git clone https://github.com/sapnarathore0810/CivicEcho.git
cd CivicEcho
```

### Python environment

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The verified project environment uses Python 3.10.11.

### Stage 1 data

Inspect `src/build_stage1.py` and the Stage 1 notebooks before reproducing data:

```powershell
.\.venv\Scripts\python.exe -m src.build_stage1
```

### Backend

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Swagger: `http://127.0.0.1:8000/docs`

### Frontend

```powershell
cd app\frontend
npm install
npm run dev
```

Local frontend: `http://localhost:5173`

The Vite development server proxies `/api` requests to port 8000.

---

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service health |
| GET | `/api/schema` | Input/schema artifact |
| POST | `/api/predict` | Frozen-model prediction |
| GET | `/api/analytics` | Historical aggregate artifacts |
| GET | `/api/models` | Model and evaluation artifacts |
| GET | `/api/insights` | Explanation artifacts |

---

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q

cd app\frontend
npm run lint
npm run build
```

- Python tests: **32 passed**
- Frontend lint: passed
- Frontend production build: passed
- FastAPI health, analytics, models, insights and prediction smoke checks: 200 responses
- Document-level horizontal overflow: no issue observed in recorded responsive viewport checks

---

## Responsible AI and limitations

- The 2023 extract is not validated for current NYC service patterns.
- Temporal shift and long-tail durations affected test performance and interval coverage.
- Recurrence is a repeated-report proxy, not proof of persistence or unresolved conditions.
- Predictions are supported only for the two trained complaint categories.
- Coordinates can be missing or approximate; public geography is aggregate and privacy-rounded.
- Historical and calibrated outputs should not replace official NYC 311 channels or guide individual service decisions.
- Small recurrence temporal folds may be unstable.

---

## Future improvements

- Confirm and expose additional frontend-ready ROC, precision-recall and calibration visualizations
- Improve temporal robustness and prediction interval coverage
- Extend supported categories only after separate validation
- Add deployment automation and environment configuration
- Improve route-level code splitting and component organization

---

## Developer information

**Sapna Rathore**  
Artificial Intelligence and Data Science undergraduate.

- [GitHub profile](https://github.com/sapnarathore0810)
- [CivicEcho repository](https://github.com/sapnarathore0810/CivicEcho)

Data source: [NYC 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9), NYC Open Data dataset `erm2-nwe9`.

## Deployment preparation

Vercel and Render configuration files are included for Stage 6:

- `app/frontend/vercel.json`
- `render.yaml`
- `requirements-production.txt`
- `app/frontend/.env.example`

Set `VITE_API_BASE_URL` on Vercel to the Render API origin. Configure `CIVICECHO_CORS_ORIGINS` on Render with the Vercel origin (comma-separated if needed). No live URL is claimed here.

Deployments should use the minimal `deployment/artifacts/` bundle or a GitHub Release ZIP referenced by `CIVICECHO_ARTIFACT_ARCHIVE_URL`. The archive root must contain `models/` and `reports/`, matching `deployment/artifacts/`.

The deployed archive is currently approximately 10.3 MB. Required public artifacts exclude experimental models and raw datasets.
