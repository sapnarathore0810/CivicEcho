<div align="center">

<img src="docs/assets/banners/civicecho-banner.svg" width="100%" alt="CivicEcho — Smarter Insights. Better Cities." />

# CivicEcho

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&pause=1400&color=2563EB&center=true&vCenter=true&width=760&lines=AI-Powered+Civic+Intelligence;Predicting+Complaint+Resolution;Understanding+Delay+Risk;Discovering+Recurring+Civic+Issues;Explainable+Machine+Learning" width="760" alt="CivicEcho animated typing headline" />

<sub>Static fallback:</sub><br />
<img src="docs/assets/banners/civicecho-typing.svg" width="760" alt="AI-Powered Civic Intelligence" />

**AI-powered public complaint duration, delay-risk, and reported-recurrence intelligence using real NYC 311 data.**

[Project Overview](#project-overview) · [Screenshots](#website-screenshots) · [Models](#model-performance) · [Architecture](#system-architecture) · [Installation](#installation-and-local-execution) · [API](#api-endpoints)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?logo=tailwindcss&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Recharts](https://img.shields.io/badge/Recharts-FF6384)
![Leaflet](https://img.shields.io/badge/Leaflet-199900?logo=leaflet&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-7C3AED)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?logo=pytest&logoColor=white)

</div>

<div align="center">

| 70,333 | 3 | 2 | 32 |
|---:|---:|---:|---:|
| NYC 311 records | primary prediction systems | supported complaint categories | passing Python tests |

</div>

## Project overview

CivicEcho is a reproducible supervised-learning project built around a bounded NYC 311 historical extract. It combines resolution-duration regression, project-defined delay classification, and reported-recurrence classification with a React/FastAPI application.

**Reported recurrence** means a similar report was submitted again. It does **not** prove that the original condition persisted or was unresolved.

## Live project demonstration

<div align="center">
<img src="docs/assets/demo/civicecho-demo.gif" width="100%" alt="CivicEcho website demonstration" />
</div>

This demonstration uses sequential screenshots of the running local application; it is not a simulated interface.

## Table of contents

- [Problem statement](#problem-statement)
- [Key features](#key-features)
- [Website screenshots](#website-screenshots)
- [Dataset overview](#dataset-overview)
- [Machine Learning implementation](#machine-learning-implementation)
- [Model performance](#model-performance)
- [Explainable AI](#explainable-ai)
- [System architecture](#system-architecture)
- [Machine Learning workflow](#machine-learning-workflow)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Installation and local execution](#installation-and-local-execution)
- [API endpoints](#api-endpoints)
- [Testing and verification](#testing-and-verification)
- [Responsible AI and limitations](#responsible-ai-and-limitations)
- [Development roadmap](#development-roadmap)
- [Future improvements](#future-improvements)
- [Developer](#developer)
- [Acknowledgments and data source](#acknowledgments-and-data-source)

## Problem statement

NYC 311 records contain high-volume public-service events with varied closure durations and reporting patterns. CivicEcho explores submission-time indicators for expected resolution duration, delay risk, and repeated reporting while making temporal leakage, label availability, uncertainty, and model limitations explicit.

## Key features

- Frozen-model complaint prediction through FastAPI.
- Resolution duration, interval, delay-risk, recurrence-risk and local explanation outputs.
- Historical aggregate City Analytics, filters and privacy-conscious geographic cells.
- Interactive Model Performance and Prediction Insights views.
- Strictly past-only historical feature lookup.
- Historical replay/demonstration context for requests outside the feature-history period.
- Light, responsive civic technology interface.

## Website screenshots

### Home

<img src="docs/assets/screenshots/home-full.png" width="100%" alt="CivicEcho full home page" />

### Complaint Prediction

<table>
<tr>
<td width="50%"><img src="docs/assets/screenshots/prediction-form.png" alt="Complaint Prediction form" /></td>
<td width="50%"><img src="docs/assets/screenshots/prediction-results.png" alt="Successful prediction results" /></td>
</tr>
<tr>
<td align="center">Complaint prediction form</td>
<td align="center">Actual model-backed prediction results</td>
</tr>
</table>

### City Analytics

<table>
<tr>
<td width="50%"><img src="docs/assets/screenshots/city-analytics.png" alt="City Analytics dashboard" /></td>
<td width="50%"><img src="docs/assets/screenshots/geographic-map.png" alt="Geographic complaint map" /></td>
</tr>
<tr>
<td align="center">Historical aggregate dashboard</td>
<td align="center">Privacy-conscious geographic aggregate map</td>
</tr>
</table>

### Model Performance and Insights

<table>
<tr>
<td width="50%"><img src="docs/assets/screenshots/model-performance.png" alt="Model Performance dashboard" /></td>
<td width="50%"><img src="docs/assets/screenshots/prediction-insights.png" alt="Prediction Insights" /></td>
</tr>
<tr>
<td align="center">Model performance</td>
<td align="center">Feature importance and explanations</td>
</tr>
</table>

### About

<img src="docs/assets/screenshots/about.png" width="100%" alt="CivicEcho About page" />

### Mobile

<div align="center">
<img src="docs/assets/screenshots/mobile.png" width="390" alt="CivicEcho mobile layout" />
</div>

## Dataset overview

The Stage 1 source is [NYC 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9), dataset `erm2-nwe9`.

- 70,333 downloaded records.
- 2023-01-01 through 2023-09-30 snapshot.
- 15-column source subset.
- Supported categories: `WATER SYSTEM` and `STREET LIGHT CONDITION`.
- All five boroughs represented in the sample.
- 66,307 records have valid nonnegative resolution durations.
- 23,741 recurrence positives, 34,775 negatives and 11,817 unknown recurrence labels are reported in the Stage 1 snapshot.

The project uses label-availability purging for closure-derived targets and a recurrence 30-day post-closure horizon.

## Machine Learning implementation

<details>
<summary>Implemented concepts and algorithms</summary>

**Foundation:** NYC Open Data collection, cleaning, missing-value handling, EDA, submission-time/strict-past feature engineering, preprocessing and chronological splitting.

**Regression:** dummy baselines, simple/multiple linear regression, NumPy gradient-descent implementations, SGD, polynomial regression, Ridge, Lasso, Elastic Net, KNN, decision trees and SVR; log1p target experiments were included.

**Classification:** dummy baselines, logistic regression, NumPy gradient descent, KNN, Gaussian/Bernoulli/Multinomial Naive Bayes, decision trees, linear/kernel SVM, SGD and multiclass experiments.

**Optimization:** Stage 4 chronological purged folds, feature-selection experiments, hyperparameter searches, imbalance comparisons, calibration and frozen final model selection.

**Uncertainty and explainability:** conformal duration intervals, SHAP artifacts, permutation/native importance and local reference-replacement explanations.

The implementation audit should be the source of truth for each notebook and module; the README does not claim every Stage 2/3 experiment is a deployed Stage 4 model.

</details>

## Model performance

### Frozen final test

| Target | Model/frozen result | Baseline/comparison | Limitation |
|---|---|---|---|
| Resolution duration | MAE 503.895 h; RMSE 2287.913 h; R² -0.0474 | Global median MAE 509.726 h; category/borough median MAE 508.464 h | Temporal shift and long-tail behavior dominate |
| Delay | AP 0.8280; F1 0.7955; recall 0.9150; ROC-AUC 0.7430 | Dummy-prior AP 0.6451 | AP is ranking performance, not accuracy |
| Recurrence | AP 0.5163; F1 0.4144; recall 0.3420; ROC-AUC 0.5499 | Dummy-prior AP 0.4821 | Modest improvement; repeated-report proxy |

The 80% and 90% nominal interval test coverage was 61.06% and 72.12%, respectively. The intervals are not guarantees.

<details>
<summary>Selected Stage 4 development and validation results</summary>

- Resolution: `SGDRegressor-enhanced`, Huber loss, alpha `0.0001`; development validation MAE 42.689 h, RMSE 94.916 h.
- Delay: depth-15 entropy Decision Tree, minimum leaf 100; purged-CV AP 0.7574 ± 0.0078, development validation AP 0.6597; isotonic calibration; frozen threshold `0.26`.
- Recurrence: balanced logistic regression, C `0.1`; sigmoid calibration; frozen threshold `0.39`.
- Delay cutoff used by the project is approximately 6.4833 hours, derived on eligible training data; it is not an official service deadline.

Stage 2, Stage 3, cross-validation and outer-validation results are not identical to final test results and should be read in their respective stages.

</details>

## Explainable AI

Saved Stage 4 artifacts include SHAP mean-absolute summaries, permutation/native importance and local LIME outputs. The website also exposes model-specific one-feature reference-replacement sensitivity. Reference replacement is not additive SHAP or a causal statement.

## System architecture

```mermaid
flowchart LR
  A[React frontend] --> B[FastAPI backend]
  B --> C[Input validation]
  C --> D[Feature engineering]
  D --> E[Trained ML pipelines]
  E --> F[Predictions and explanations]
  F --> G[User interface]
  H[Saved JSON artifacts] --> B
```

## Machine Learning workflow

```mermaid
flowchart LR
  A[NYC Open Data API] --> B[Data collection]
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

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | React, Vite, TypeScript, Tailwind CSS, React Router, Recharts, React Leaflet, Framer Motion, Lucide |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| ML | Pandas, NumPy, scikit-learn, Joblib, SHAP, LIME |
| Quality | Pytest, Vite build, Oxlint |

## Repository structure

```text
app/
  backend/
  frontend/
docs/
  assets/
    banners/
    screenshots/
    demo/
models/
notebooks/
reports/
src/
tests/
```

Large datasets and serialized model artifacts are intentionally not all tracked. Preserve or reproduce them locally as described below.

## Installation and local execution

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

### Dataset and Stage 1

Inspect `src/build_stage1.py` and related notebooks before running. A normal Stage 1 entry point is:

```powershell
.\.venv\Scripts\python.exe -m src.build_stage1
```

### Frontend

```powershell
cd app\frontend
npm install
npm run dev
```

### Backend

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

- Website: `http://localhost:5173`
- Swagger: `http://127.0.0.1:8000/docs`

The frontend development server proxies `/api` requests to port 8000.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd app\frontend
npm run lint
npm run build
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service health |
| GET | `/api/schema` | Input/schema artifact |
| POST | `/api/predict` | Frozen-model predictions |
| GET | `/api/analytics` | Historical aggregate artifacts |
| GET | `/api/models` | Model and evaluation artifacts |
| GET | `/api/insights` | Explanation artifacts |

## Testing and verification

- Existing repository Python test run: **32 passed**.
- FastAPI health/analytics/models/insights/prediction smoke checks used in Stage 5.2: 200 responses.
- Frontend lint: passed.
- Frontend production build: passed.
- Browser checks: City Analytics remained mounted for 30 seconds and no document-level horizontal overflow was observed in the recorded viewport pass.

## Responsible AI and limitations

- The 2023 snapshot is not validated for current service patterns.
- Temporal shift materially affected regression test performance and interval coverage.
- Recurrence is a repeated-report proxy, not physical remediation evidence.
- Only Water System and Street Light Condition are supported and validated for the project.
- Small temporal folds, especially recurrence, may be unstable.
- Coordinates are approximate/privacy-rounded in public aggregates.
- Outputs should not replace official NYC 311 channels or guide individual service decisions.

## Development roadmap

1. Foundation and data preparation — implemented.
2. Regression — implemented.
3. Classification — implemented.
4. Optimization and explainability — implemented.
5. Application and deployment preparation — implemented locally.

## Future improvements

- Add confirmed frontend-ready ROC, precision-recall and calibration visualizations.
- Improve temporal robustness and interval coverage.
- Extend supported categories only after separate validation.
- Add deployment automation and environment configuration.
- Improve route-level code splitting and component organization.

## Developer

**Sapna Rathore**  
Artificial Intelligence and Data Science undergraduate.

- [GitHub profile](https://github.com/sapnarathore0810)
- [CivicEcho repository](https://github.com/sapnarathore0810/CivicEcho)

## Acknowledgments and data source

Data source: [NYC 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9), NYC Open Data dataset `erm2-nwe9`.

No deployment URL is claimed. No credentials or personal information are embedded in the README assets.
