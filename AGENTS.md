# CivicEcho project guidance

## Objectives
Build a beginner-friendly, reproducible supervised-learning project using official NYC 311 service request data. Future goals include regression for resolution duration, classification for delay and reported recurrence, explainability and an application. A recurrence is a repeated report and is not proof the original issue was never resolved.

## Roadmap
1. Foundation and data preparation
2. Regression â€” completed implementation, student review pending
3. Classification
4. Optimization and explainability
5. Application and deployment preparation

## Final website requirements for Stage 5
- React with Vite frontend, Tailwind CSS styling, FastAPI backend, and Python/scikit-learn models.
- Interactive charts with Plotly or Recharts.
- Responsive desktop, tablet, and mobile layouts. Light theme only.
- Off-white backgrounds, pastel blue/lavender/mint accents, white rounded cards, subtle shadows, Inter or Poppins typography, and subtle motion.
- Clean navigation and a polished dashboard. Do not use a dark theme or a generic Streamlit dashboard.
- Predictions must come from trained models through backend APIs. Do not hardcode predictions or fabricate statistics.
- Final pages include Home, Complaint Prediction, City Analytics, Model Performance, Prediction Insights, and About.
- Frontend and backend application work belongs to Stage 5. Do not implement it during earlier stages.

## Permanent learning rules
- Implement only the stage explicitly requested and preserve existing useful files, license, and Git remote.
- Explain important code, inputs, outputs, and decisions in beginner-friendly language.
- Use real official data. Never fabricate data, results, or metrics.
- Prevent temporal and preprocessing leakage. Reproducibly seed random demonstrations.
- Do not add ensemble algorithms, deep learning, NLP, generative AI, or paid services.
- Do not commit or push automatically. Do not perform destructive actions without approval.
- Do not download exceptionally large datasets without asking. Keep raw and processed datasets out of Git.
- Do not claim a concept is understood until the student personally confirms it.
- Stop at the current approved stage.

## Stage 1 conventions
Source: NYC Open Data 311 Service Requests from 2020 to Present, dataset `erm2-nwe9`. Use bounded API queries. Input features must be knowable at submission time. Recurrence labels require an observable 30-day post-closure window and must describe repeat reporting rather than causal persistence. Keep testing data separate. An official service-level deadline has not been established for this project, so any delay threshold must be derived on training data and labeled project-defined.

## Regression stage conventions
- Regression experiments use `resolution_hours` and training/validation partitions only. Never load or score the final test partition during Stage 2.
- Closure-derived duration labels must be observable by the next chronological partition boundary. Recurrence labels additionally require the full post-closure 30-day horizon.
- Fit preprocessors on training data only. Retain long valid durations and report negative predictions before any clipping.
- Compare all models with mean and median dummy baselines. Do not declare a production model based on Stage 2 validation results.
- Keep regression artifacts and generated reports out of Git.

## Classification stage conventions
- Use only the delay and known recurrence train/validation files. Never load final test files for classification development or evaluation.
- Derive the project-defined delay threshold from the final eligible duration training partition after chronological label-availability purging. It is not an official service deadline.
- Leave recurrence unknowns unknown and exclude them from supervised fitting. Recurrence is a similar-report proxy, not proof of unresolved conditions.
- Fit imputers, scalers, encoders, duration multiclass boundaries, and any resampling using training data only. Apply fixed boundaries and transformations to validation.
- Compare average precision with positive prevalence, ROC-AUC, F1, balanced accuracy, and dummy baselines. Use probability metrics only for probability outputs; decision scores are ranking values, not probabilities.
- Keep threshold comparisons exploratory. Do not select a production model or threshold during Stage 3.
- Use algorithm-compatible Naive Bayes inputs and training-only subsets for costly kernel SVM experiments. Do not add ensembles, SMOTE, calibration, or Stage 4/5 work.
- Save Stage 3 outputs under `models/classification/`, `reports/classification/`, and `reports/figures/classification/`; generated reports and models remain out of Git.

## Stage 4 optimization and inference conventions
- Use `.\.venv\Scripts\python.exe` explicitly for scripts, tests, and notebooks. Keep the final test partition inaccessible until model choices, calibration, thresholds, intervals, and inference rules are recorded in a frozen manifest.
- Stage 4 temporal folds are chronological and purge rows by actual closure plus target-specific horizon. Preprocessors, feature selectors, and resamplers fit only within fold training data.
- For classifier calibration, reserve later eligible Stage 1 training rows separately from base-model search; fit calibration there and use outer validation for calibration-method and threshold comparison. Do not use test data to revise choices.
- Regression duration predictions and intervals are clipped to nonnegative values at inference. Report raw negative prediction counts and temporal variation. Conformal coverage is a historical diagnostic, not a future guarantee under drift.
- Historical features must use only events and closures strictly before the request timestamp. Identical-time events cannot contribute to each other. Missing coordinates leave location-history features unknown; history covers only 2023-01-01 through 2023-09-30.
- Recurrence is a repeated-report proxy, not evidence that a physical issue persisted. Supported complaint categories are Water System and Street Light Condition; other categories and current service patterns are unvalidated.
- Freeze model artifacts and the selection manifest before the single final test evaluation. Record the manifest hash and do not rerun test evaluation or change selection after viewing test results.
- Stage 4 reports, figures, serialized models, datasets, and temporary caches stay ignored by Git. Preserve notebooks, source, tests, documentation, and reproduction instructions.
