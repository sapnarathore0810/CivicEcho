# CivicEcho Stage 4 model card

## Scope and data

The frozen models use NYC 311 reports from 2023-01-01 through 2023-09-30 for Water System and Street Light Condition complaints. Duration and delay use 37,870 training and 11,877 validation rows; recurrence uses 28,547 training and 3,364 validation rows. Test evaluation occurred once after the manifest was frozen. The test file is `reports/final/final_test_metrics.json`; the corresponding manifest hash is recorded in `reports/final/final_test_event.json`.

## Frozen systems

- **Resolution duration:** enhanced 33-feature pipeline with Huber-loss `SGDRegressor` (`alpha=0.0001`). Selection used the one-standard-error temporal-CV shortlist and then outer-validation MAE. It obtained 42.689 h validation MAE, 503.895 h test MAE, and 2,287.913 h test RMSE. A category/borough median test baseline obtained 508.464 h MAE. The test distribution is strongly shifted and contains extreme long durations; model R² was -0.0474.
- **Delay:** entropy decision tree (`max_depth=15`, `min_samples_leaf=100`), isotonic probability calibration, F1 threshold 0.26. Test average precision was 0.8280 versus 0.6451 for the prior dummy baseline; test F1 was 0.7955.
- **Reported recurrence:** balanced logistic regression (`C=0.1`), sigmoid calibration, F1 threshold 0.39. Test average precision was 0.5163 versus 0.4821 for the prior dummy baseline; test F1 was 0.4144. This is a repeat-report proxy, not a causal claim about physical persistence.

## Inputs and inference

Required submission fields are `complaint_type` and `borough`. Optional fields include submission timestamp, agency, descriptor, channel, ZIP code, council district, precinct, latitude and longitude. The fitted schema is recorded in `reports/final/input_schema.json`. `src.inference.CivicEchoPredictor` loads the three bundles from `models/final/`, uses the ID-free historical snapshot, returns durations, intervals, calibrated probabilities, thresholded classes and local reference-replacement explanations.

Historical frequency features include only strictly earlier events; same-timestamp requests are excluded. Closure statistics include only closures already observed. Missing coordinates leave location history unknown. Because the history snapshot ends in September 2023, requests after that period are labeled historical demonstration mode and are not validated as current predictions. Only the two trained complaint types are supported.

## Calibration and uncertainty

Validation split-conformal radii are 51.96 hours for nominal 80% coverage and 136.93 hours for nominal 90%. Test coverage was 61.06% and 72.12%, respectively. Temporal dependence and the observed shift invalidate any claim of future coverage guarantees.

Delay validation AP was 0.6501 after calibration, with thresholded F1 0.6612. Recurrence validation AP was 0.4221, with F1 0.5024. Recurrence temporal-CV fold training sizes were 96, 1,503 and 3,767 after the full 30-day purge; the first fold is too small for a stable ranking. The manifest and test event were left unchanged after the single test evaluation.

## Artifacts and regeneration

The pre-test selection manifest and serialized bundles are under `models/final/` and are ignored by Git. To regenerate aggregate website JSON after model evaluation, run:

```powershell
.\.venv\Scripts\python.exe -c "from src.website_artifacts import build_website_artifacts; print(build_website_artifacts())"
```

This writes category, borough, monthly, duration, delay, recurrence, coarse geographic, model comparison, test metric, threshold, calibration, interval, subgroup, input schema and limitation summaries under `reports/final/`. Geographic output rounds coordinates to 0.01 degrees and excludes cells with fewer than five reports. The one-time final test notebook is `notebooks/35_one_time_final_test_evaluation.ipynb`; its event guard prevents a second evaluation.
