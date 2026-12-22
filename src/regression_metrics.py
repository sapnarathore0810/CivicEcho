"""Consistent regression metrics for the Stage 2 experiments."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, median_absolute_error, r2_score,
)


def calculate_regression_metrics(y_true, y_pred, n_features: int | None = None) -> dict[str, float | int]:
    """Return regression metrics, excluding actual durations below one hour from MAPE."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Regression metrics require finite values")
    mse = float(mean_squared_error(actual, predicted))
    r2 = float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan")
    adjusted = float("nan")
    if n_features is not None and len(actual) > n_features + 1:
        adjusted = float(1 - (1-r2) * (len(actual)-1) / (len(actual)-n_features-1))
    valid_mape = actual >= 1.0
    mape = float(np.mean(np.abs((actual[valid_mape] - predicted[valid_mape]) / actual[valid_mape])) * 100) if valid_mape.any() else float("nan")
    nonnegative_pred = np.maximum(predicted, 0)
    rmsle = float(np.sqrt(np.mean((np.log1p(actual.clip(min=0)) - np.log1p(nonnegative_pred)) ** 2)))
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
        "adjusted_r2": adjusted,
        "median_absolute_error": float(median_absolute_error(actual, predicted)),
        "mape_percent_actual_at_least_one_hour": mape,
        "mape_sample_size": int(valid_mape.sum()),
        "rmsle_nonnegative_predictions": rmsle,
        "negative_prediction_count": int((predicted < 0).sum()),
    }
