"""Reusable regression data, models, metrics, and artifact helpers.

The training path reads only the Stage 1 training and validation partitions.
It never loads the final regression test partition.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree
from sklearn.dummy import DummyRegressor

from src.preparation import CREATED, CLOSED, add_targets, clean_records, make_preprocessor
from src.regression_metrics import calculate_regression_metrics

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
MODEL_DIR = ROOT / "models/regression"
REPORT_DIR = ROOT / "reports/regression"
FIG_DIR = ROOT / "reports/figures/regression"
NUMERIC = ["month", "day_of_week", "hour", "is_weekend", "prior_similar_count"]
CATEGORICAL = ["complaint_type", "borough", "season"]
INPUTS = NUMERIC + CATEGORICAL
FORBIDDEN = {"unique_key", "created_date", "closed_date", "status", "resolution_hours", "delayed", "recurrence_30d", "agency", "agency_name"}
COLORS = ["#A8C9F0", "#C7B9E8", "#A9DCCB", "#F2C6B8", "#F0D88B", "#B9D7E8"]


@dataclass
class RegressionData:
    train: pd.DataFrame
    validation: pd.DataFrame
    y_train: np.ndarray
    y_validation: np.ndarray
    x_train: np.ndarray
    x_validation: np.ndarray
    feature_names: list[str]
    preprocessor: Any


class NumpyLinearRegressor:
    """Small linear estimator fitted by least squares or gradient descent."""
    def __init__(self, weights=None, bias=0.0):
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        self.bias = float(bias)

    def fit_closed_form(self, x, y):
        matrix = np.column_stack([np.ones(len(x)), np.asarray(x, dtype=float)])
        solution, *_ = np.linalg.lstsq(matrix, np.asarray(y, dtype=float), rcond=None)
        self.bias, self.weights = float(solution[0]), solution[1:]
        return self

    def fit_gradient_descent(self, x, y, method="batch", learning_rate=.01, epochs=100, batch_size=256, seed=42):
        matrix = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        rng = np.random.default_rng(seed)
        self.weights = np.zeros(matrix.shape[1], dtype=float)
        self.bias = 0.0
        losses = []
        for _ in range(epochs):
            if method == "batch":
                batches = [np.arange(len(target))]
            else:
                indices = rng.permutation(len(target))
                size = 1 if method == "stochastic" else batch_size
                batches = [indices[i:i+size] for i in range(0, len(indices), size)]
            for idx in batches:
                error = matrix[idx] @ self.weights + self.bias - target[idx]
                self.weights -= learning_rate * (2 / len(idx)) * (matrix[idx].T @ error)
                self.bias -= learning_rate * 2 * float(error.mean())
            losses.append(float(np.mean((matrix @ self.weights + self.bias - target) ** 2)))
        self.loss_history_ = losses
        self.n_iter_ = epochs
        return self

    def predict(self, x):
        if self.weights is None:
            raise RuntimeError("Estimator has not been fitted")
        return np.asarray(x, dtype=float) @ self.weights + self.bias


class PreparedRegressor:
    """A fitted input transformer and regressor with an API-ready predict method."""
    def __init__(self, preprocessor, model, feature_columns, target_inverse=None, target_center=0., target_scale=1.):
        self.preprocessor = preprocessor
        self.model = model
        self.feature_columns = list(feature_columns)
        self.target_inverse = target_inverse
        self.target_center = float(target_center)
        self.target_scale = float(target_scale)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        values = self.preprocessor.transform(frame[self.feature_columns])
        predictions = np.asarray(self.model.predict(values), dtype=float).reshape(-1)
        if self.target_inverse == "standard":
            predictions = predictions * self.target_scale + self.target_center
        elif self.target_inverse == "log1p":
            predictions = np.expm1(predictions)
        return predictions


class PolynomialInputRegressor:
    """Apply polynomial expansion to numerical inputs and append categories."""
    def __init__(self, polynomial, estimator, numerical_count):
        self.polynomial = polynomial
        self.estimator = estimator
        self.numerical_count = int(numerical_count)

    def predict(self, values):
        values = np.asarray(values, dtype=float)
        numerical = self.polynomial.transform(values[:, :self.numerical_count])
        categorical = values[:, self.numerical_count:]
        return self.estimator.predict(np.column_stack([numerical, categorical]))


def ensure_output_dirs() -> None:
    for directory in (MODEL_DIR, REPORT_DIR, FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def audit_stage1_partitions() -> dict[str, Any]:
    """Audit training/validation data and boundaries without reading test labels."""
    audit: dict[str, Any] = {"final_test_loaded": False, "targets": {}}
    forbidden = FORBIDDEN.intersection(INPUTS)
    if forbidden:
        raise AssertionError(f"Forbidden fields configured as inputs: {sorted(forbidden)}")
    for target in ("resolution_hours", "delayed", "recurrence_30d"):
        train_path = PROCESSED / f"{target}_train.csv"
        validation_path = PROCESSED / f"{target}_validation.csv"
        train = pd.read_csv(train_path, parse_dates=[CREATED, CLOSED])
        validation = pd.read_csv(validation_path, parse_dates=[CREATED, CLOSED])
        x_train = pd.read_csv(PROCESSED / f"{target}_X_train.csv")
        x_validation = pd.read_csv(PROCESSED / f"{target}_X_validation.csv")
        if len(train) != len(x_train) or len(validation) != len(x_validation):
            raise AssertionError(f"Feature/target row alignment failed for {target}")
        if train["unique_key"].duplicated().any() or validation["unique_key"].duplicated().any():
            raise AssertionError(f"Duplicate request keys found for {target}")
        if set(train.unique_key).intersection(validation.unique_key):
            raise AssertionError(f"Train/validation records overlap for {target}")
        if x_train.isna().any().any() or x_validation.isna().any().any():
            raise AssertionError(f"Missing transformed values for {target}")
        if not train[CREATED].max() < validation[CREATED].min():
            raise AssertionError(f"Creation-time split order failed for {target}")
        horizon = pd.Timedelta(days=30) if target == "recurrence_30d" else pd.Timedelta(0)
        if not (train[CLOSED] + horizon).le(validation[CREATED].min()).all():
            raise AssertionError(f"Training labels were not all observable by validation for {target}")
        audit["targets"][target] = {
            "train_rows": len(train), "validation_rows": len(validation),
            "train_created_max": str(train[CREATED].max()),
            "validation_created_min": str(validation[CREATED].min()),
            "max_train_label_available_at": str((train[CLOSED] + horizon).max()),
            "validation_missing_transformed_values": int(x_validation.isna().sum().sum()),
        }
    duration_train = pd.read_csv(PROCESSED / "resolution_hours_train.csv", usecols=["unique_key", "resolution_hours"])
    delay_train = pd.read_csv(PROCESSED / "delayed_train.csv", usecols=["unique_key", "resolution_hours", "delayed"])
    delay_validation = pd.read_csv(PROCESSED / "delayed_validation.csv", usecols=["unique_key", "resolution_hours", "delayed"])
    eligible_threshold = float(duration_train.resolution_hours.median())
    for frame in (delay_train, delay_validation):
        expected = (frame.resolution_hours > eligible_threshold).astype(int)
        if not np.array_equal(frame.delayed.to_numpy(dtype=int), expected.to_numpy(dtype=int)):
            raise AssertionError("Delay labels do not use the final eligible training median")
    if delay_train.unique_key.tolist() != duration_train.unique_key.tolist() or not np.allclose(delay_train.resolution_hours.to_numpy(), duration_train.resolution_hours.to_numpy()):
        raise AssertionError("Delay and duration training rows are not aligned")
    audit["delay_threshold_training_median_hours"] = eligible_threshold
    duration_train = pd.read_csv(PROCESSED / "resolution_hours_train.csv", usecols=["resolution_hours"])
    duration_validation = pd.read_csv(PROCESSED / "resolution_hours_validation.csv", usecols=["resolution_hours"])
    observed_duration = pd.concat([duration_train.resolution_hours, duration_validation.resolution_hours])
    if (observed_duration.dropna() < 0).any():
        raise AssertionError("Negative duration target detected")
    audit["target_nonmissing_train_validation"] = {
        "resolution_hours": int(duration_train.resolution_hours.notna().sum() + duration_validation.resolution_hours.notna().sum()),
        "delayed": int(sum(pd.read_csv(PROCESSED / f"delayed_{split}.csv", usecols=["delayed"]).delayed.notna().sum() for split in ("train", "validation"))),
        "recurrence_30d": int(sum(pd.read_csv(PROCESSED / f"recurrence_30d_{split}.csv", usecols=["recurrence_30d"]).recurrence_30d.notna().sum() for split in ("train", "validation"))),
    }
    return audit


def load_regression_data() -> RegressionData:
    """Load only training/validation rows and fit preprocessing on training."""
    target = "resolution_hours"
    train = pd.read_csv(PROCESSED / f"{target}_train.csv", parse_dates=[CREATED, CLOSED])
    validation = pd.read_csv(PROCESSED / f"{target}_validation.csv", parse_dates=[CREATED, CLOSED])
    columns = [column for column in INPUTS if column in train.columns]
    numeric = [column for column in NUMERIC if column in columns]
    categorical = [column for column in CATEGORICAL if column in columns]
    if FORBIDDEN.intersection(columns):
        raise AssertionError("A target, identifier, or post-submission field entered X")
    if train["unique_key"].duplicated().any() or validation["unique_key"].duplicated().any():
        raise AssertionError("Duplicate rows found in regression splits")
    if set(train.unique_key).intersection(validation.unique_key):
        raise AssertionError("Training and validation keys overlap")
    if train["resolution_hours"].isna().any() or validation["resolution_hours"].isna().any():
        raise AssertionError("Regression split has missing targets")
    preprocessor = make_preprocessor(numeric, categorical)
    x_train = preprocessor.fit_transform(train[columns])
    x_validation = preprocessor.transform(validation[columns])
    if not np.isfinite(x_train).all() or not np.isfinite(x_validation).all():
        raise AssertionError("Preprocessed regression features are not finite")
    names = preprocessor.get_feature_names_out().tolist()
    return RegressionData(train, validation,
                          train["resolution_hours"].to_numpy(dtype=float),
                          validation["resolution_hours"].to_numpy(dtype=float),
                          np.asarray(x_train, dtype=float), np.asarray(x_validation, dtype=float),
                          names, preprocessor)


def result_row(name: str, family: str, config: dict[str, Any], sample_size: int,
               train_time: float, predict_time: float, y_train, train_pred, y_validation,
               validation_pred, n_features: int, transformation="raw", limitations="") -> dict[str, Any]:
    train_metrics = calculate_regression_metrics(y_train, train_pred, n_features)
    validation_metrics = calculate_regression_metrics(y_validation, validation_pred, n_features)
    clipped = np.maximum(validation_pred, 0)
    return {
        "model_name": name, "family": family, "training_sample_size": int(sample_size),
        "configuration": json.dumps(config, sort_keys=True), "target_transformation": transformation,
        "train_mae": train_metrics["mae"], "validation_mae": validation_metrics["mae"],
        "validation_mae_clipped_nonnegative": calculate_regression_metrics(y_validation, clipped, n_features)["mae"],
        "validation_mse": validation_metrics["mse"], "validation_rmse": validation_metrics["rmse"],
        "validation_r2": validation_metrics["r2"], "validation_adjusted_r2": validation_metrics["adjusted_r2"],
        "validation_median_absolute_error": validation_metrics["median_absolute_error"],
        "validation_mape_percent_actual_at_least_one_hour": validation_metrics["mape_percent_actual_at_least_one_hour"],
        "validation_mape_sample_size": validation_metrics["mape_sample_size"],
        "validation_rmsle_nonnegative_predictions": validation_metrics["rmsle_nonnegative_predictions"],
        "training_time_seconds": float(train_time), "prediction_time_seconds": float(predict_time),
        "negative_prediction_count": validation_metrics["negative_prediction_count"],
        "limitations": limitations,
    }


def save_artifact(name: str, data: RegressionData, model, target_inverse=None, target_center=0., target_scale=1., extra=None) -> Path:
    ensure_output_dirs()
    details = dict(extra or {})
    artifact_preprocessor = details.pop("artifact_preprocessor", data.preprocessor)
    feature_columns = details.pop("input_columns", [column for column in INPUTS if column in data.train])
    artifact = PreparedRegressor(artifact_preprocessor, model, feature_columns, target_inverse, target_center, target_scale)
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(artifact, path, compress=3)
    metadata = {
        "artifact": path.name, "target": "resolution_hours", "target_unit": "hours",
        "input_features": feature_columns,
        "encoded_feature_schema": artifact_preprocessor.get_feature_names_out().tolist(),
        "training_rows": len(data.train), "validation_rows": len(data.validation),
        "final_test_used": False, "configuration": details,
    }
    (MODEL_DIR / f"{name}.metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return path


def save_results(rows: list[dict[str, Any]]) -> None:
    ensure_output_dirs()
    path = REPORT_DIR / "regression_comparison.csv"
    incoming = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old.loc[~old.family.isin(incoming.family.unique())]
        incoming = pd.concat([old, incoming], ignore_index=True)
    incoming.to_csv(path, index=False)
    (REPORT_DIR / "regression_comparison.json").write_text(incoming.to_json(orient="records", indent=2), encoding="utf-8")


def plot_loss(histories: dict[str, list[float]], filename: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5), facecolor="#FAFAF8")
    ax.set_facecolor("#FAFAF8")
    for i, (label, values) in enumerate(histories.items()):
        ax.plot(np.arange(1, len(values)+1), values, label=label, color=COLORS[i % len(COLORS)], linewidth=2)
    ax.set(title=title, xlabel="Iteration / epoch", ylabel="Mean squared error")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG_DIR / filename, dpi=180); plt.close(fig)


def _plot_actual_prediction(y_true, y_pred, filename: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#FAFAF8"); ax.set_facecolor("#FAFAF8")
    ax.scatter(y_true, y_pred, s=9, alpha=.2, color=COLORS[0], edgecolors="none")
    limit = np.quantile(np.asarray(y_true), .99)
    ax.plot([0, limit], [0, limit], color="#888888", linestyle="--", linewidth=1)
    ax.set(xlim=(0, limit), ylim=(min(0, np.quantile(y_pred, .01)), np.quantile(y_pred, .99)),
           title=title, xlabel="Actual resolution duration (hours)", ylabel="Predicted hours")
    fig.tight_layout(); fig.savefig(FIG_DIR / filename, dpi=180); plt.close(fig)


def _plot_residuals(y_true, y_pred, filename: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    residual = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="#FAFAF8")
    axes[0].scatter(y_pred, residual, s=8, alpha=.18, color=COLORS[2], edgecolors="none")
    axes[0].axhline(0, color="#777777", linestyle="--"); axes[0].set(xlabel="Predicted hours", ylabel="Actual minus predicted", title="Residuals")
    axes[1].hist(residual.clip(np.quantile(residual, .01), np.quantile(residual, .99)), bins=45, color=COLORS[1])
    axes[1].set(title="Residual distribution (display p1–p99)", xlabel="Hours", ylabel="Count")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(FIG_DIR / filename, dpi=180); plt.close(fig)


def _append_coefficients(model_name: str, names: list[str], coefficients, intercept: float) -> None:
    ensure_output_dirs()
    path = REPORT_DIR / "coefficient_summary.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[model_name] = {"intercept": float(intercept), "coefficients": {name: float(value) for name, value in zip(names, np.asarray(coefficients).reshape(-1))}}
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def _finish_family(rows: list[dict[str, Any]], model_objects: dict[str, tuple[Any, str | None, float, float, dict]], family: str, data: RegressionData) -> pd.DataFrame:
    save_results(rows)
    for artifact_name, (model, inverse, center, scale, config) in model_objects.items():
        save_artifact(artifact_name, data, model, inverse, center, scale, config)
    metadata = {path.stem.replace(".metadata", ""): json.loads(path.read_text(encoding="utf-8")) for path in MODEL_DIR.glob("*.metadata.json")}
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return pd.DataFrame(rows).sort_values("validation_mae")


def run_family(family: str) -> pd.DataFrame:
    """Run one implementation family and persist its validation results."""
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_output_dirs()
    data = load_regression_data()
    x_train, x_validation = data.x_train, data.x_validation
    y_train, y_validation = data.y_train, data.y_validation
    p = x_train.shape[1]
    rows: list[dict[str, Any]] = []
    artifacts: dict[str, tuple[Any, str | None, float, float, dict]] = {}

    if family == "baseline":
        for strategy in ("mean", "median"):
            model = DummyRegressor(strategy=strategy)
            start = time.perf_counter(); model.fit(x_train, y_train); fit_seconds = time.perf_counter()-start
            start = time.perf_counter(); val_pred = model.predict(x_validation); pred_seconds = time.perf_counter()-start
            train_pred = model.predict(x_train)
            rows.append(result_row(f"DummyRegressor-{strategy}", family, {"strategy": strategy}, len(y_train), fit_seconds, pred_seconds, y_train, train_pred, y_validation, val_pred, None, limitations="Constant predictor baseline."))
            artifacts[f"dummy_{strategy}"] = (model, None, 0., 1., {"strategy": strategy})

    elif family == "simple":
        correlations = {feature: abs(data.train[feature].corr(data.train.resolution_hours)) for feature in NUMERIC if feature in data.train}
        selected = max(correlations, key=lambda key: -1 if pd.isna(correlations[key]) else correlations[key])
        simple_pre = make_preprocessor([selected], [])
        xs = np.asarray(simple_pre.fit_transform(data.train[[selected]]), dtype=float)
        xv = np.asarray(simple_pre.transform(data.validation[[selected]]), dtype=float)
        feature_name = simple_pre.get_feature_names_out().tolist()
        for name, model in (("NumpySimpleLinear", NumpyLinearRegressor()), ("SklearnSimpleLinear", LinearRegression())):
            start = time.perf_counter()
            if isinstance(model, NumpyLinearRegressor): model.fit_closed_form(xs, y_train)
            else: model.fit(xs, y_train)
            fit_seconds = time.perf_counter()-start
            start = time.perf_counter(); val_pred = model.predict(xv); pred_seconds = time.perf_counter()-start
            train_pred = model.predict(xs)
            rows.append(result_row(name, family, {"selected_numeric_feature": selected, "training_abs_correlation": float(correlations[selected])}, len(y_train), fit_seconds, pred_seconds, y_train, train_pred, y_validation, val_pred, 1, limitations="Single numeric feature selected using training data only."))
            if hasattr(model, "coef_"): _append_coefficients(name, feature_name, model.coef_, model.intercept_)
            else: _append_coefficients(name, feature_name, model.weights, model.bias)
            artifacts[name.lower()] = (model, None, 0., 1., {"selected_numeric_feature": selected, "artifact_preprocessor": simple_pre, "input_columns": [selected]})
        order = np.argsort(data.train[selected].to_numpy())
        fig, ax = plt.subplots(figsize=(8, 5), facecolor="#FAFAF8"); ax.set_facecolor("#FAFAF8")
        ax.scatter(data.train[selected], y_train, s=6, alpha=.1, color=COLORS[0], label="Training records")
        ax.plot(data.train[selected].to_numpy()[order], LinearRegression().fit(xs, y_train).predict(xs)[order], color=COLORS[3], linewidth=2, label="Best-fit line")
        ax.set(title=f"Simple regression using {selected}", xlabel=selected, ylabel="Resolution duration (hours)"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG_DIR / "simple_regression_line.png", dpi=180); plt.close(fig)
        sklearn_simple = LinearRegression().fit(xs, y_train)
        simple_validation_pred = sklearn_simple.predict(xv)
        _plot_actual_prediction(y_validation, simple_validation_pred, "simple_actual_predicted.png", "Simple linear regression")
        _plot_residuals(y_validation, simple_validation_pred, "simple_residuals.png", "Simple linear regression")

    elif family == "linear":
        model = LinearRegression()
        start=time.perf_counter(); model.fit(x_train,y_train); fit_seconds=time.perf_counter()-start
        start=time.perf_counter(); val_pred=model.predict(x_validation); pred_seconds=time.perf_counter()-start
        train_pred=model.predict(x_train)
        rows.append(result_row("MultipleLinearRegression",family,{"fit_intercept":True},len(y_train),fit_seconds,pred_seconds,y_train,train_pred,y_validation,val_pred,p,limitations="Ordinary least squares; correlated features can make coefficients unstable."))
        _append_coefficients("MultipleLinearRegression",data.feature_names,model.coef_,model.intercept_)
        artifacts["multiple_linear"]=(model,None,0.,1.,{"fit_intercept":True})
        _plot_actual_prediction(y_validation,val_pred,"multiple_actual_predicted.png","Multiple linear regression")
        _plot_residuals(y_validation,val_pred,"multiple_residuals.png","Multiple linear regression")
        fig,ax=plt.subplots(figsize=(9,6),facecolor="#FAFAF8"); order=np.argsort(np.abs(model.coef_))[-15:]
        ax.barh(np.array(data.feature_names)[order],model.coef_[order],color=COLORS[0]); ax.set(title="Multiple linear regression coefficients",xlabel="Coefficient in hours per transformed feature")
        fig.tight_layout(); fig.savefig(FIG_DIR/"multiple_coefficients.png",dpi=180); plt.close(fig)
        corr=data.train[NUMERIC].corr().abs()
        fig,ax=plt.subplots(figsize=(7,6),facecolor="#FAFAF8"); import seaborn as sns
        sns.heatmap(corr,annot=True,cmap="vlag",center=.5,ax=ax); ax.set_title("Numeric input correlation diagnostic")
        fig.tight_layout(); fig.savefig(FIG_DIR/"numeric_multicollinearity.png",dpi=180); plt.close(fig)

    elif family == "gradient":
        rng=np.random.default_rng(42); n=min(8000,len(y_train)); sample_idx=np.sort(rng.choice(len(y_train),n,replace=False))
        x_sub=x_train[sample_idx]; y_sub=y_train[sample_idx]; center=float(y_sub.mean()); scale=float(y_sub.std() or 1.); yt=(y_sub-center)/scale
        method_specs={"batch":[.001,.01,.05],"stochastic":[.0005,.002,.005],"mini_batch":[.002,.01,.03]}
        histories={}
        for method,rates in method_specs.items():
            candidates=[]
            for rate in rates:
                epochs=150 if method=="batch" else (8 if method=="stochastic" else 30)
                batch_size=512
                model=NumpyLinearRegressor(); start=time.perf_counter()
                model.fit_gradient_descent(x_sub,yt,method="stochastic" if method=="stochastic" else ("mini_batch" if method=="mini_batch" else "batch"),learning_rate=rate,epochs=epochs,batch_size=batch_size)
                fit_seconds=time.perf_counter()-start; histories[f"{method}, lr={rate:g}"]=model.loss_history_
                val_pred=model.predict(x_validation)*scale+center; train_pred=model.predict(x_sub)*scale+center
                start=time.perf_counter(); val_pred=model.predict(x_validation)*scale+center; pred_seconds=time.perf_counter()-start
                row=result_row(f"GradientDescent-{method}-lr{rate:g}",family,{"method":method,"learning_rate":rate,"epochs":epochs,"batch_size":batch_size},n,fit_seconds,pred_seconds,y_sub,train_pred,y_validation,val_pred,p,limitations=f"Fit on reproducible training-only subset of {n:,} rows; target standardized using that subset.")
                rows.append(row); candidates.append((row["validation_mae"],model,rate,epochs,row))
            _,best_model,best_rate,best_epochs,best_row=min(candidates,key=lambda item:item[0])
            artifacts[f"gradient_descent_{method}"]=(best_model,"standard",center,scale,{"method":method,"learning_rate":best_rate,"epochs":best_epochs,"training_subset":n})
        plot_loss(histories,"gradient_descent_loss.png","From-scratch gradient descent convergence")
        sgd=SGDRegressor(loss="squared_error",penalty="l2",alpha=1e-4,learning_rate="adaptive",eta0=.001,max_iter=1200,tol=1e-4,random_state=42,average=True)
        y_center=float(y_train.mean()); y_scale=float(y_train.std() or 1.)
        start=time.perf_counter(); sgd.fit(x_train,(y_train-y_center)/y_scale); fit_seconds=time.perf_counter()-start
        start=time.perf_counter(); vp=sgd.predict(x_validation)*y_scale+y_center; pred_seconds=time.perf_counter()-start
        tp=sgd.predict(x_train)*y_scale+y_center
        rows.append(result_row("SGDRegressor",family,{"learning_rate":"adaptive","eta0":.001,"alpha":1e-4,"max_iter":sgd.n_iter_},len(y_train),fit_seconds,pred_seconds,y_train,tp,y_validation,vp,p,limitations="Target standardized using training data."))
        artifacts["sgd_regressor"]=(sgd,"standard",y_center,y_scale,{"learning_rate":"adaptive","eta0":.001,"iterations":int(sgd.n_iter_)})
        if hasattr(sgd,"loss_function_"):
            plot_loss({"SGDRegressor loss":list(sgd.loss_curve_)},"sklearn_sgd_loss.png","Scikit-learn SGDRegressor convergence")

    elif family == "polynomial":
        n_numeric=len([c for c in NUMERIC if c in data.train]); x_num=x_train[:,:n_numeric]; v_num=x_validation[:,:n_numeric]
        x_cat=x_train[:,n_numeric:]; v_cat=x_validation[:,n_numeric:]
        candidates=[]
        for degree in (1,2,3):
            poly=PolynomialFeatures(degree=degree,include_bias=False)
            train_poly=poly.fit_transform(x_num); val_poly=poly.transform(v_num)
            tx=np.column_stack([train_poly,x_cat]); vx=np.column_stack([val_poly,v_cat])
            model=LinearRegression(); start=time.perf_counter(); model.fit(tx,y_train); fit_seconds=time.perf_counter()-start
            start=time.perf_counter(); vp=model.predict(vx); pred_seconds=time.perf_counter()-start; tp=model.predict(tx)
            names=poly.get_feature_names_out([name.split("__")[-1] for name in data.feature_names[:n_numeric]]).tolist()+data.feature_names[n_numeric:]
            row=result_row(f"PolynomialRegression-degree{degree}",family,{"degree":degree,"expanded_numeric_features":n_numeric,"categorical_features_expanded":False},len(y_train),fit_seconds,pred_seconds,y_train,tp,y_validation,vp,tx.shape[1],limitations="Only scaled numeric inputs expanded; one-hot categorical features appended unchanged.")
            rows.append(row); candidates.append((row["validation_mae"],degree,model,poly,tx,vx,names,row))
        _,degree,model,poly,_,_,names,_=min(candidates,key=lambda item:item[0])
        _append_coefficients(f"PolynomialRegression-degree{degree}",names,model.coef_,model.intercept_)
        artifacts["polynomial_best"]=(PolynomialInputRegressor(poly,model,n_numeric),None,0.,1.,{"selected_degree":degree,"numeric_feature_count":n_numeric})
        plot_loss({f"degree {degree}":[row["validation_mae"] for row in rows]},"polynomial_degree_mae.png","Polynomial validation MAE by degree")
        fig,ax=plt.subplots(figsize=(7.5,5),facecolor="#FAFAF8"); ax.plot([1,2,3],[next(r["validation_mae"] for r in rows if f"degree{d}" in r["model_name"]) for d in (1,2,3)],marker="o",color=COLORS[1]); ax.set(xticks=[1,2,3],xlabel="Polynomial degree",ylabel="Validation MAE (hours)",title="Polynomial model complexity")
        fig.tight_layout(); fig.savefig(FIG_DIR/"polynomial_degree_comparison.png",dpi=180); plt.close(fig)
        reference=data.validation[INPUTS].iloc[[0]].copy()
        grid=pd.concat([reference.copy() for _ in range(24)],ignore_index=True)
        grid["hour"]=np.arange(24)
        expanded=poly.transform(np.asarray(data.preprocessor.transform(grid),dtype=float)[:,:n_numeric])
        categorical=data.preprocessor.transform(grid)[:,n_numeric:]
        relationship=model.predict(np.column_stack([expanded,categorical]))
        fig,ax=plt.subplots(figsize=(8,5),facecolor="#FAFAF8"); ax.plot(np.arange(24),relationship,marker="o",color=COLORS[1]); ax.set(title=f"Degree {degree} relationship across submission hour",xlabel="Hour submitted",ylabel="Predicted resolution hours")
        fig.tight_layout(); fig.savefig(FIG_DIR/"polynomial_relationship.png",dpi=180); plt.close(fig)

    elif family == "regularized":
        configs=[(f"Ridge-alpha{alpha:g}",alpha,lambda a:Ridge(alpha=a)) for alpha in (.1,1.,10.,100.)]
        configs += [(f"Lasso-alpha{alpha:g}",alpha,lambda a:Lasso(alpha=a,max_iter=10000,tol=1e-4,selection="cyclic")) for alpha in (.01,.1,1.)]
        configs += [(f"ElasticNet-alpha{alpha:g}-l1{ratio:g}",alpha,lambda a,r=ratio:ElasticNet(alpha=a,l1_ratio=r,max_iter=10000,tol=1e-4,random_state=42)) for alpha in (.01,.1,1.) for ratio in (.2,.5,.8)]
        best_by={}
        for label,alpha,build in configs:
            model=build(alpha); start=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always"); model.fit(x_train,y_train)
            fit_seconds=time.perf_counter()-start; start=time.perf_counter(); vp=model.predict(x_validation); pred_seconds=time.perf_counter()-start; tp=model.predict(x_train)
            config={"alpha":alpha}
            if hasattr(model,"l1_ratio"): config["l1_ratio"]=model.l1_ratio
            if getattr(model,"n_iter_",None) is not None: config["iterations"]=int(np.max(np.atleast_1d(model.n_iter_)))
            if isinstance(model,Lasso): config["zero_coefficient_count"]=int(np.count_nonzero(np.isclose(model.coef_,0)))
            row=result_row(label,family,config,len(y_train),fit_seconds,pred_seconds,y_train,tp,y_validation,vp,p,limitations="; ".join(str(item.message) for item in caught) or "")
            rows.append(row); key="ridge" if label.startswith("Ridge") else ("lasso" if label.startswith("Lasso") else "elastic_net")
            if key not in best_by or row["validation_mae"]<best_by[key][0]: best_by[key]=(row["validation_mae"],model,config)
            _append_coefficients(label,data.feature_names,model.coef_,model.intercept_)
        for key,(_,model,config) in best_by.items(): artifacts[key]=(model,None,0.,1.,config)
        fig,axes=plt.subplots(1,2,figsize=(13,5),facecolor="#FAFAF8")
        magnitude=np.max(np.vstack([np.abs(best_by[key][1].coef_) for key in ("ridge","lasso","elastic_net")]),axis=0)
        selected=np.argsort(magnitude)[-8:]; xpos=np.arange(len(selected)); width=.24
        for idx,key in enumerate(("ridge","lasso","elastic_net")):
            model=best_by[key][1]; axes[0].bar(xpos+(idx-1)*width,model.coef_[selected],width=width,label=key,color=COLORS[idx])
        axes[0].set_xticks(xpos,data.feature_names and np.array(data.feature_names)[selected],rotation=55,ha="right"); axes[0].set(title="Best regularized coefficients",ylabel="Coefficient in hours"); axes[0].legend(frameon=False)
        for idx,key in enumerate(("Ridge","Lasso","ElasticNet")):
            vals=[r["validation_mae"] for r in rows if r["model_name"].startswith(key)]
            axes[1].plot(range(len(vals)),vals,marker="o",label=key,color=COLORS[idx])
        axes[1].set(title="Regularization validation MAE",xlabel="Configuration",ylabel="MAE (hours)"); axes[1].legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG_DIR/"regularized_comparison.png",dpi=180); plt.close(fig)

    elif family == "knn":
        candidates=[]; rng=np.random.default_rng(42); train_idx=np.sort(rng.choice(len(y_train),min(1200,len(y_train)),replace=False))
        for metric in ("euclidean","manhattan"):
            start=time.perf_counter(); neighbor=NearestNeighbors(n_neighbors=32,metric=metric,n_jobs=1).fit(x_train); fit_seconds=time.perf_counter()-start
            start=time.perf_counter()
            val_distance,val_index=neighbor.kneighbors(x_validation)
            val_prediction_seconds=time.perf_counter()-start
            start=time.perf_counter()
            train_distance,train_index=neighbor.kneighbors(x_train[train_idx])
            loo_query_seconds=time.perf_counter()-start
            # Remove each sampled training row's self-neighbour before scoring.
            td=[]; ti=[]
            for local,global_index in enumerate(train_idx):
                keep=train_index[local]!=global_index
                td.append(train_distance[local][keep][:31]); ti.append(train_index[local][keep][:31])
            train_distance=np.asarray(td); train_index=np.asarray(ti)
            for k in (5,15,31):
                for weights in ("uniform","distance"):
                    vp=_neighbor_predict(y_train,val_distance[:,:k],val_index[:,:k],weights)
                    tp=_neighbor_predict(y_train,train_distance[:,:k],train_index[:,:k],weights)
                    row=result_row(f"KNN-{metric}-{weights}-k{k}",family,{"n_neighbors":k,"metric":metric,"weights":weights,"leave_one_out_query_seconds":loo_query_seconds},len(y_train),fit_seconds,val_prediction_seconds,y_train[train_idx],tp,y_validation,vp,None,limitations="Training MAE uses a reproducible 1,200-row leave-one-out sample; distances cached per metric." )
                    rows.append(row); candidates.append((row["validation_mae"],k,metric,weights,row))
        _,k,metric,weights,_=min(candidates,key=lambda item:item[0])
        model=KNeighborsRegressor(n_neighbors=k,metric=metric,weights=weights,n_jobs=1).fit(x_train,y_train)
        artifacts["knn_best"]=(model,None,0.,1.,{"n_neighbors":k,"metric":metric,"weights":weights})
        fig,ax=plt.subplots(figsize=(8,5),facecolor="#FAFAF8")
        for idx,metric in enumerate(("euclidean","manhattan")):
            vals=[next(r["validation_mae"] for r in rows if r["model_name"]==f"KNN-{metric}-{weight}-k{k}") for k in (5,15,31) for weight in ("uniform",)]
            ax.plot((5,15,31),vals,marker="o",color=COLORS[idx],label=f"{metric}, uniform")
        ax.set(xlabel="Number of neighbors k",ylabel="Validation MAE (hours)",title="KNN k comparison"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG_DIR/"knn_k_comparison.png",dpi=180); plt.close(fig)

    elif family == "tree":
        candidates=[]
        for depth in (5,10,20,None):
            model=DecisionTreeRegressor(criterion="squared_error",max_depth=depth,min_samples_split=20,min_samples_leaf=10,random_state=42)
            start=time.perf_counter(); model.fit(x_train,y_train); fit_seconds=time.perf_counter()-start
            start=time.perf_counter(); vp=model.predict(x_validation); pred_seconds=time.perf_counter()-start; tp=model.predict(x_train)
            row=result_row(f"DecisionTree-depth{depth}",family,{"criterion":"squared_error","max_depth":depth,"min_samples_split":20,"min_samples_leaf":10,"random_state":42},len(y_train),fit_seconds,pred_seconds,y_train,tp,y_validation,vp,p,limitations="Single decision tree; no ensemble methods." )
            rows.append(row); candidates.append((row["validation_mae"],depth,model))
        _,depth,model=min(candidates,key=lambda item:item[0]); artifacts["decision_tree_best"]=(model,None,0.,1.,{"max_depth":depth,"criterion":"squared_error","min_samples_split":20,"min_samples_leaf":10})
        fig,ax=plt.subplots(figsize=(9,6),facecolor="#FAFAF8"); order=np.argsort(model.feature_importances_)[-15:]
        ax.barh(np.array(data.feature_names)[order],model.feature_importances_[order],color=COLORS[2]); ax.set(title=f"Decision tree feature importance, depth={depth}",xlabel="Importance")
        fig.tight_layout(); fig.savefig(FIG_DIR/"decision_tree_importance.png",dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(16,8),facecolor="#FAFAF8"); plot_tree(model,feature_names=data.feature_names,max_depth=3,filled=True,rounded=True,fontsize=7,ax=ax); ax.set_title("Decision tree display limited to depth 3")
        fig.tight_layout(); fig.savefig(FIG_DIR/"decision_tree_display.png",dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5),facecolor="#FAFAF8"); ax.plot([5,10,20,30],[next(r["validation_mae"] for r in rows if f"depth{d}" in r["model_name"]) for d in (5,10,20,None)],marker="o",color=COLORS[1]); ax.set(xticks=[5,10,20,30],xticklabels=["5","10","20","None"],xlabel="Maximum depth",ylabel="Validation MAE (hours)",title="Tree depth and validation error")
        fig.tight_layout(); fig.savefig(FIG_DIR/"decision_tree_depth.png",dpi=180); plt.close(fig)

    elif family == "svr":
        rng=np.random.default_rng(42); n=min(2000,len(y_train)); idx=np.sort(rng.choice(len(y_train),n,replace=False)); xs=x_train[idx]; ys=y_train[idx]
        configs=[("linear",{"C":1.0,"epsilon":.1}), ("poly",{"C":1.0,"epsilon":.1,"degree":2,"gamma":"scale"}), ("rbf",{"C":1.0,"epsilon":.1,"gamma":"scale"})]
        best={}
        for kernel,params in configs:
            model=SVR(kernel=kernel,**params); start=time.perf_counter(); model.fit(xs,ys); fit_seconds=time.perf_counter()-start
            start=time.perf_counter(); vp=model.predict(x_validation); pred_seconds=time.perf_counter()-start; tp=model.predict(xs)
            row=result_row(f"SVR-{kernel}",family,{"kernel":kernel,**params},n,fit_seconds,pred_seconds,ys,tp,y_validation,vp,None,limitations=f"Kernel SVR trained on reproducible training-only subset of {n:,} rows; benchmark before scaling up." )
            rows.append(row); best[kernel]=(row["validation_mae"],model,params)
        for kernel,(_,model,params) in best.items(): artifacts[f"svr_{kernel}"]=(model,None,0.,1.,{"kernel":kernel,**params,"training_subset":n})

    elif family == "target_transform":
        raw_model=LinearRegression(); start=time.perf_counter(); raw_model.fit(x_train,y_train); fit_seconds=time.perf_counter()-start
        start=time.perf_counter(); vp=raw_model.predict(x_validation); pred_seconds=time.perf_counter()-start
        rows.append(result_row("LinearRegression-raw-target",family,{"target":"raw_hours"},len(y_train),fit_seconds,pred_seconds,y_train,raw_model.predict(x_train),y_validation,vp,p))
        artifacts["linear_raw_target"]=(raw_model,None,0.,1.,{"target":"raw_hours"})
        log_model=TransformedTargetRegressor(regressor=LinearRegression(),func=np.log1p,inverse_func=np.expm1,check_inverse=False)
        start=time.perf_counter(); log_model.fit(x_train,y_train); fit_seconds=time.perf_counter()-start
        start=time.perf_counter(); vp=log_model.predict(x_validation); pred_seconds=time.perf_counter()-start
        rows.append(result_row("LinearRegression-log1p-target",family,{"target":"log1p_hours","inverse":"expm1"},len(y_train),fit_seconds,pred_seconds,y_train,log_model.predict(x_train),y_validation,vp,p,transformation="log1p then expm1",limitations="Inverse transformation can be biased for an arithmetic-mean estimate; predictions are evaluated in original hours."))
        artifacts["linear_log1p_target"]=(log_model,None,0.,1.,{"target":"log1p_hours","inverse":"expm1"})

    else:
        raise ValueError(f"Unknown regression family {family!r}")

    return _finish_family(rows,artifacts,family,data)


def _neighbor_predict(y, distances, indices, weights):
    values=np.asarray(y)[indices]
    if weights=="uniform": return values.mean(axis=1)
    result=np.empty(len(values),dtype=float)
    for i,(row,distance) in enumerate(zip(values,distances)):
        zero=distance==0
        result[i]=row[zero].mean() if zero.any() else np.average(row,weights=1/np.maximum(distance,1e-12))
    return result


def finalize_comparison() -> dict[str, Any]:
    """Write validation comparison charts and subgroup tables; never load test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ensure_output_dirs()
    path=REPORT_DIR/"regression_comparison.csv"
    if not path.exists(): raise FileNotFoundError("Run the regression notebooks before finalizing results")
    frame=pd.read_csv(path).sort_values("validation_mae")
    frame.to_csv(path,index=False)
    fig,axes=plt.subplots(2,2,figsize=(13,9),facecolor="#FAFAF8")
    top=frame.nsmallest(min(15,len(frame)),"validation_mae").sort_values("validation_mae")
    axes[0,0].barh(top.model_name,top.validation_mae,color=COLORS[0]); axes[0,0].set(title="Validation MAE ranking",xlabel="MAE (hours)")
    axes[0,1].barh(top.model_name,top.validation_rmse,color=COLORS[1]); axes[0,1].set(title="Validation RMSE",xlabel="RMSE (hours)")
    axes[1,0].barh(top.model_name,top.validation_r2,color=COLORS[2]); axes[1,0].set(title="Validation R-squared",xlabel="R-squared")
    axes[1,1].barh(top.model_name,top.training_time_seconds,color=COLORS[3]); axes[1,1].set(title="Training time",xlabel="Seconds")
    fig.tight_layout(); fig.savefig(FIG_DIR/"regression_model_comparison.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6),facecolor="#FAFAF8"); gap=(top.validation_mae-top.train_mae).to_numpy()
    ypos=np.arange(len(top)); ax.barh(ypos-.18,top.train_mae,height=.34,label="Training MAE",color=COLORS[2]); ax.barh(ypos+.18,top.validation_mae,height=.34,label="Validation MAE",color=COLORS[0])
    ax.set_yticks(ypos,top.model_name); ax.set(title="Training and validation MAE",xlabel="MAE (hours)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR/"training_validation_error.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),facecolor="#FAFAF8"); ax.barh(top.model_name,top.prediction_time_seconds,color=COLORS[4]); ax.set(title="Validation prediction time",xlabel="Seconds")
    fig.tight_layout(); fig.savefig(FIG_DIR/"regression_prediction_time.png",dpi=180); plt.close(fig)

    leader=frame.iloc[0]
    artifact_candidates=sorted(MODEL_DIR.glob("*.joblib"))
    # Use a named linear reference for subgroup review, not a production choice.
    model_path=MODEL_DIR/"multiple_linear.joblib"
    subgroup_rows=[]
    if model_path.exists():
        model=joblib.load(model_path)
        validation=pd.read_csv(PROCESSED/"resolution_hours_validation.csv",parse_dates=[CREATED,CLOSED])
        prediction=model.predict(validation)
        for column in ("complaint_type","borough"):
            for label,indices in validation.groupby(column,dropna=False).groups.items():
                index=np.asarray(list(indices),dtype=int)
                subgroup_rows.append({"group_type":column,"group":str(label),"sample_size":len(index),"mae_hours":float(mean_absolute_error(validation.loc[index,"resolution_hours"],prediction[index]))})
        # Resolution-duration bands use quartiles computed on training only.
        train_y=pd.read_csv(PROCESSED/"resolution_hours_train.csv",usecols=["resolution_hours"]).resolution_hours
        bins=[-np.inf,*train_y.quantile([.25,.5,.75]).tolist(),np.inf]
        labels=["Q1","Q2","Q3","Q4"]
        bands=pd.cut(validation.resolution_hours,bins=bins,labels=labels,include_lowest=True,duplicates="drop")
        for label,indices in pd.Series(bands).groupby(bands).groups.items():
            index=np.asarray(list(indices),dtype=int)
            if len(index): subgroup_rows.append({"group_type":"actual_duration_band","group":str(label),"sample_size":len(index),"mae_hours":float(mean_absolute_error(validation.loc[index,"resolution_hours"],prediction[index]))})
        representative={"dummy_median":"Dummy median baseline","multiple_linear":"Multiple linear regression","linear_log1p_target":"Linear model with log1p target","knn_best":"KNN validation leader","decision_tree_best":"Decision tree validation leader","svr_rbf":"RBF SVR training subset"}
        for artifact_name,title in representative.items():
            candidate=MODEL_DIR/f"{artifact_name}.joblib"
            if candidate.exists():
                representative_model=joblib.load(candidate)
                representative_pred=representative_model.predict(validation)
                safe_name=artifact_name.replace("_","-")
                _plot_actual_prediction(validation.resolution_hours.to_numpy(),representative_pred,f"comparison-{safe_name}-actual-predicted.png",title)
                _plot_residuals(validation.resolution_hours.to_numpy(),representative_pred,f"comparison-{safe_name}-residuals.png",title)
    subgroup=pd.DataFrame(subgroup_rows)
    subgroup.to_csv(REPORT_DIR/"subgroup_evaluation.csv",index=False)
    summary={"target":"resolution_hours","target_unit":"hours","validation_rows":len(pd.read_csv(PROCESSED/"resolution_hours_validation.csv",usecols=["resolution_hours"])),"final_test_used":False,"ranking_metric":"validation_mae","validation_leader_not_final_model":str(leader.model_name),"best_validation_mae_hours":float(leader.validation_mae),"subgroup_reference_model":"MultipleLinearRegression","model_count":len(frame),"models":json.loads(frame.to_json(orient="records")),"subgroup_file":"subgroup_evaluation.csv","limitations":"The validation leader is not a final production selection. Kernel SVR uses a training-only subset. Long-duration records are retained; raw predictions are reported before optional nonnegative clipping."}
    (REPORT_DIR/"regression_summary.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    frame.to_json(REPORT_DIR/"regression_comparison.json",orient="records",indent=2)
    return summary
