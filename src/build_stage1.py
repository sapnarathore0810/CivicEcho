"""Create auditable Stage 1 cleaned data, targets, splits, and figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.preparation import (
    CREATED, add_delay_target, add_input_time_features, add_targets,
    chronological_splits, clean_records, make_preprocessor,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nyc_311_sample.csv"
META = RAW.with_suffix(".metadata.json")
OUT = ROOT / "data/processed"
FIG = ROOT / "reports/figures"
INPUT_NUMERIC = ["month", "day_of_week", "hour", "is_weekend", "prior_similar_count"]
INPUT_CATEGORICAL = ["complaint_type", "borough", "season"]
INPUTS = INPUT_NUMERIC + INPUT_CATEGORICAL


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(META.read_text(encoding="utf-8"))
    raw = pd.read_csv(RAW, low_memory=False)
    cleaned = clean_records(raw)
    cleaned.to_csv(OUT / "cleaned.csv", index=False)
    observation_end = pd.to_datetime(cleaned[CREATED], utc=True).max()
    label_end = metadata["label_creation_end_exclusive"]
    featured = add_input_time_features(cleaned)
    featured = add_targets(featured, observation_end, label_end)

    # Derive the delay cutoff only from closed training labels observable by
    # the validation boundary. The shared splitter purges later closures.
    initial_train, _, _ = chronological_splits(featured, "resolution_hours")
    featured, delay_threshold = add_delay_target(featured, training_keys=set(initial_train["unique_key"]))
    # Delay label can exist only on closed records. Recurrence is known only
    # when the observed end covers the entire 30-day post-closure horizon.
    featured.to_csv(OUT / "features_targets.csv", index=False)

    split_summary = {}
    transformed_summary = {}
    for target in ["resolution_hours", "delayed", "recurrence_30d"]:
        train, validation, test = chronological_splits(featured, target)
        for label, frame in [("train", train), ("validation", validation), ("test", test)]:
            frame.to_csv(OUT / f"{target}_{label}.csv", index=False)
        split_summary[target] = {
            "train": len(train), "validation": len(validation), "test": len(test),
            "train_date_max": str(train[CREATED].max()),
            "validation_date_min": str(validation[CREATED].min()),
            "validation_date_max": str(validation[CREATED].max()),
            "test_date_min": str(test[CREATED].min()),
            "test_date_max": str(test[CREATED].max()),
        }
        if len(train) and len(validation) and len(test):
            numeric = [col for col in INPUT_NUMERIC if col in train]
            categorical = [col for col in INPUT_CATEGORICAL if col in train]
            model_inputs = numeric + categorical
            preprocess = make_preprocessor(numeric, categorical)
            X_train = preprocess.fit_transform(train[model_inputs])
            X_validation = preprocess.transform(validation[model_inputs])
            X_test = preprocess.transform(test[model_inputs])
            names = preprocess.get_feature_names_out().tolist()
            for name, array in [("train", X_train), ("validation", X_validation), ("test", X_test)]:
                pd.DataFrame(array, columns=names).to_csv(OUT / f"{target}_X_{name}.csv", index=False)
            transformed_summary[target] = {"features_after_encoding": len(names), "missing_after_imputation": int(pd.DataFrame(X_train).isna().sum().sum())}

    # Data-backed figures. Long durations remain in data and are shown on a
    # display truncated at p99 only so the central histogram is legible.
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(cleaned["resolution_hours"].dropna().clip(upper=cleaned["resolution_hours"].quantile(.99)), bins=45, ax=ax)
    ax.set(title="NYC 311 resolution duration (display capped at 99th percentile)", xlabel="Hours", ylabel="Requests")
    fig.tight_layout(); fig.savefig(FIG / "resolution_duration.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=cleaned, y="complaint_type", order=cleaned.complaint_type.value_counts().index, ax=ax)
    ax.set(title="Selected complaint categories", xlabel="Requests", ylabel="Category")
    fig.tight_layout(); fig.savefig(FIG / "complaint_categories.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=cleaned, x="borough", order=cleaned.borough.value_counts().index, ax=ax)
    ax.tick_params(axis="x", rotation=25); ax.set(title="Requests across boroughs", xlabel="Borough", ylabel="Requests")
    fig.tight_layout(); fig.savefig(FIG / "borough_counts.png", dpi=160); plt.close(fig)
    monthly = cleaned.assign(month=pd.to_datetime(cleaned[CREATED], utc=True).dt.to_period("M").astype(str)).groupby("month").size()
    fig, ax = plt.subplots(figsize=(10, 5)); monthly.plot(ax=ax, marker="o")
    ax.set(title="Monthly request counts including follow-up records", xlabel="Month", ylabel="Requests")
    fig.tight_layout(); fig.savefig(FIG / "monthly_counts.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5)); sns.boxplot(data=cleaned, x="complaint_type", y="resolution_hours", showfliers=False, ax=ax)
    ax.tick_params(axis="x", rotation=25); ax.set(title="Resolution duration by category (fliers hidden in display)", ylabel="Hours")
    fig.tight_layout(); fig.savefig(FIG / "duration_by_category.png", dpi=160); plt.close(fig)
    missing = cleaned.isna().mean().mul(100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5)); missing[missing > 0].plot(kind="bar", ax=ax)
    ax.set(title="Missing values by field", xlabel="Field", ylabel="Missing (%)"); ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(FIG / "missing_values.png", dpi=160); plt.close(fig)
    numeric_corr = cleaned[["resolution_hours", "latitude", "longitude"]].corr()
    fig, ax = plt.subplots(figsize=(6, 5)); sns.heatmap(numeric_corr, annot=True, cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation of available numeric fields")
    fig.tight_layout(); fig.savefig(FIG / "correlation_heatmap.png", dpi=160); plt.close(fig)

    recurrence_counts = featured["recurrence_30d"].value_counts(dropna=False).to_dict()
    report = {
        "raw_shape": list(raw.shape), "cleaned_shape": list(cleaned.shape),
        "columns": list(raw.columns), "created_date_min": str(pd.to_datetime(raw[CREATED], utc=True).min()),
        "created_date_max": str(pd.to_datetime(raw[CREATED], utc=True).max()),
        "label_creation_end_exclusive": label_end, "resolution_hours_summary": cleaned.resolution_hours.describe().to_dict(),
        "delay_threshold_hours_training_median": delay_threshold,
        "target_counts": {"resolution_eligible": int(featured.resolution_hours.notna().sum()), "delay_eligible": int(featured.delayed.notna().sum()), "recurrence": {str(k): int(v) for k,v in recurrence_counts.items()}},
        "borough_counts": {str(k): int(v) for k,v in cleaned.borough.value_counts(dropna=False).items()},
        "category_counts": {str(k): int(v) for k,v in cleaned.complaint_type.value_counts(dropna=False).items()},
        "missing_percent": {str(k): float(v) for k,v in cleaned.isna().mean().mul(100).items()},
        "splits": split_summary, "preprocessing": transformed_summary,
        "feature_inputs": [col for col in INPUTS if col in featured],
        "recurrence_note": "Only rows created before the label cutoff and closed at least 30 days before the last observed record, with valid coordinate and category keys, receive labels. Repeat report is not proof of persistent unresolved condition.",
        "split_note": "Training duration/delay rows are purged unless closed by the validation creation boundary. Validation rows are purged unless closed by the test creation boundary. Recurrence requires closure plus 30 days by the next boundary.",
    }
    (OUT / "stage1_summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
