"""Leakage-aware Stage 1 helpers for NYC 311 records."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CREATED = "created_date"
CLOSED = "closed_date"
CATEGORY = "complaint_type"
LAT = "latitude"
LON = "longitude"


def clean_records(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize selected types and remove exact duplicate keys.

    Invalid or negative duration is recorded as missing, never clipped into a
    plausible value. Unusually large positive durations are retained.
    """
    data = raw.copy()
    for name in (CREATED, CLOSED):
        if name in data:
            data[name] = pd.to_datetime(data[name], errors="coerce", utc=True)
    for name in (LAT, LON):
        if name in data:
            data[name] = pd.to_numeric(data[name], errors="coerce")
    if "unique_key" in data:
        data = data.drop_duplicates(subset="unique_key", keep="first")
    else:
        data = data.drop_duplicates()
    if CATEGORY in data:
        data[CATEGORY] = data[CATEGORY].astype("string").str.strip().str.upper().replace("", pd.NA)
    if "borough" in data:
        data["borough"] = data["borough"].astype("string").str.strip().str.upper().replace("", pd.NA)
    if CREATED in data and CLOSED in data:
        hours = (data[CLOSED] - data[CREATED]).dt.total_seconds() / 3600
        data["resolution_hours"] = hours.where(hours >= 0)
    return data.sort_values(CREATED, kind="stable").reset_index(drop=True)


def add_input_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features and strictly prior recurrence-history counts.

    Coordinate cells are rounded to 3 decimals (roughly neighborhood-scale,
    with location error possible). The rolling count excludes the current row.
    """
    result = data.copy().sort_values(CREATED, kind="stable")
    created = result[CREATED]
    result["month"] = created.dt.month
    result["day_of_week"] = created.dt.dayofweek
    result["hour"] = created.dt.hour
    result["is_weekend"] = (created.dt.dayofweek >= 5).astype("Int64")
    result["season"] = created.dt.month.map({12:"winter",1:"winter",2:"winter",3:"spring",4:"spring",5:"spring",6:"summer",7:"summer",8:"summer",9:"autumn",10:"autumn",11:"autumn"}).astype("string")
    required = {CATEGORY, LAT, LON}
    if required.issubset(result.columns):
        result["location_cell"] = result[LAT].round(3).astype("string") + "," + result[LON].round(3).astype("string")
        result.loc[result[LAT].isna() | result[LON].isna(), "location_cell"] = pd.NA
        keys = result[CATEGORY].astype("string") + "|" + result["location_cell"].astype("string")
        # Rank with method='min' so requests sharing a timestamp do not count
        # one another as historical reports. Only strictly earlier events do.
        result["prior_similar_count"] = result[CREATED].groupby(keys, dropna=False).rank(method="min").sub(1)
        result.loc[result["location_cell"].isna(), "prior_similar_count"] = pd.NA
    return result


def add_targets(data: pd.DataFrame, observation_end: str | pd.Timestamp,
                label_end_exclusive: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Create duration and recurrence labels with incomplete follow-up as NA."""
    result = data.copy()
    if "resolution_hours" not in result:
        result = clean_records(result)
    end = pd.Timestamp(observation_end)
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")
    result["delay_eligible"] = result["resolution_hours"].notna()
    # Recurrence identity requires both category and usable coordinates.
    eligible_key = result[CATEGORY].notna() & result[LAT].between(40, 41) & result[LON].between(-75, -73)
    cells = result[LAT].round(3).astype("string") + "," + result[LON].round(3).astype("string")
    keys = result[CATEGORY].astype("string") + "|" + cells
    result["recurrence_30d"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    closed = result[CLOSED]
    complete = closed.notna() & ((closed + pd.Timedelta(days=30)) <= end) & eligible_key
    if label_end_exclusive is not None:
        label_end = pd.Timestamp(label_end_exclusive)
        if label_end.tzinfo is None:
            label_end = label_end.tz_localize("UTC")
        complete &= result[CREATED] < label_end
    # Search later reports after closure, same category and rounded location.
    ordered = result.sort_values(CREATED, kind="stable")
    ordered_keys = (ordered[CATEGORY].astype("string") + "|" + (ordered[LAT].round(3).astype("string") + "," + ordered[LON].round(3).astype("string")))
    grouped_times = {key: group[CREATED].astype("int64").to_numpy() for key, group in ordered.groupby(ordered_keys, sort=False)}
    for idx in result.index[complete]:
        times = grouped_times.get(keys.loc[idx])
        if times is None:
            result.at[idx, "recurrence_30d"] = 0
            continue
        closure_ns = result.at[idx, CLOSED].value
        left = np.searchsorted(times, closure_ns, side="right")
        right = np.searchsorted(times, closure_ns + pd.Timedelta(days=30).value, side="right")
        result.at[idx, "recurrence_30d"] = int(right > left)
    return result


def chronological_splits(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split 60/20/20 by creation time and purge labels unknown at each cutoff."""
    eligible = data.dropna(subset=[target, CREATED]).sort_values(CREATED).copy()
    n = len(eligible)
    if n < 3:
        raise ValueError("At least three eligible rows are required")
    first, second = int(n * .60), int(n * .80)
    train, validation, test = eligible.iloc[:first].copy(), eligible.iloc[first:second].copy(), eligible.iloc[second:].copy()
    if target in {"resolution_hours", "delayed", "recurrence_30d"}:
        # Duration and delay labels become available at closure. Recurrence
        # labels require the entire 30-day window after closure.
        label_horizon = pd.Timedelta(days=30) if target == "recurrence_30d" else pd.Timedelta(0)
        validation_start, test_start = validation[CREATED].min(), test[CREATED].min()
        train = train.loc[(train[CLOSED] + label_horizon) <= validation_start]
        validation = validation.loc[(validation[CLOSED] + label_horizon) <= test_start]
    return train, validation, test


def add_delay_target(data: pd.DataFrame, training_end: str | pd.Timestamp | None = None,
                     training_keys: set[str] | None = None) -> tuple[pd.DataFrame, float]:
    """Use only eligible training durations for the project-defined cutoff."""
    result = data.copy()
    if training_keys is not None:
        training_mask = result["unique_key"].isin(training_keys)
    elif training_end is not None:
        cutoff = pd.Timestamp(training_end)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        training_mask = result[CREATED] < cutoff
    else:
        raise ValueError("Provide the final eligible training keys or a training boundary")
    training = result.loc[training_mask & result["resolution_hours"].notna(), "resolution_hours"]
    if training.empty:
        raise ValueError("No closed records are available before the training cutoff")
    threshold = float(training.median())
    result["delayed"] = (result["resolution_hours"] > threshold).astype("Int64")
    result.loc[result["resolution_hours"].isna(), "delayed"] = pd.NA
    return result, threshold


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Build train-fit imputation, scaling, and one-hot preprocessing."""
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    category_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", category_pipe, categorical)], remainder="drop")
