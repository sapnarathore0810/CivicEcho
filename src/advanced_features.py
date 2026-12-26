"""Submission-time features and strict as-of historical aggregates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CREATED = "created_date"
CLOSED = "closed_date"
ID = "unique_key"
NUMERIC = [
    "month_sin", "month_cos", "weekday_sin", "weekday_cos", "hour_sin", "hour_cos",
    "is_weekend", "latitude", "longitude", "history_observed_days", "history_cold_start",
    "prior_similar_count", "prior_similar_7d", "prior_similar_14d", "prior_similar_30d",
    "prior_category_30d", "prior_borough_30d", "prior_city_7d", "prior_city_30d",
    "prior_category_closed_count", "prior_category_mean_resolution_hours",
    "prior_location_closed_count", "prior_location_mean_resolution_hours",
]
CATEGORICAL = [
    "complaint_type", "borough", "agency", "descriptor", "open_data_channel_type",
    "incident_zip", "council_district", "police_precinct", "location_cell", "season",
]
FEATURES = NUMERIC + CATEGORICAL
RAW_REQUIRED = [ID, CREATED, "complaint_type", "borough"]
LIMITATIONS = [
    "Training history begins at 2023-01-01; zero counts before history coverage mean no observed event in the extract, not no historical event.",
    "Available data ends at 2023-09-30 and does not establish current NYC operating patterns.",
    "Coordinate cells are approximate and can combine nearby or separate service locations.",
]


def _strict_prior_counts(times_ns: np.ndarray, windows: tuple[int, ...] = ()) -> tuple[np.ndarray, list[np.ndarray]]:
    right = np.searchsorted(times_ns, times_ns, side="left")
    counts = []
    for days in windows:
        left = np.searchsorted(times_ns, times_ns - pd.Timedelta(days=days).value, side="left")
        counts.append(right - left)
    return right, counts


def _group_prior(data: pd.DataFrame, group_key: pd.Series, windows: tuple[int, ...] = ()) -> tuple[np.ndarray, list[np.ndarray]]:
    created_ns = data[CREATED].astype("int64").to_numpy()
    prior = np.zeros(len(data), dtype=float)
    rolling = [np.zeros(len(data), dtype=float) for _ in windows]
    # Group index arrays are positional because data is reset to a RangeIndex.
    codes = group_key.astype("string").fillna("<MISSING>")
    for _, positions in data.groupby(codes, sort=False, dropna=False).indices.items():
        positions = np.asarray(positions, dtype=int)
        times = created_ns[positions]
        counts, window_counts = _strict_prior_counts(times, windows)
        prior[positions] = counts
        for output, values in zip(rolling, window_counts): output[positions] = values
    return prior, rolling


def _closure_history(data: pd.DataFrame, group_key: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros(len(data), dtype=float)
    means = np.full(len(data), np.nan, dtype=float)
    valid = data[CLOSED].notna() & data["resolution_hours"].notna()
    if not valid.any(): return counts, means
    closed_ns = data[CLOSED].astype("int64").to_numpy()
    created_ns = data[CREATED].astype("int64").to_numpy()
    durations = data["resolution_hours"].to_numpy(float)
    codes = group_key.astype("string").fillna("<MISSING>")
    for _, positions in data.groupby(codes, sort=False, dropna=False).indices.items():
        positions = np.asarray(positions, dtype=int)
        observed = positions[valid.to_numpy()[positions]]
        if not len(observed): continue
        order = np.argsort(closed_ns[observed], kind="stable")
        close_times = closed_ns[observed][order]
        close_durations = durations[observed][order]
        prefix = np.cumsum(close_durations, dtype=float)
        n = np.searchsorted(close_times, created_ns[positions], side="left")
        counts[positions] = n
        nonzero = n > 0
        means[positions[nonzero]] = prefix[n[nonzero] - 1] / n[nonzero]
    return counts, means


def build_advanced_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build raw intake and strictly-past history features in original row order."""
    missing = set(RAW_REQUIRED).difference(raw.columns)
    if missing: raise ValueError(f"Required intake fields missing: {sorted(missing)}")
    data = raw.copy().reset_index(drop=True)
    data[CREATED] = pd.to_datetime(data[CREATED], utc=True, errors="coerce")
    if data[CREATED].isna().any(): raise ValueError("created_date must be present and parseable for every request")
    if CLOSED in data: data[CLOSED] = pd.to_datetime(data[CLOSED], utc=True, errors="coerce")
    if "resolution_hours" not in data:
        if CLOSED in data:
            data["resolution_hours"] = ((data[CLOSED] - data[CREATED]).dt.total_seconds()/3600).where(lambda x:x>=0)
        else: data["resolution_hours"] = np.nan
    for column in ("latitude", "longitude"):
        if column not in data: data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ("borough", "complaint_type", "agency", "agency_name", "descriptor", "open_data_channel_type", "incident_zip", "council_district", "police_precinct"):
        if column not in data: data[column] = pd.NA
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
    data["complaint_type"] = data["complaint_type"].str.upper()
    data["borough"] = data["borough"].str.upper()
    data["incident_zip"] = data["incident_zip"].str.replace(r"\.0$", "", regex=True)
    data["council_district"] = data["council_district"].str.replace(r"\.0$", "", regex=True)
    data["police_precinct"] = data["police_precinct"].str.replace(r"\.0$", "", regex=True)
    created = data[CREATED]
    month = created.dt.month.to_numpy(float); weekday = created.dt.dayofweek.to_numpy(float); hour = created.dt.hour.to_numpy(float) + created.dt.minute.to_numpy(float)/60
    data["month_sin"] = np.sin(2*np.pi*(month-1)/12); data["month_cos"] = np.cos(2*np.pi*(month-1)/12)
    data["weekday_sin"] = np.sin(2*np.pi*weekday/7); data["weekday_cos"] = np.cos(2*np.pi*weekday/7)
    data["hour_sin"] = np.sin(2*np.pi*hour/24); data["hour_cos"] = np.cos(2*np.pi*hour/24)
    data["is_weekend"] = (weekday >= 5).astype(int)
    data["season"] = created.dt.month.map({12:"winter",1:"winter",2:"winter",3:"spring",4:"spring",5:"spring",6:"summer",7:"summer",8:"summer",9:"autumn",10:"autumn",11:"autumn"}).astype("string")
    valid_geo = data.latitude.between(40,41) & data.longitude.between(-75,-73)
    lat_cell = data.latitude.round(3).astype("string"); lon_cell = data.longitude.round(3).astype("string")
    data["location_cell"] = (lat_cell + "," + lon_cell).where(valid_geo, pd.NA)
    data["history_observed_days"] = (created - created.min()).dt.total_seconds()/86400
    data["history_cold_start"] = (data["history_observed_days"] < 30).astype(int)
    sim_key = data["complaint_type"].fillna("<MISSING>") + "|" + data["location_cell"].fillna("<NO_GEO>")
    category_key = data["complaint_type"].fillna("<MISSING>")
    borough_key = data["borough"].fillna("<MISSING>")
    location_key = data["location_cell"].fillna("<NO_GEO>")
    data["prior_similar_count"], similar_windows = _group_prior(data, sim_key, (7,14,30))
    data[["prior_similar_7d","prior_similar_14d","prior_similar_30d"]] = np.column_stack(similar_windows)
    category_prior, category_windows = _group_prior(data, category_key, (30,))
    data["prior_category_30d"] = category_windows[0]
    data["prior_borough_30d"] = _group_prior(data, borough_key, (30,))[1][0]
    city_counts = _strict_prior_counts(created.astype("int64").to_numpy(), (7,30))[1]
    data["prior_city_7d"], data["prior_city_30d"] = city_counts
    data["prior_category_closed_count"], data["prior_category_mean_resolution_hours"] = _closure_history(data, category_key)
    data["prior_location_closed_count"], data["prior_location_mean_resolution_hours"] = _closure_history(data, location_key)
    data.loc[~valid_geo, ["prior_similar_count","prior_similar_7d","prior_similar_14d","prior_similar_30d","prior_location_closed_count","prior_location_mean_resolution_hours"]] = np.nan
    if ID not in data: raise AssertionError("Request key was lost during feature engineering")
    output = data[[ID, CREATED] + FEATURES].copy()
    output[FEATURES] = output[FEATURES].replace([np.inf,-np.inf],np.nan)
    return output


def write_feature_snapshot(raw_path: Path | None = None, output_path: Path | None = None) -> dict:
    raw_path = raw_path or ROOT/"data/processed/cleaned.csv"
    output_path = output_path or ROOT/"data/processed/stage4_features.csv"
    raw = pd.read_csv(raw_path, low_memory=False)
    features = build_advanced_features(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    metadata = {"feature_schema": FEATURES, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
                "row_count": len(features), "date_start": str(features[CREATED].min()), "date_end": str(features[CREATED].max()),
                "history_coverage_start": str(features[CREATED].min()), "history_coverage_end": str(features[CREATED].max()),
                "strictly_past_only": True, "identical_timestamps_excluded": True, "limits": LIMITATIONS}
    (output_path.with_suffix(".metadata.json")).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_enriched_split(target: str, split: str, feature_path: Path | None = None) -> pd.DataFrame:
    if split not in {"train","validation","test"}: raise ValueError("split must be train, validation, or test")
    if target not in {"resolution_hours","delayed","recurrence_30d"}: raise ValueError("unsupported target")
    data_path=ROOT/f"data/processed/{target}_{split}.csv"
    features_path=feature_path or ROOT/"data/processed/stage4_features.csv"
    labels=pd.read_csv(data_path, parse_dates=[CREATED,CLOSED])
    features=pd.read_csv(features_path, parse_dates=[CREATED], low_memory=False)
    merged=labels.merge(features.drop(columns=[CREATED]),on=ID,how="left",validate="one_to_one",suffixes=("","_advanced"))
    if merged[FEATURES].isna().all(axis=1).any(): raise AssertionError("One or more requests were not aligned to advanced features")
    return merged


def write_inference_history_snapshot(raw_path: Path | None = None, output_dir: Path | None = None) -> dict:
    """Write ID-free exact-time event and closure aggregates for as-of inference."""
    raw_path=raw_path or ROOT/"data/processed/cleaned.csv"
    output_dir=output_dir or ROOT/"models/final/historical_snapshot"
    output_dir.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(raw_path,low_memory=False)
    data[CREATED]=pd.to_datetime(data[CREATED],utc=True,errors="coerce")
    data[CLOSED]=pd.to_datetime(data[CLOSED],utc=True,errors="coerce")
    data["complaint_type"]=data.complaint_type.astype("string").str.upper()
    data["borough"]=data.borough.astype("string").str.upper()
    lat=pd.to_numeric(data.latitude,errors="coerce").round(3); lon=pd.to_numeric(data.longitude,errors="coerce").round(3)
    valid=lat.between(40,41)&lon.between(-75,-73)
    data["location_cell"]=(lat.astype("string")+","+lon.astype("string")).where(valid,pd.NA)
    events=data.dropna(subset=[CREATED]).groupby([CREATED,"complaint_type","borough","location_cell"],dropna=False).size().rename("event_count").reset_index()
    duration=((data[CLOSED]-data[CREATED]).dt.total_seconds()/3600).where(lambda x:x>=0)
    closures=data.assign(resolution_hours=duration).dropna(subset=[CLOSED,"resolution_hours"]).groupby([CLOSED,"complaint_type","location_cell"],dropna=False).agg(closed_count=("resolution_hours","size"),duration_sum_hours=("resolution_hours","sum")).reset_index()
    events.to_csv(output_dir/"events_by_time_and_group.csv",index=False); closures.to_csv(output_dir/"closures_by_time_and_group.csv",index=False)
    metadata={"events_rows":len(events),"closure_aggregate_rows":len(closures),"created_coverage_start":str(data[CREATED].min()),"created_coverage_end":str(data[CREATED].max()),"contains_request_ids":False,"location_precision":"latitude/longitude rounded to 3 decimals","same_timestamp_policy":"event counts are stored per exact timestamp; inference includes only timestamps strictly earlier than request time","history_limits":LIMITATIONS}
    (output_dir/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return metadata
