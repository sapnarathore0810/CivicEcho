import pandas as pd
import json
from pathlib import Path
import pytest

from src.preparation import add_delay_target, add_input_time_features, add_targets, chronological_splits, clean_records, make_preprocessor
from src.regression_metrics import calculate_regression_metrics


def sample():
    return pd.DataFrame({
        "unique_key": ["a", "b", "c", "d", "e", "f"],
        "created_date": ["2024-01-01T08:00:00Z", "2024-01-02T09:00:00Z", "2024-01-03T10:00:00Z", "2024-03-01T10:00:00Z", "2024-03-02T10:00:00Z", "2024-05-01T10:00:00Z"],
        "closed_date": ["2024-01-01T12:00:00Z", "2024-01-03T09:00:00Z", "2024-01-04T10:00:00Z", "2024-03-02T10:00:00Z", "2024-03-03T10:00:00Z", "2024-05-02T10:00:00Z"],
        "complaint_type": ["POTHOLE"] * 6,
        "borough": ["QUEENS", "QUEENS", "BRONX", "BRONX", "BROOKLYN", "MANHATTAN"],
        "latitude": [40.7] * 6,
        "longitude": [-73.9] * 6,
    })


def test_cleaning_invalid_negative_and_duplicates():
    data = sample()
    data.loc[1, "closed_date"] = "2024-01-01T07:00:00Z"
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    cleaned = clean_records(data)
    assert len(cleaned) == 6
    assert pd.isna(cleaned.loc[cleaned.unique_key == "b", "resolution_hours"]).all()


def test_recurrence_needs_observable_window_and_similar_report():
    data = add_targets(clean_records(sample()), "2024-05-15T00:00:00Z")
    # a has b reported within 30 days after a closure
    assert data.loc[data.unique_key == "a", "recurrence_30d"].item() == 1
    # final request does not have 30 days of follow-up
    assert pd.isna(data.loc[data.unique_key == "f", "recurrence_30d"].item())


def test_time_features_only_count_prior_events():
    featured = add_input_time_features(clean_records(sample()))
    assert featured.iloc[0].prior_similar_count == 0
    assert featured.iloc[1].prior_similar_count == 1


def test_chronological_split_boundaries():
    data = add_input_time_features(clean_records(sample()))
    train, validation, test = chronological_splits(data, "resolution_hours")
    assert train.created_date.max() < validation.created_date.min()
    assert validation.created_date.max() < test.created_date.min()
    assert train.closed_date.max() <= validation.created_date.min()
    assert validation.closed_date.max() <= test.created_date.min()
    assert set(train.unique_key).isdisjoint(set(validation.unique_key))
    assert set(train.unique_key).isdisjoint(set(test.unique_key))
    assert set(validation.unique_key).isdisjoint(set(test.unique_key))


def test_model_inputs_exclude_ids_and_post_submission_fields():
    from src.build_stage1 import INPUTS
    forbidden = {"unique_key", "closed_date", "status", "resolution_hours", "delayed", "recurrence_30d"}
    assert forbidden.isdisjoint(INPUTS)


def test_negative_duration_is_not_a_valid_target():
    data = clean_records(sample())
    assert (data.resolution_hours.dropna() >= 0).all()


def test_delay_threshold_uses_only_final_eligible_training_keys():
    data = clean_records(sample())
    train, _, _ = chronological_splits(data, "resolution_hours")
    labeled, threshold = add_delay_target(data, training_keys=set(train.unique_key))
    assert threshold == pytest.approx(train.resolution_hours.median())
    assert labeled.loc[labeled.resolution_hours.notna(), "delayed"].tolist() == (labeled.loc[labeled.resolution_hours.notna(), "resolution_hours"] > threshold).astype(int).tolist()


def test_features_count_only_prior_rows():
    data = add_input_time_features(clean_records(sample()))
    assert data.loc[data.unique_key == "a", "prior_similar_count"].item() == 0
    assert data.loc[data.unique_key == "b", "prior_similar_count"].item() == 1
    assert data.loc[data.unique_key == "c", "prior_similar_count"].item() == 2


def test_same_timestamp_reports_do_not_count_each_other():
    data = sample().iloc[:2].copy()
    data["created_date"] = "2024-01-01T08:00:00Z"
    featured = add_input_time_features(clean_records(data))
    assert featured.prior_similar_count.tolist() == [0, 0]


def test_preprocessor_fits_and_removes_missing_values():
    data = add_input_time_features(clean_records(sample()))
    train, validation, test = chronological_splits(data, "resolution_hours")
    preprocessor = make_preprocessor(["month", "prior_similar_count"], ["complaint_type", "borough"])
    train_x = preprocessor.fit_transform(train)
    validation_x = preprocessor.transform(validation)
    test_x = preprocessor.transform(test)
    assert train_x.shape[1] == validation_x.shape[1] == test_x.shape[1]
    assert not pd.isna(train_x).any()
    assert not pd.isna(validation_x).any()
    assert not pd.isna(test_x).any()


def test_recurrence_split_has_label_availability_gaps():
    data = add_targets(clean_records(sample()), "2024-05-15T00:00:00Z")
    train, validation, test = chronological_splits(data, "recurrence_30d")
    if len(validation):
        assert (train.closed_date + pd.Timedelta(days=30) <= validation.created_date.min()).all()
    if len(test):
        assert (validation.closed_date + pd.Timedelta(days=30) <= test.created_date.min()).all()


def test_download_metadata_matches_real_csv_when_present():
    root = Path(__file__).resolve().parents[1]
    csv_path = root / "data/raw/nyc_311_sample.csv"
    metadata_path = csv_path.with_suffix(".metadata.json")
    if not csv_path.exists() or not metadata_path.exists():
        return
    raw = pd.read_csv(csv_path, low_memory=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert raw.shape == (metadata["records_downloaded"], metadata["columns_downloaded"])
    assert raw.columns.tolist() == metadata["column_names"]
    assert raw.unique_key.is_unique


def test_regression_metric_calculation_handles_zero_actual_for_mape():
    result = calculate_regression_metrics([0, .5, 1, 2], [0, .4, 2, 1], n_features=1)
    assert result["mae"] == pytest.approx(.525)
    assert result["mse"] == pytest.approx(.5025)
    assert result["r2"] == pytest.approx(1 - 2.01/2.1875)
    assert result["mape_sample_size"] == 2
    assert result["mape_percent_actual_at_least_one_hour"] == pytest.approx(75.0)


def test_metrics_reject_mismatched_or_nonfinite_predictions():
    with pytest.raises(ValueError):
        calculate_regression_metrics([1, 2], [1])
    with pytest.raises(ValueError):
        calculate_regression_metrics([1, 2], [1, float("nan")])


def test_stage1_audit_confirms_label_cutoffs_without_loading_test():
    from src.regression import audit_stage1_partitions
    result = audit_stage1_partitions()
    assert result["final_test_loaded"] is False
    for details in result["targets"].values():
        assert pd.Timestamp(details["max_train_label_available_at"]) <= pd.Timestamp(details["validation_created_min"])


def test_prediction_wrapper_serializes_and_is_reproducible(tmp_path):
    import joblib
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from src.regression import PreparedRegressor
    x = pd.DataFrame({"value": [0.0, 1.0, 2.0]})
    scaler = StandardScaler().fit(x)
    model = LinearRegression().fit(scaler.transform(x), [1, 3, 5])
    wrapped = PreparedRegressor(scaler, model, ["value"])
    expected = wrapped.predict(x)
    file_path = tmp_path / "regression.joblib"
    joblib.dump(wrapped, file_path)
    loaded = joblib.load(file_path)
    assert loaded.predict(x) == pytest.approx(expected)
    assert pd.notna(expected).all()


def test_regression_preprocessor_statistics_come_from_training_only():
    from src.regression import NUMERIC, load_regression_data
    data = load_regression_data()
    numeric_pipe = data.preprocessor.named_transformers_["numeric"]
    imputed_train = data.train[NUMERIC].fillna(data.train[NUMERIC].median())
    assert numeric_pipe.named_steps["scaler"].mean_ == pytest.approx(imputed_train.mean().to_numpy())


def test_saved_regression_artifact_prediction_is_finite_and_repeatable():
    import joblib
    from src.regression import MODEL_DIR, PROCESSED
    artifact_path = MODEL_DIR / "multiple_linear.joblib"
    if not artifact_path.exists():
        pytest.skip("Stage 2 regression artifact has not been trained yet")
    model = joblib.load(artifact_path)
    validation = pd.read_csv(PROCESSED / "resolution_hours_validation.csv").head(20)
    first = model.predict(validation)
    second = model.predict(validation)
    assert len(first) == len(validation)
    assert pd.notna(first).all()
    assert first == pytest.approx(second)
