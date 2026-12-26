import numpy as np
import pandas as pd
import pytest

from src.advanced_features import FEATURES, build_advanced_features
from src.temporal_validation import purged_temporal_folds
from src.uncertainty import conformal_quantile, nonnegative_interval
from src.calibration import _separated_calibration_data
from src.website_artifacts import _json_safe


def test_asof_history_excludes_same_time_and_future_events():
    created=pd.to_datetime(["2023-01-01T10:00Z","2023-01-01T10:00Z","2023-01-01T11:00Z","2023-01-08T10:00Z"])
    raw=pd.DataFrame({"unique_key":["a","b","c","d"],"created_date":created,
        "closed_date":created-pd.to_timedelta([1,1,1,1],unit="h"),
        "complaint_type":["WATER SYSTEM"]*4,"borough":["QUEENS"]*4,
        "latitude":[40.7]*4,"longitude":[-73.9]*4,"agency":["DEP"]*4,
        "descriptor":["No Water"]*4,"open_data_channel_type":["PHONE"]*4})
    features=build_advanced_features(raw)
    assert features.prior_similar_count.tolist()==[0,0,2,3]
    assert features.prior_similar_7d.tolist()==[0,0,2,3]
    assert "unique_key" not in FEATURES and "closed_date" not in FEATURES


def test_historical_closure_statistics_use_only_prior_closures():
    raw=pd.DataFrame({"unique_key":["a","b"],"created_date":["2023-01-01T10:00Z","2023-01-02T10:00Z"],
        "closed_date":["2023-01-01T11:00Z","2023-01-03T10:00Z"],"complaint_type":["WATER SYSTEM"]*2,
        "borough":["QUEENS"]*2,"latitude":[40.7]*2,"longitude":[-73.9]*2})
    features=build_advanced_features(raw)
    assert features.prior_category_closed_count.tolist()==[0,1]
    assert features.prior_category_mean_resolution_hours.iloc[1]==pytest.approx(1.0)


def test_purged_temporal_folds_respect_actual_label_availability():
    created=pd.date_range("2023-01-01",periods=30,freq="D",tz="UTC")
    frame=pd.DataFrame({"created_date":created,"closed_date":created-pd.Timedelta(days=2),"resolution_hours":np.arange(30,dtype=float)})
    ordered,folds,summary=purged_temporal_folds(frame,"resolution_hours",3)
    assert len(folds)==3 and len(summary)==3
    for train_idx,val_idx in folds:
        assert ordered.iloc[train_idx].created_date.max()<ordered.iloc[val_idx].created_date.min()
        assert (ordered.iloc[train_idx].closed_date<=ordered.iloc[val_idx].created_date.min()).all()


def test_recurrence_fold_uses_thirty_day_label_horizon():
    created=pd.date_range("2023-01-01",periods=120,freq="D",tz="UTC")
    frame=pd.DataFrame({"created_date":created,"closed_date":created+pd.Timedelta(hours=1),"recurrence_30d":np.arange(len(created))%2})
    ordered,folds,summary=purged_temporal_folds(frame,"recurrence_30d",3)
    assert (ordered.iloc[folds[0][0]].closed_date+pd.Timedelta(days=30)<=ordered.iloc[folds[0][1]].created_date.min()).all()
    assert summary.label_horizon_days.eq(30).all()


def test_conformal_interval_rank_and_nonnegative_postprocessing():
    assert conformal_quantile([1,2,3,4,5],.8)==5
    lower,upper=nonnegative_interval([-3,2],5)
    assert lower.tolist()==[0.,0.] and upper.tolist()==[5.,7.]
    with pytest.raises(ValueError): nonnegative_interval([1],-1)


def test_calibration_rows_are_disjoint_and_labels_available():
    created=pd.date_range("2023-01-01",periods=200,freq="D",tz="UTC")
    frame=pd.DataFrame({"unique_key":[str(i) for i in range(200)],"created_date":created,
        "closed_date":created+pd.Timedelta(hours=1),"recurrence_30d":np.arange(200)%2})
    validation=pd.DataFrame({"created_date":pd.date_range("2023-09-01",periods=20,freq="D",tz="UTC")})
    base,calibration=_separated_calibration_data(frame,validation,"recurrence_30d")
    assert set(base.unique_key).isdisjoint(calibration.unique_key)
    cutoff=frame.iloc[int(len(frame)*.8)].created_date
    assert (base.closed_date+pd.Timedelta(days=30)<=cutoff).all()
    assert (calibration.closed_date+pd.Timedelta(days=30)<=validation.created_date.min()).all()
    assert calibration.recurrence_30d.nunique()==2


def test_aggregate_json_conversion_replaces_nonfinite_and_missing_values():
    assert _json_safe({"a":np.nan,"b":[pd.NA,np.float64(2.)]})=={"a":None,"b":[None,2.]}

