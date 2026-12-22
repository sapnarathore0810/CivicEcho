import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.classification import NumpyBinaryLogistic, PreparedClassifier, _class_resample, audit_classification_inputs
from src.classification_metrics import binary_metrics, multiclass_metrics


def test_binary_metrics_counts_ranking_and_probability_metrics():
    result=binary_metrics([0,0,1,1],[0,1,0,1],[.1,.7,.4,.9],[.1,.7,.4,.9])
    assert (result["true_positives"],result["true_negatives"],result["false_positives"],result["false_negatives"])==(1,1,1,1)
    assert result["balanced_accuracy"]==pytest.approx(.5)
    assert result["roc_auc"]==pytest.approx(.75)
    assert 0<=result["average_precision"]<=1
    assert result["brier_score"]>=0


def test_binary_metrics_reject_probability_outside_unit_interval():
    with pytest.raises(ValueError): binary_metrics([0,1],[0,1],[0,1],[0,1.1])


def test_multiclass_metrics_check_probability_shape_and_row_sums():
    metrics=multiclass_metrics([0,1,2],[0,2,2],[[.8,.1,.1],[.1,.6,.3],[.1,.2,.7]],labels=[0,1,2])
    assert metrics["macro_f1"]>=0 and len(metrics["confusion_matrix"])==3
    with pytest.raises(ValueError): multiclass_metrics([0,1],[0,1],[[.5,.5],[.2,.2]],labels=[0,1])


def test_resampling_modifies_training_indices_only_and_is_reproducible():
    x=np.arange(24,dtype=float).reshape(12,2); y=np.array([0]*9+[1]*3)
    xo,yo,idx=_class_resample(x,y,"random_oversampling")
    assert len(yo)==18 and np.bincount(yo).tolist()==[9,9]
    assert np.array_equal(xo,x[idx]) and np.array_equal(yo,y[idx])
    xo2,yo2,idx2=_class_resample(x,y,"random_oversampling")
    assert np.array_equal(idx,idx2) and np.array_equal(xo,xo2)


def test_prepared_classifier_roundtrip_prediction_and_probability_shape(tmp_path):
    raw=pd.DataFrame({"x":[0.,1.,2.,3.,4.,5.],"y":[0.,1.,2.,3.,4.,5.]})
    prep=StandardScaler().fit(raw); model=LogisticRegression().fit(prep.transform(raw),[0,0,0,1,1,1])
    wrapper=PreparedClassifier(prep,model,["x","y"],{0:"no",1:"yes"},"probability")
    predictions=wrapper.predict(raw); probabilities=wrapper.predict_proba(raw)
    assert predictions.shape==(6,) and set(predictions).issubset({0,1})
    assert probabilities.shape==(6,2) and np.allclose(probabilities.sum(axis=1),1)
    import joblib
    path=tmp_path/"classifier.joblib"; joblib.dump(wrapper,path); loaded=joblib.load(path)
    assert np.array_equal(predictions,loaded.predict(raw))


def test_stage3_input_audit_uses_only_train_and_validation_partitions():
    audit=audit_classification_inputs()
    assert audit["final_test_loaded"] is False
    assert audit["delay_threshold_training_median_hours"]==pytest.approx(6.4833333333)
    assert audit["targets"]["recurrence_30d"]["train_rows"]==28547


def test_numpy_logistic_gd_tracks_loss_and_returns_valid_probabilities():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    y=np.array([0,0,1,1])
    model=NumpyBinaryLogistic(learning_rate=.1,epochs=80).fit(x,y)
    probabilities=model.predict_proba(x)
    assert model.loss_curve_ and np.isfinite(model.loss_curve_).all()
    assert probabilities.shape==(4,2) and np.allclose(probabilities.sum(axis=1),1)
    assert model.predict(x).tolist()==[0,0,1,1]

