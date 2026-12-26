"""Freeze development-selected models and every inference rule before test access."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime,timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier

from src.advanced_features import CATEGORICAL,FEATURES,NUMERIC,ROOT,load_enriched_split,write_inference_history_snapshot
from src.calibration import calibrate_and_select_threshold
from src.model_optimization import CategoryMedianRegressor
from src.uncertainty import calibrate_intervals

REPORT=ROOT/"reports/final"; MODEL=ROOT/"models/final"; OPT=ROOT/"reports/optimization"
DELAY_HOURS=6.483333333333333


def shortlisted_models() -> tuple[object,str,dict[str,object],dict[str,str]]:
    """Select candidates by purged training-only temporal CV, before calibration."""
    reg=pd.read_csv(OPT/"regression_optimization_comparison.csv")
    eligible=reg.loc[reg.cv_mae_mean.notna()].copy().sort_values("cv_mae_mean")
    if eligible.empty: raise RuntimeError("Regression temporal CV results are missing")
    cv_best=float(eligible.iloc[0].cv_mae_mean)
    cv_standard_error=float(eligible.iloc[0].cv_mae_std)/np.sqrt(3)
    shortlist=eligible.loc[eligible.cv_mae_mean<=cv_best+cv_standard_error]
    reg_row=shortlist.sort_values(["validation_mae","validation_rmse"]).iloc[0]
    reg_name=str(reg_row.model_name)
    if reg_name in {"global_median","category_median","category_borough_median"}:
        reg_model=joblib.load(ROOT/f"models/optimized/{reg_name}.joblib") if reg_name!="global_median" else float(pd.read_csv(ROOT/"data/processed/resolution_hours_train.csv").resolution_hours.median())
    else:
        reg_model=joblib.load(ROOT/f"models/optimized/{reg_name.lower().replace('-','_')}.joblib")
    classifier_models={}; classifier_names={}
    for target in ("delayed","recurrence_30d"):
        table=pd.read_csv(OPT/f"{target}_classification_optimization.csv").sort_values("cv_average_precision_mean",ascending=False)
        name=str(table.iloc[0].model_name)
        all_models=joblib.load(ROOT/f"models/optimized/{target}_optimization_candidates.joblib")
        classifier_models[target]=all_models[name]; classifier_names[target]=name
    return reg_model,reg_name,classifier_models,classifier_names


def freeze_final_models() -> dict:
    """Create deployment bundles and an immutable pre-test selection manifest."""
    REPORT.mkdir(parents=True,exist_ok=True); MODEL.mkdir(parents=True,exist_ok=True)
    reg_model,reg_name,classifiers,names=shortlisted_models()
    reg_table=pd.read_csv(OPT/"regression_optimization_comparison.csv"); reg_row=reg_table.loc[reg_table.model_name.eq(reg_name)].iloc[0].to_dict()
    reg_eligible=reg_table.loc[reg_table.cv_mae_mean.notna()].copy()
    cv_best=float(reg_eligible.cv_mae_mean.min())
    cv_best_std=float(reg_eligible.loc[reg_eligible.cv_mae_mean.eq(cv_best),"cv_mae_std"].iloc[0])
    regression_shortlist=reg_eligible.loc[reg_eligible.cv_mae_mean<=cv_best+cv_best_std/np.sqrt(3)]
    interval_data=json.loads((OPT/"prediction_interval_parameters.json").read_text(encoding="utf-8"))
    frozen_classifiers={}; class_records={}
    for target in ("delayed","recurrence_30d"):
        calibrated_path=MODEL/f"{target}_calibrated.joblib"
        threshold_report=json.loads((OPT/f"{target}_calibration_and_threshold.json").read_text(encoding="utf-8"))
        calibrated=joblib.load(calibrated_path)
        threshold=float(threshold_report["threshold"])
        bundle={"model":calibrated,"threshold":threshold,"feature_schema":FEATURES,"target":target,"calibration_method":threshold_report["selected_calibration"],"development_history_coverage":{"start":"2023-01-01","end":"2023-09-30"}}
        out=MODEL/("delay_model.joblib" if target=="delayed" else "recurrence_model.joblib"); joblib.dump(bundle,out,compress=3); frozen_classifiers[target]=bundle
        table=pd.read_csv(OPT/f"{target}_classification_optimization.csv"); selected=table.loc[table.model_name.eq(names[target])].iloc[0].to_dict()
        class_records[target]={"model_name":names[target],"parameters":selected["best_parameters"],"cv_average_precision_mean":float(selected["cv_average_precision_mean"]),"cv_average_precision_std":float(selected["cv_average_precision_std"]),"validation_average_precision":float(selected["validation_average_precision"]),"validation_f1_at_0_5":float(selected["validation_f1"]),"validation_balanced_accuracy_at_0_5":float(selected["validation_balanced_accuracy"]),"calibration_method":threshold_report["selected_calibration"],"threshold":threshold,"threshold_objective":"maximum F1 on later chronological validation block; ties nearest to 0.50","threshold_metrics":threshold_report["threshold_metrics"],"calibration_rows":threshold_report["calibration_rows"],"calibration_evaluation_rows":threshold_report["calibration_evaluation_rows"],"threshold_selection_rows":threshold_report["threshold_selection_rows"],"artifact":out.name}
    if isinstance(reg_model,(float,int,np.floating)):
        joblib.dump({"constant_hours":float(reg_model),"model_name":reg_name,"feature_schema":FEATURES},MODEL/"resolution_model.joblib",compress=3)
        model_predictor=reg_model
    else:
        joblib.dump({"model":reg_model,"model_name":reg_name,"feature_schema":FEATURES},MODEL/"resolution_model.joblib",compress=3); model_predictor=reg_model
    interval_data["model_name"]=reg_name
    interval_data["postprocessing"]="clip point prediction and lower interval bound at zero; upper interval bound at least lower"
    (OPT/"prediction_interval_parameters.json").write_text(json.dumps(interval_data,indent=2),encoding="utf-8")
    y_train={target:pd.read_csv(ROOT/f"data/processed/{target}_train.csv")[target].to_numpy(int) for target in ("delayed","recurrence_30d")}
    baseline_models={}
    for target in ("delayed","recurrence_30d"):
        dummy=DummyClassifier(strategy="prior"); dummy.fit(np.zeros((len(y_train[target]),1)),y_train[target]); baseline_models[target]=dummy
        joblib.dump(dummy,MODEL/f"{target}_dummy_prior.joblib",compress=3)
    global_median=float(pd.read_csv(ROOT/"data/processed/resolution_hours_train.csv").resolution_hours.median())
    joblib.dump({"constant_hours":global_median,"model_name":"global_training_median"},MODEL/"global_median_baseline.joblib",compress=3)
    manifest={"manifest_version":1,"frozen_at_utc":datetime.now(timezone.utc).isoformat(),"status":"frozen_before_final_test_evaluation","final_test_accessed":False,
              "dataset":{"source":"NYC 311 historical extract","rows":70333,"created_start":"2023-01-01","created_end":"2023-09-30"},
              "delay_target_threshold_hours":DELAY_HOURS,"feature_schema":FEATURES,"numeric_features":NUMERIC,"categorical_features":CATEGORICAL,
              "feature_engineering":"src.advanced_features.build_advanced_features; strictly prior counts; same-time events excluded; closure aggregates use earlier closures only",
              "resolution":{"model_name":reg_name,"selection_rule":"minimum outer-validation MAE among candidates within one standard error of the best purged-CV MAE","cv_best_mae":cv_best,"one_standard_error_cutoff_mae":cv_best+cv_best_std/np.sqrt(3),"one_standard_error_shortlist":regression_shortlist.model_name.astype(str).tolist(),"cv_mae_mean":float(reg_row["cv_mae_mean"]),"cv_mae_std":float(reg_row["cv_mae_std"]),"validation_mae":float(reg_row["validation_mae"]),"validation_rmse":float(reg_row["validation_rmse"]),"validation_r2":float(reg_row["validation_r2"]),"target_transform":"none","prediction_postprocessing":"nonnegative clip","interval_method":"split conformal absolute residual quantiles","intervals":interval_data["intervals"],"artifact":"resolution_model.joblib"},
              "classification":class_records,"baselines":{"resolution":"global training median; category and category/borough candidates included in optimization table","delay":"DummyClassifier prior fitted on final eligible training partition","recurrence":"DummyClassifier prior fitted on known recurrence training rows"},
              "evaluation_metrics":{"regression":["MAE","MSE","RMSE","R2","MedianAbsoluteError","RMSLE","interval_coverage","interval_width"],"classification":["accuracy","balanced_accuracy","precision","recall","specificity","F1","ROC-AUC","average_precision","Brier","log_loss","confusion_matrix"]},
              "dependencies":{"python":platform.python_version(),"scikit_learn":sklearn.__version__},"model_selection_criteria":"For regression, use the one-standard-error shortlist from purged 3-fold temporal CV and select the lowest outer-validation MAE within that shortlist; fold MAE standard deviations were large and explicitly reported. For classification, rank candidates by purged-fold average precision. Outer validation selects calibration/thresholds and conformal radii. No test results used.",
              "historical_limitations":["History covers 2023-01-01 through 2023-09-30 only; current NYC patterns are not validated.","Initial historical counts are left-censored by the extract start.","Recurrence means another similar report within the existing label definition, not proof of persistence.","Model performance is restricted to Water System and Street Light Condition complaints."]}
    path=MODEL/"model_selection_manifest.json"; path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    digest=hashlib.sha256(path.read_bytes()).hexdigest(); (REPORT/"model_selection_manifest.sha256").write_text(digest+"\n",encoding="ascii")
    (REPORT/"final_model_summary.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    (REPORT/"final_model_comparison.json").write_text(json.dumps({"regression":reg_table.to_dict("records"),"delay":pd.read_csv(OPT/"delayed_classification_optimization.csv").to_dict("records"),"recurrence":pd.read_csv(OPT/"recurrence_30d_classification_optimization.csv").to_dict("records")},indent=2,default=str),encoding="utf-8")
    schema={"required_fields":["complaint_type","borough"],"optional_submission_fields":["created_date","agency","descriptor","open_data_channel_type","incident_zip","council_district","police_precinct","latitude","longitude"],"supported_complaint_types":["WATER SYSTEM","STREET LIGHT CONDITION"],"unknown_optional_categories":"accepted and handled by fitted one-hot encoders","history":"strictly past-only from the historical extract; callers may supply an as-of timestamp","response_fields":["resolution_duration_hours","prediction_interval_80_hours","prediction_interval_90_hours","delay_probability","delay_classification","recurrence_probability","recurrence_classification","local_feature_contributions","model_version","limitations","historical_coverage"]}
    (REPORT/"input_schema.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    limitations={"historical_period":"2023-01-01 to 2023-09-30","categories":["Water System","Street Light Condition"],"recurrence":"repeat similar report proxy, not physical persistence","cold_start":"history before 2023-01-01 unavailable","geography":"coordinates approximate; missing or unseen categories can reduce reliability","calibration":"development calibration only, temporal shift remains","intervals":"historical split-conformal intervals are not guaranteed under temporal dependence or distribution shift","test":"not evaluated until the frozen manifest was saved"}
    (REPORT/"model_limitations.json").write_text(json.dumps(limitations,indent=2),encoding="utf-8")
    manifest["input_schema"]=schema
    train_features=load_enriched_split("resolution_hours","train")
    defaults={}
    for feature in NUMERIC:
        value=pd.to_numeric(train_features[feature],errors="coerce").median()
        defaults[feature]=None if pd.isna(value) else float(value)
    for feature in CATEGORICAL:
        mode=train_features[feature].dropna().astype(str).mode()
        defaults[feature]=str(mode.iloc[0]) if not mode.empty else None
    (MODEL/"inference_defaults.json").write_text(json.dumps(defaults,indent=2),encoding="utf-8")
    history=write_inference_history_snapshot()
    manifest["historical_snapshot"]=history
    path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    digest=hashlib.sha256(path.read_bytes()).hexdigest(); (REPORT/"model_selection_manifest.sha256").write_text(digest+"\n",encoding="ascii")
    (REPORT/"final_model_summary.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    return {"manifest":manifest,"manifest_sha256":digest,"final_test_accessed":False}
