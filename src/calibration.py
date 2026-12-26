"""Chronologically separated probability calibration and threshold selection."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss

from src.advanced_features import FEATURES, ROOT, load_enriched_split
from src.classification_metrics import binary_metrics

REPORT=ROOT/"reports/optimization"; FIG=ROOT/"reports/figures/optimization"; MODEL=ROOT/"models/final"
SEED=42


def _separated_calibration_data(training:pd.DataFrame,validation:pd.DataFrame,target:str):
    data=training.sort_values("created_date",kind="stable").reset_index(drop=True)
    horizon=pd.Timedelta(days=30) if target=="recurrence_30d" else pd.Timedelta(0)
    validation_start=validation.created_date.min(); calibration_start=data.iloc[int(len(data)*.80)].created_date
    base=data.loc[(data.created_date<calibration_start)&((data.closed_date+horizon)<=calibration_start)]
    calibration=data.loc[(data.created_date>=calibration_start)&((data.closed_date+horizon)<=validation_start)]
    if base.empty or calibration[target].nunique()<2: raise ValueError(f"Separated {target} calibration set lacks both classes or base rows")
    if set(base.unique_key)&set(calibration.unique_key): raise AssertionError("Base-fit and calibration rows overlap")
    if not ((base.closed_date+horizon)<=calibration_start).all(): raise AssertionError("Base training labels unavailable at calibration start")
    if not ((calibration.closed_date+horizon)<=validation_start).all(): raise AssertionError("Calibration labels unavailable at validation boundary")
    return base,calibration


def calibrate_and_select_threshold(target: str, estimator, base_name: str) -> tuple[object,dict]:
    if target not in {"delayed","recurrence_30d"}: raise ValueError(target)
    REPORT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True); MODEL.mkdir(parents=True,exist_ok=True)
    train=load_enriched_split(target,"train"); val=load_enriched_split(target,"validation")
    base_fit,calibration=_separated_calibration_data(train,val,target)
    evaluation=val; threshold_data=val
    optimization=pd.read_csv(REPORT/f"{target}_classification_optimization.csv")
    fit_size=int(optimization.loc[optimization.model_name.eq(base_name),"training_rows"].iloc[0])
    if len(base_fit)!=fit_size: raise AssertionError("Calibration base-fit rows differ from the isolated optimization fit partition")
    x_cal=calibration[FEATURES]; y_cal=calibration[target].to_numpy(int)
    x_eval=evaluation[FEATURES]; y_eval=evaluation[target].to_numpy(int)
    candidates={"uncalibrated":estimator}
    methods=["sigmoid"]
    if len(calibration)>=1000 and min(calibration[target].value_counts())>=100: methods.append("isotonic")
    for method in methods:
        calibrated=CalibratedClassifierCV(estimator=FrozenEstimator(estimator),method=method,ensemble="auto")
        calibrated.fit(x_cal,y_cal); candidates[method]=calibrated
    comparison=[]; probabilities={}
    for name,model in candidates.items():
        p=np.asarray(model.predict_proba(x_eval),float)[:,1]; probabilities[name]=p
        pred=(p>=.5).astype(int); m=binary_metrics(y_eval,pred,p,p)
        comparison.append({"target":target,"method":name,"base_model":base_name,"calibration_rows":len(calibration),"calibration_eval_rows":len(evaluation),"calibration_eval_prevalence":float(y_eval.mean()),"brier_score":brier_score_loss(y_eval,p),"log_loss":log_loss(y_eval,np.column_stack([1-p,p]),labels=[0,1]),"average_precision":m["average_precision"],"f1_at_0_5":m["f1"],"balanced_accuracy_at_0_5":m["balanced_accuracy"]})
    table=pd.DataFrame(comparison); selected_row=table.loc[table.method.ne("uncalibrated")].sort_values(["log_loss","brier_score"]).iloc[0] if len(methods)>1 else table.loc[table.method.eq("sigmoid")].iloc[0]
    selected_name=str(selected_row.method); selected=candidates[selected_name]
    p_eval=probabilities[selected_name]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5),facecolor="#FAFAF8"); ax.plot([0,1],[0,1],"--",color="#999",label="perfect calibration")
    for idx,row in table.iterrows():
        p=probabilities[row.method]; fraction,mean=calibration_curve(y_eval,p,n_bins=10,strategy="quantile"); ax.plot(mean,fraction,marker="o",label=row.method,color=["#A8C9F0","#C7B9E8","#A9DCCB"][idx%3])
    ax.set(xlabel="Mean predicted probability",ylabel="Observed positive fraction",title=f"{target} calibration on held-out development block"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/f"{target}-reliability.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5),facecolor="#FAFAF8")
    for idx,(name,p) in enumerate(probabilities.items()): ax.hist(p,bins=24,alpha=.45,label=name,color=["#A8C9F0","#C7B9E8","#A9DCCB"][idx%3])
    ax.set(xlabel="Predicted probability",ylabel="Rows",title=f"{target} validation probability distributions"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/f"{target}-probability-distribution.png",dpi=180); plt.close(fig)
    p_threshold=np.asarray(selected.predict_proba(threshold_data[FEATURES]),float)[:,1]
    y_threshold=threshold_data[target].to_numpy(int)
    threshold_rows=[]
    for threshold in np.round(np.arange(.05,.951,.01),2):
        m=binary_metrics(y_threshold,(p_threshold>=threshold).astype(int),p_threshold,p_threshold)
        threshold_rows.append({"threshold":float(threshold),"precision":m["precision"],"recall":m["recall"],"specificity":m["specificity"],"f1":m["f1"],"f_beta_2":m["f_beta_2"],"balanced_accuracy":m["balanced_accuracy"],"false_positive_rate":m["false_positives"]/max(1,m["false_positives"]+m["true_negatives"]),"false_negative_rate":m["false_negatives"]/max(1,m["false_negatives"]+m["true_positives"]),"true_positives":m["true_positives"],"true_negatives":m["true_negatives"],"false_positives":m["false_positives"],"false_negatives":m["false_negatives"]})
    thresholds=pd.DataFrame(threshold_rows); best_f1=thresholds.f1.max(); ties=thresholds.loc[np.isclose(thresholds.f1,best_f1)]
    chosen=float(ties.iloc[(ties.threshold-.5).abs().argmin()].threshold)
    default=thresholds.loc[thresholds.threshold.eq(.5)].iloc[0].to_dict(); chosen_row=thresholds.loc[thresholds.threshold.eq(chosen)].iloc[0].to_dict()
    comparison_path=REPORT/f"{target}_calibration_comparison.csv"; table.to_csv(comparison_path,index=False)
    thresholds.insert(0,"target",target); thresholds.insert(1,"calibration_method",selected_name); thresholds.insert(2,"base_model",base_name); thresholds.to_csv(REPORT/f"{target}_optimized_thresholds.csv",index=False)
    report={"target":target,"base_model":base_name,"selected_calibration":selected_name,"calibration_method_selection_metric":"lowest log loss on the outer validation partition; Brier score reported","base_fit_rows":len(base_fit),"base_fit_date_end":str(base_fit.created_date.max()),"calibration_rows":len(calibration),"calibration_date_start":str(calibration.created_date.min()),"calibration_date_end":str(calibration.created_date.max()),"calibration_label_available_max":str((calibration.closed_date+(pd.Timedelta(days=30) if target=="recurrence_30d" else pd.Timedelta(0))).max()),"calibration_evaluation_rows":len(evaluation),"calibration_evaluation_partition":"outer validation, disjoint from base and calibration fitting","calibration_evaluation_date_start":str(evaluation.created_date.min()),"calibration_evaluation_date_end":str(evaluation.created_date.max()),"threshold_selection_rows":len(threshold_data),"threshold_selection_partition":"outer validation, development-only","threshold_selection_date_start":str(threshold_data.created_date.min()),"threshold_selection_date_end":str(threshold_data.created_date.max()),"threshold_objective":"maximize F1; break ties by nearest to 0.50","threshold":chosen,"threshold_metrics":chosen_row,"default_0_50_metrics":default,"final_test_used":False}
    (REPORT/f"{target}_calibration_and_threshold.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    joblib.dump(selected,MODEL/f"{target}_calibrated.joblib",compress=3)
    return selected,report
