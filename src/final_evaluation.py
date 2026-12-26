"""One-time frozen final test evaluation; no fitting, search, or threshold changes."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve

from src.advanced_features import FEATURES,ROOT,load_enriched_split
from src.classification_metrics import binary_metrics
from src.regression_metrics import calculate_regression_metrics
from src.uncertainty import nonnegative_interval

REPORT=ROOT/"reports/final"; FIG=ROOT/"reports/figures/final"; MODEL=ROOT/"models/final"


def evaluate_frozen_split(split: str="validation",include_scores: bool=False) -> dict:
    """Internal pre-test smoke evaluation used to exercise frozen inference code."""
    if split not in {"validation","test"}: raise ValueError(split)
    manifest_path=MODEL/"model_selection_manifest.json"
    if not manifest_path.exists(): raise RuntimeError("Final model manifest must be frozen before evaluation")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status")!="frozen_before_final_test_evaluation": raise RuntimeError("Model selection manifest is not frozen")
    duration=load_enriched_split("resolution_hours",split)
    regression=joblib.load(MODEL/"resolution_model.joblib")
    if "constant_hours" in regression: prediction=np.full(len(duration),float(regression["constant_hours"]))
    else: prediction=np.asarray(regression["model"].predict(duration[FEATURES]),float)
    raw_prediction=prediction.copy(); prediction=np.maximum(prediction,0)
    intervals=manifest["resolution"]["intervals"]
    interval_result={}
    for key in ("80","90"):
        low,high=nonnegative_interval(prediction,float(intervals[key]["radius_hours"]))
        actual=duration.resolution_hours.to_numpy(float)
        interval_result[key]={"coverage":float(np.mean((actual>=low)&(actual<=high))),"mean_width_hours":float(np.mean(high-low)),"sample_size":len(actual)}
    reg_metrics=calculate_regression_metrics(duration.resolution_hours,prediction)
    reg_metrics.update({"raw_negative_predictions":int((raw_prediction<0).sum()),"postprocessed_negative_predictions":int((prediction<0).sum()),"prediction_intervals":interval_result,"sample_size":len(duration)})
    global_baseline=joblib.load(MODEL/"global_median_baseline.joblib")["constant_hours"]
    category_borough=joblib.load(ROOT/"models/optimized/category_borough_median.joblib")
    global_prediction=np.full(len(duration),global_baseline); group_prediction=np.maximum(category_borough.predict(duration[["complaint_type","borough"]]),0)
    reg_metrics["global_median_baseline"]={"mae":calculate_regression_metrics(duration.resolution_hours,global_prediction)["mae"],"rmse":calculate_regression_metrics(duration.resolution_hours,global_prediction)["rmse"]}
    reg_metrics["category_borough_median_baseline"]={"mae":calculate_regression_metrics(duration.resolution_hours,group_prediction)["mae"],"rmse":calculate_regression_metrics(duration.resolution_hours,group_prediction)["rmse"]}
    out={"split":split,"resolution":reg_metrics,"classification":{}}
    aggregate_scores={}
    for target,key in (("delayed","delay"),("recurrence_30d","recurrence")):
        data=load_enriched_split(target,split); bundle=joblib.load(MODEL/f"{key}_model.joblib")
        prob=bundle["model"].predict_proba(data[FEATURES])[:,1]; threshold=float(bundle["threshold"]); pred=(prob>=threshold).astype(int)
        metrics=binary_metrics(data[target],pred,prob,prob); metrics.update({"sample_size":len(data),"threshold":threshold,"class_counts":{str(k):int(v) for k,v in data[target].value_counts().sort_index().items()},"confusion_matrix":confusion_matrix(data[target],pred,labels=[0,1]).tolist(),"calibration_method":bundle["calibration_method"]})
        baseline=joblib.load(MODEL/f"{target}_dummy_prior.joblib"); baseline_prob=baseline.predict_proba(np.zeros((len(data),1)))[:,1]; baseline_metrics=binary_metrics(data[target],(baseline_prob>=.5).astype(int),baseline_prob,baseline_prob)
        metrics["dummy_prior_baseline"]={k:baseline_metrics[k] for k in ("accuracy","balanced_accuracy","f1","roc_auc","average_precision","brier_score","log_loss")}
        out["classification"][target]=metrics
        if include_scores: aggregate_scores[target]=pd.DataFrame({"y_true":data[target].to_numpy(int),"probability":prob})
    if include_scores: out["_aggregate_scores"]=aggregate_scores
    return out


def _save_final_figures(metrics:dict):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    cls=metrics["classification"]
    for target,row in cls.items():
        cm=np.asarray(row["confusion_matrix"])
        fig,ax=plt.subplots(figsize=(5,4),facecolor="#FAFAF8"); ax.imshow(cm,cmap="PuBu"); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Class 0","Class 1"],yticklabels=["Class 0","Class 1"],xlabel="Predicted",ylabel="Actual",title=f"{target}: frozen test confusion matrix")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
        fig.tight_layout(); fig.savefig(FIG/f"{target}-test-confusion.png",dpi=180); plt.close(fig)
        scores=pd.read_csv(ROOT/f"reports/final/{target}_test_aggregate_scores.csv")
        y=scores.y_true.to_numpy(int); p=scores.probability.to_numpy(float); fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p)
        fig,axs=plt.subplots(1,2,figsize=(10,4),facecolor="#FAFAF8"); axs[0].plot(fpr,tpr,color="#A8C9F0"); axs[0].plot([0,1],[0,1],"--",color="#999"); axs[1].plot(recall,precision,color="#C7B9E8"); axs[1].axhline(y.mean(),ls="--",color="#999"); axs[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC"); axs[1].set(xlabel="Recall",ylabel="Precision",title="Precision-recall"); fig.suptitle(f"{target}: frozen final test"); fig.tight_layout(); fig.savefig(FIG/f"{target}-test-roc-pr.png",dpi=180); plt.close(fig)
        values=[row["average_precision"],row["dummy_prior_baseline"]["average_precision"]]
        fig,ax=plt.subplots(figsize=(6,4),facecolor="#FAFAF8"); ax.bar(["Selected","Dummy prior"],values,color=["#A8C9F0","#F2C6B8"]); ax.set(ylim=(0,1),ylabel="Average precision",title=f"{target}: final test versus frozen baseline"); fig.tight_layout(); fig.savefig(FIG/f"{target}-test-baseline-comparison.png",dpi=180); plt.close(fig)
    reg=metrics["resolution"]
    fig,ax=plt.subplots(figsize=(7,4.5),facecolor="#FAFAF8"); ax.bar(["MAE","RMSE","Median AE"],[reg["mae"],reg["rmse"],reg["median_absolute_error"]],color=["#A8C9F0","#C7B9E8","#A9DCCB"]); ax.set(ylabel="Hours",title="Frozen final test duration errors"); fig.tight_layout(); fig.savefig(FIG/"resolution-test-errors.png",dpi=180); plt.close(fig)


def evaluate_final_test_once() -> dict:
    """Evaluate the three frozen systems and baselines exactly once."""
    REPORT.mkdir(parents=True,exist_ok=True)
    event_path=REPORT/"final_test_event.json"
    if event_path.exists(): raise RuntimeError("A final test evaluation event is already recorded; do not rerun test evaluation")
    manifest_path=MODEL/"model_selection_manifest.json"
    if not manifest_path.exists(): raise RuntimeError("Freeze all models and inference rules before final test access")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status")!="frozen_before_final_test_evaluation" or manifest.get("final_test_accessed") is not False: raise RuntimeError("Frozen manifest status is invalid")
    digest=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    # No tuning, fitting, calibration, or threshold selection occurs below.
    result=evaluate_frozen_split("test",include_scores=True)
    aggregate_scores=result.pop("_aggregate_scores")
    result["final_test_accessed"]=True; result["manifest_sha256"]=digest; result["evaluated_at_utc"]=datetime.now(timezone.utc).isoformat()
    for target,metrics in result["classification"].items():
        # Aggregate scores contain no request identifiers or row-level features.
        aggregate_scores[target].to_csv(REPORT/f"{target}_test_aggregate_scores.csv",index=False)
    (REPORT/"final_test_metrics.json").write_text(json.dumps(result,indent=2,default=str),encoding="utf-8")
    for target in ("delayed","recurrence_30d"):
        (REPORT/f"{target}_test_metrics.json").write_text(json.dumps(result["classification"][target],indent=2),encoding="utf-8")
    (REPORT/"resolution_test_metrics.json").write_text(json.dumps(result["resolution"],indent=2),encoding="utf-8")
    _save_final_figures(result)
    event={"event":"one_time_frozen_final_test_evaluation","manifest_sha256":digest,"evaluated_at_utc":result["evaluated_at_utc"],"sample_sizes":{"resolution":result["resolution"]["sample_size"],"delayed":result["classification"]["delayed"]["sample_size"],"recurrence_30d":result["classification"]["recurrence_30d"]["sample_size"]},"selection_or_tuning_after_test":False}
    event_path.write_text(json.dumps(event,indent=2),encoding="utf-8")
    return result
