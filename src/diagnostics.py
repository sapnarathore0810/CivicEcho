"""Temporal learning curves and validation-only subgroup robustness summaries."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.advanced_features import FEATURES,ROOT,load_enriched_split
from src.classification_metrics import binary_metrics
from src.regression_metrics import calculate_regression_metrics
from src.model_optimization import CategoryMedianRegressor

REPORT=ROOT/"reports/optimization"; FIG=ROOT/"reports/figures/optimization"


def run_temporal_learning_curve(task: str,target: str,model,model_name: str) -> pd.DataFrame:
    train=load_enriched_split(target,"train").sort_values("created_date",kind="stable")
    validation=load_enriched_split(target,"validation"); rows=[]
    sizes=(.25,.5,.75,1.)
    for fraction in sizes:
        subset=train.iloc[:max(100,int(len(train)*fraction))]
        if isinstance(model,CategoryMedianRegressor): candidate=clone(model); input_cols=["complaint_type","borough"]
        else: candidate=clone(model); input_cols=FEATURES
        y=subset[target].to_numpy(float if task=="regression" else int); candidate.fit(subset[input_cols],y)
        if task=="regression":
            prediction=np.maximum(np.asarray(candidate.predict(validation),float),0); metrics=calculate_regression_metrics(validation[target],prediction)
            rows.append({"task":task,"target":target,"model":model_name,"training_fraction":fraction,"training_rows":len(subset),"validation_rows":len(validation),"validation_mae":metrics["mae"],"validation_rmse":metrics["rmse"]})
        else:
            probabilities=candidate.predict_proba(validation[FEATURES])[:,1] if hasattr(candidate,"predict_proba") else None
            scores=probabilities if probabilities is not None else candidate.decision_function(validation[FEATURES])
            prediction=candidate.predict(validation[FEATURES]); metrics=binary_metrics(validation[target],prediction,scores,probabilities)
            rows.append({"task":task,"target":target,"model":model_name,"training_fraction":fraction,"training_rows":len(subset),"validation_rows":len(validation),"validation_average_precision":metrics["average_precision"],"validation_f1":metrics["f1"],"validation_balanced_accuracy":metrics["balanced_accuracy"]})
    table=pd.DataFrame(rows); REPORT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    table.to_csv(REPORT/f"{target}_learning_curve.csv",index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    metric="validation_mae" if task=="regression" else "validation_average_precision"
    fig,ax=plt.subplots(figsize=(7,4.5),facecolor="#FAFAF8"); ax.plot(table.training_rows,table[metric],marker="o",color="#A8C9F0"); ax.set(xlabel="Chronological training rows",ylabel=metric.replace("_"," "),title=f"{target}: temporal learning curve"); fig.tight_layout(); fig.savefig(FIG/f"{target}-learning-curve.png",dpi=180); plt.close(fig)
    return table


def validation_subgroups(models: dict[str,object]) -> pd.DataFrame:
    rows=[]
    for target,model in models.items():
        val=load_enriched_split(target,"validation")
        val=val.copy(); val["month_group"]=val.created_date.dt.strftime("%Y-%m")
        val["missing_location"]=np.where(val.latitude.isna()|val.longitude.isna(),"missing","present")
        val["history_frequency_group"]=pd.cut(val.prior_similar_30d,[-1,0,2,10,np.inf],labels=["0","1-2","3-10","11+"])
        for kind in ("complaint_type","borough","month_group","missing_location","history_frequency_group"):
            for value,part in val.groupby(kind,dropna=False,observed=True):
                if len(part)<20: continue
                pred=model.predict_proba(part[FEATURES])[:,1]; cls=(pred>=.5).astype(int); metrics=binary_metrics(part[target],cls,pred,pred)
                rows.append({"target":target,"group_type":kind,"group":str(value),"sample_size":len(part),"positive_prevalence":float(part[target].mean()),"accuracy":metrics["accuracy"],"balanced_accuracy":metrics["balanced_accuracy"],"precision":metrics["precision"],"recall":metrics["recall"],"f1":metrics["f1"],"brier_score":metrics["brier_score"]})
    output=pd.DataFrame(rows); REPORT.mkdir(parents=True,exist_ok=True); output.to_csv(REPORT/"stage4_validation_subgroups.csv",index=False); return output
