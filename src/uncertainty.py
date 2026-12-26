"""Development-calibrated temporal split-conformal duration intervals."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.advanced_features import ROOT,load_enriched_split

REPORT=ROOT/"reports/optimization"; MODEL=ROOT/"models/final"


def conformal_quantile(residuals, coverage: float) -> float:
    if not 0<coverage<1: raise ValueError("coverage must be between 0 and 1")
    values=np.asarray(residuals,float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all(): raise ValueError("residuals must be a nonempty finite vector")
    rank=min(len(values),math.ceil((len(values)+1)*coverage))
    return float(np.sort(values)[rank-1])


def nonnegative_interval(prediction, radius: float) -> tuple[np.ndarray,np.ndarray]:
    pred=np.maximum(np.asarray(prediction,float).reshape(-1),0)
    if not np.isfinite(radius) or radius<0: raise ValueError("interval radius must be finite and nonnegative")
    lower=np.maximum(pred-radius,0); upper=np.maximum(pred+radius,lower)
    return lower,upper


def calibrate_intervals(model, model_name: str) -> dict:
    """Use validation residuals, separate from training fit, before test freeze."""
    REPORT.mkdir(parents=True,exist_ok=True); MODEL.mkdir(parents=True,exist_ok=True)
    validation=load_enriched_split("resolution_hours","validation")
    prediction=np.maximum(np.asarray(model.predict(validation),float),0)
    actual=validation.resolution_hours.to_numpy(float); residual=np.abs(actual-prediction)
    rows=[]; parameters={}
    for coverage in (.8,.9):
        radius=conformal_quantile(residual,coverage); lower,upper=nonnegative_interval(prediction,radius)
        empirical=float(np.mean((actual>=lower)&(actual<=upper))); width=upper-lower
        parameters[str(int(coverage*100))]={"nominal_coverage":coverage,"radius_hours":radius,"calibration_empirical_coverage":empirical,"mean_width_hours":float(width.mean()),"calibration_rows":len(actual)}
        rows.append({"coverage":coverage,"radius_hours":radius,"empirical_coverage":empirical,"mean_width_hours":float(width.mean()),"sample_size":len(actual)})
    table=pd.DataFrame(rows); table.to_csv(REPORT/"prediction_interval_calibration.csv",index=False)
    frame=validation[["unique_key","complaint_type","borough"]].copy(); frame["actual_hours"]=actual; frame["prediction_hours"]=prediction
    for coverage in (.8,.9):
        entry=parameters[str(int(coverage*100))]; low,high=nonnegative_interval(prediction,entry["radius_hours"]); frame[f"lower_{int(coverage*100)}"]=low; frame[f"upper_{int(coverage*100)}"]=high; frame[f"covered_{int(coverage*100)}"]=(actual>=low)&(actual<=high)
    subgroup=[]
    for group_type in ("complaint_type","borough"):
        for value,part in frame.groupby(group_type,dropna=False):
            if len(part)<50: continue
            row={"group_type":group_type,"group":str(value),"sample_size":len(part)}
            for pct in (80,90): row[f"coverage_{pct}"]=float(part[f"covered_{pct}"].mean()); row[f"mean_width_{pct}_hours"]=float((part[f"upper_{pct}"]-part[f"lower_{pct}"]).mean())
            subgroup.append(row)
    pd.DataFrame(subgroup).to_csv(REPORT/"prediction_interval_subgroups.csv",index=False)
    payload={"model_name":model_name,"method":"split conformal absolute residuals","calibration_partition":"outer chronological validation; model fitted on training only","intervals":parameters,"postprocessing":"point, lower and upper predictions clipped at zero; upper is never below lower","final_test_used":False,"limitations":["Temporal dependence and distribution shift weaken exchangeability assumptions.","Calibration uses a later-period sample and does not guarantee future coverage.","Intervals represent model error on the historical development window."]}
    (REPORT/"prediction_interval_parameters.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    return payload
