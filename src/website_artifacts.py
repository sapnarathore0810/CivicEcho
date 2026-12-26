"""Build privacy-conscious, aggregated Stage 5 integration JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.advanced_features import ROOT

REPORT=ROOT/"reports/final"


def _write(name:str,value):
    path=REPORT/name
    path.write_text(json.dumps(_json_safe(value),indent=2,default=str,allow_nan=False),encoding="utf-8")
    return path


def _json_safe(value):
    if isinstance(value,dict): return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_json_safe(v) for v in value]
    if isinstance(value,np.generic): return _json_safe(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    if value is pd.NA or value is pd.NaT: return None
    return value


def build_website_artifacts()->dict:
    """Aggregate real historical data without writing identifiers or exact points."""
    REPORT.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/"data/processed/cleaned.csv",low_memory=False)
    created=pd.to_datetime(data.created_date,utc=True,errors="coerce")
    aggregates={
        "dataset_summary.json":json.loads((ROOT/"data/processed/stage1_summary.json").read_text(encoding="utf-8")),
        "complaint_category_counts.json":data.complaint_type.value_counts(dropna=False).rename_axis("complaint_type").reset_index(name="count").to_dict("records"),
        "borough_counts.json":data.borough.value_counts(dropna=False).rename_axis("borough").reset_index(name="count").to_dict("records"),
        "monthly_complaint_trends.json":created.dt.tz_convert(None).dt.to_period("M").astype("string").value_counts().sort_index().rename_axis("month").reset_index(name="count").to_dict("records"),
    }
    durations=pd.to_numeric(data.get("resolution_hours"),errors="coerce")
    valid=durations.dropna().clip(lower=0)
    bins=np.array([0,.5,1,2,4,8,24,72,168,720,2160,np.inf],float)
    duration_hist=pd.cut(valid,bins=bins,right=False,include_lowest=True).value_counts(sort=False)
    aggregates["resolution_duration_distribution.json"]={"unit":"hours","bin_edges":[None if not np.isfinite(x) else float(x) for x in bins],"counts":[int(x) for x in duration_hist.to_numpy()],"quantiles_hours":{str(q):float(valid.quantile(q)) for q in (.5,.75,.9,.95,.99)},"valid_rows":int(len(valid))}
    for target in ("delayed","recurrence_30d"):
        if target=="delayed":
            threshold=float(json.loads((ROOT/"data/processed/stage1_summary.json").read_text(encoding="utf-8"))["delay_threshold_hours_training_median"])
            known_duration=durations.dropna(); labels=(known_duration>=threshold).astype(int)
            counts={str(k):int(v) for k,v in labels.value_counts().sort_index().items()}; known_rows=len(labels); unknown_rows=int(durations.isna().sum())
        else:
            counts={str(k):int(v) for k,v in json.loads((ROOT/"data/processed/stage1_summary.json").read_text(encoding="utf-8"))["target_counts"]["recurrence"].items() if k in {"0","1"}}
            known_rows=sum(counts.values()); unknown_rows=int(json.loads((ROOT/"data/processed/stage1_summary.json").read_text(encoding="utf-8"))["target_counts"]["recurrence"]["<NA>"])
        aggregates[f"{target}_distribution.json"]={"known_rows":int(known_rows),"unknown_rows":int(unknown_rows),"class_counts":counts,"positive_rate":float(counts.get("1",0)/known_rows) if known_rows else None,"definition":"Project-defined delayed threshold" if target=="delayed" else "Repeat report within the recurrence labeling window; not proof of unresolved physical issue"}
    if {"latitude","longitude"}.issubset(data.columns):
        lat=pd.to_numeric(data.latitude,errors="coerce"); lon=pd.to_numeric(data.longitude,errors="coerce")
        geo=data.loc[lat.between(40,41)&lon.between(-75,-73),["complaint_type","borough"]].copy()
        geo["latitude_cell"]=np.round(lat.loc[geo.index].to_numpy(float),2)
        geo["longitude_cell"]=np.round(lon.loc[geo.index].to_numpy(float),2)
        cells=geo.groupby(["latitude_cell","longitude_cell"],as_index=False).size().rename(columns={"size":"count"})
        cells=cells.loc[cells["count"]>=5]
        aggregates["approximate_geographic_counts.json"]={"coordinate_precision_degrees":.01,"minimum_cell_count":5,"cells":cells.to_dict("records"),"source_rows_with_valid_coordinates":int(len(geo))}
    for filename,source in (("final_model_summary.json","final_model_summary.json"),("final_model_comparison.json","final_model_comparison.json"),("final_test_metrics.json","final_test_metrics.json"),("feature_importance.json","feature_importance.json")):
        path=REPORT/source
        if path.exists(): aggregates[filename]=json.loads(path.read_text(encoding="utf-8"))
    test_metrics=aggregates.get("final_test_metrics.json",{})
    if test_metrics:
        aggregates["regression_metrics.json"]=test_metrics.get("resolution",{})
        aggregates["delay_metrics.json"]=test_metrics.get("classification",{}).get("delayed",{})
        aggregates["recurrence_metrics.json"]=test_metrics.get("classification",{}).get("recurrence_30d",{})
    subgroup_path=ROOT/"reports/optimization/stage4_validation_subgroups.csv"
    if subgroup_path.exists(): aggregates["subgroup_evaluation.json"]=pd.read_csv(subgroup_path).to_dict("records")
    threshold_files={target:json.loads((ROOT/f"reports/optimization/{target}_calibration_and_threshold.json").read_text(encoding="utf-8")) for target in ("delayed","recurrence_30d")}
    _write("classification_thresholds.json",{target:{"threshold":entry["threshold"],"calibration":entry["selected_calibration"],"objective":entry["threshold_objective"],"final_test_used":entry["final_test_used"]} for target,entry in threshold_files.items()})
    _write("calibration_results.json",{target:entry for target,entry in threshold_files.items()})
    interval_path=ROOT/"reports/optimization/prediction_interval_parameters.json"
    if interval_path.exists(): _write("prediction_interval_results.json",json.loads(interval_path.read_text(encoding="utf-8")))
    for filename,value in aggregates.items(): _write(filename,value)
    return {"artifact_count":len(aggregates)+3,"artifact_directory":str(REPORT),"individual_identifiers_written":False}

