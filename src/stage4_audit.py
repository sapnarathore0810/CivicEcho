"""Pre-selection data and leakage audit; reads no final-test targets or scores."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.advanced_features import CREATED,CLOSED,FEATURES,ROOT
from src.preparation import add_delay_target


def audit_data_integrity() -> dict:
    processed=ROOT/"data/processed"; summary=json.loads((processed/"stage1_summary.json").read_text(encoding="utf-8"))
    result={"final_test_metrics_loaded":False,"final_test_targets_loaded":False,"partition_audit_reads_only_ids_and_dates":True,"targets":{},"delay_threshold_hours":None}
    duration_train=pd.read_csv(processed/"resolution_hours_train.csv",usecols=["unique_key",CREATED,CLOSED,"resolution_hours"],parse_dates=[CREATED,CLOSED])
    threshold=float(duration_train.resolution_hours.median()); result["delay_threshold_hours"]=threshold
    if not np.isclose(threshold,6.483333333333333): raise AssertionError("Corrected eligible-training delay threshold changed")
    for target in ("resolution_hours","delayed","recurrence_30d"):
        parts={}
        for split in ("train","validation","test"):
            fields=["unique_key",CREATED,CLOSED]
            if split!="test": fields.append(target)
            if split!="test" and target=="delayed": fields.append("resolution_hours")
            frame=pd.read_csv(processed/f"{target}_{split}.csv",usecols=fields,parse_dates=[CREATED,CLOSED])
            if frame.unique_key.isna().any() or frame.unique_key.duplicated().any(): raise AssertionError(f"{target} {split} has missing or duplicate keys")
            parts[split]=frame
        key_sets={k:set(v.unique_key) for k,v in parts.items()}
        if key_sets["train"]&key_sets["validation"] or key_sets["train"]&key_sets["test"] or key_sets["validation"]&key_sets["test"]:
            raise AssertionError(f"{target} partition membership overlaps")
        tr,va,te=parts["train"],parts["validation"],parts["test"]
        if not tr[CREATED].max()<va[CREATED].min() or not va[CREATED].max()<=te[CREATED].min(): raise AssertionError(f"{target} partitions are not chronological")
        horizon=pd.Timedelta(days=30) if target=="recurrence_30d" else pd.Timedelta(0)
        if not ((tr[CLOSED]+horizon)<=va[CREATED].min()).all(): raise AssertionError(f"{target} training labels unavailable at validation boundary")
        if not ((va[CLOSED]+horizon)<=te[CREATED].min()).all(): raise AssertionError(f"{target} validation labels unavailable at test boundary")
        if target=="delayed":
            for split in ("train","validation"):
                expected=(parts[split]["resolution_hours"]>threshold).astype(int)
                if not np.array_equal(expected.to_numpy(),parts[split][target].to_numpy(int)): raise AssertionError(f"{split} delay labels disagree with the frozen training median")
        result["targets"][target]={"rows":{key:len(value) for key,value in parts.items()},"date_ranges":{key:{"start":str(value[CREATED].min()),"end":str(value[CREATED].max())} for key,value in parts.items()},"overlap_count":0,"training_label_available_max":str((tr[CLOSED]+horizon).max()),"validation_label_available_max":str((va[CLOSED]+horizon).max()),"test_rows_read_for_partition_integrity_only":len(te)}
    # Existing and enhanced features are aligned by request key; no target, ID, status, or closure field is an input.
    original=pd.read_csv(processed/"features_targets.csv",usecols=["unique_key","prior_similar_count"])
    enhanced=pd.read_csv(processed/"stage4_features.csv",usecols=["unique_key","prior_similar_count"])
    check=original.merge(enhanced,on="unique_key",suffixes=("_original","_stage4"),validate="one_to_one")
    if len(check)!=len(original) or not np.allclose(check.prior_similar_count_original,check.prior_similar_count_stage4,equal_nan=True): raise AssertionError("Historical count changed or misaligned")
    forbidden={"unique_key","created_date","closed_date","resolution_hours","delayed","recurrence_30d","status","agency_name"}
    if forbidden.intersection(FEATURES): raise AssertionError("Leakage fields appear in the Stage 4 schema")
    result["feature_schema"]={"count":len(FEATURES),"names":FEATURES,"forbidden_fields_excluded":True,"historical_count_matches_stage1":True}
    result["dataset"]={"rows":summary["raw_shape"][0],"raw_columns":summary["columns"],"created_min":summary["created_date_min"],"created_max":summary["created_date_max"]}
    result["history_limits"]=["Feature history starts 2023-01-01; early zero counts are cold-start extract counts.","The extract ends 2023-09-30; current NYC patterns are not validated.","No target or performance metrics were read from final test files."]
    out=ROOT/"reports/optimization"; out.mkdir(parents=True,exist_ok=True)
    (out/"data_integrity_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
