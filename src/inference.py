"""Notebook-independent historical demonstration inference for Stage 5 integration."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.advanced_features import (CATEGORICAL,CREATED,FEATURES,NUMERIC,ROOT,
                                   build_advanced_features)
from src.uncertainty import nonnegative_interval


class HistoricalFeatureLookup:
    """ID-free, exact-time aggregate history with strict before-time queries."""
    def __init__(self, snapshot_dir: Path):
        self.events=pd.read_csv(snapshot_dir/"events_by_time_and_group.csv",parse_dates=[CREATED],low_memory=False)
        self.closures=pd.read_csv(snapshot_dir/"closures_by_time_and_group.csv",parse_dates=["closed_date"],low_memory=False)
        meta=json.loads((snapshot_dir/"metadata.json").read_text(encoding="utf-8"))
        self.history_start=pd.Timestamp(meta["created_coverage_start"])
        self.history_end=pd.Timestamp(meta["created_coverage_end"])

    @staticmethod
    def _events_count(data: pd.DataFrame, mask: pd.Series, timestamp: pd.Timestamp, days: int | None=None) -> float:
        eligible=data.loc[mask & (data[CREATED]<timestamp)]
        if days is not None: eligible=eligible.loc[eligible[CREATED]>=timestamp-pd.Timedelta(days=days)]
        return float(eligible.event_count.sum())

    def features_for(self, request: dict[str,Any]) -> tuple[pd.DataFrame,dict]:
        category=str(request["complaint_type"]).strip().upper(); borough=str(request["borough"]).strip().upper()
        created=pd.Timestamp(request.get("created_date",pd.Timestamp.now(tz="UTC")))
        created=created.tz_localize("UTC") if created.tzinfo is None else created.tz_convert("UTC")
        raw={"unique_key":"<PREDICTION>",CREATED:created,"complaint_type":category,"borough":borough,
             "agency":request.get("agency"),"descriptor":request.get("descriptor"),"open_data_channel_type":request.get("open_data_channel_type"),
             "incident_zip":request.get("incident_zip"),"council_district":request.get("council_district"),"police_precinct":request.get("police_precinct"),
             "latitude":request.get("latitude"),"longitude":request.get("longitude"),"closed_date":pd.NaT}
        one=pd.DataFrame([raw]); base=build_advanced_features(one).iloc[0].to_dict()
        lat=pd.to_numeric(pd.Series([request.get("latitude")]),errors="coerce").iloc[0]; lon=pd.to_numeric(pd.Series([request.get("longitude")]),errors="coerce").iloc[0]
        location=f"{round(float(lat),3)},{round(float(lon),3)}" if pd.notna(lat) and pd.notna(lon) and 40<=lat<=41 and -75<=lon<=-73 else None
        event=self.events
        cat=event.complaint_type.fillna("<MISSING>").astype(str).eq(category)
        bor=event.borough.fillna("<MISSING>").astype(str).eq(borough)
        cell=event.location_cell.fillna("<NO_GEO>").astype(str).eq(location or "<NO_GEO>")
        base["prior_similar_count"]=np.nan if location is None else self._events_count(event,cat&cell,created)
        for days in (7,14,30): base[f"prior_similar_{days}d"]=np.nan if location is None else self._events_count(event,cat&cell,created,days)
        base["prior_category_30d"]=self._events_count(event,cat,created,30)
        base["prior_borough_30d"]=self._events_count(event,bor,created,30)
        base["prior_city_7d"]=self._events_count(event,pd.Series(True,index=event.index),created,7)
        base["prior_city_30d"]=self._events_count(event,pd.Series(True,index=event.index),created,30)
        closures=self.closures; prior=closures.loc[closures.closed_date<created]
        cat_close=prior.loc[prior.complaint_type.fillna("<MISSING>").astype(str).eq(category)]
        base["prior_category_closed_count"]=float(cat_close.closed_count.sum())
        base["prior_category_mean_resolution_hours"]=float(cat_close.duration_sum_hours.sum()/cat_close.closed_count.sum()) if cat_close.closed_count.sum() else np.nan
        if location is None:
            base["prior_location_closed_count"]=np.nan; base["prior_location_mean_resolution_hours"]=np.nan
        else:
            loc_close=prior.loc[prior.complaint_type.fillna("<MISSING>").astype(str).eq(category)&prior.location_cell.astype(str).eq(location)]
            base["prior_location_closed_count"]=float(loc_close.closed_count.sum())
            base["prior_location_mean_resolution_hours"]=float(loc_close.duration_sum_hours.sum()/loc_close.closed_count.sum()) if loc_close.closed_count.sum() else np.nan
        frame=pd.DataFrame([base])[FEATURES]
        mode="historical_replay" if created<=self.history_end else "historical_demonstration"
        if created<self.history_start: mode="historical_cold_start"
        info={"mode":mode,"history_start":str(self.history_start),"history_end":str(self.history_end),"as_of":str(created),"strictly_past_only":True,"same_timestamp_events_excluded":True}
        return frame,info


class CivicEchoPredictor:
    def __init__(self, model_dir: Path | None=None):
        self.model_dir=model_dir or ROOT/"models/final"
        self.manifest=json.loads((self.model_dir/"model_selection_manifest.json").read_text(encoding="utf-8"))
        self.regression=joblib.load(self.model_dir/"resolution_model.joblib")
        self.delay=joblib.load(self.model_dir/"delay_model.joblib")
        self.recurrence=joblib.load(self.model_dir/"recurrence_model.joblib")
        self.lookup=HistoricalFeatureLookup(self.model_dir/"historical_snapshot")
        self.defaults=json.loads((self.model_dir/"inference_defaults.json").read_text(encoding="utf-8"))
        reports_dir=Path(os.getenv("CIVICECHO_REPORTS_DIR",ROOT/"reports/final"))
        importance_path=reports_dir/"feature_importance.json"
        self.importance=json.loads(importance_path.read_text(encoding="utf-8")) if importance_path.exists() else {}

    def _local_counterfactuals(self,frame: pd.DataFrame,target: str,model) -> list[dict]:
        fields=self.importance.get(target,{}).get("top_features",[])[:8]
        if not fields: fields=["complaint_type","borough","hour_sin","prior_similar_30d"]
        def output(one):
            if target=="resolution_hours":
                return float(self.regression["constant_hours"] if "constant_hours" in self.regression else max(0,float(self.regression["model"].predict(one)[0])))
            return float(model.predict_proba(one[FEATURES])[0,1])
        base=output(frame); result=[]
        for feature in fields:
            if feature not in frame: continue
            changed=frame.copy(); changed.loc[:,feature]=self.defaults.get(feature)
            result.append({"feature":feature,"observed_value":None if pd.isna(frame.iloc[0][feature]) else str(frame.iloc[0][feature]),"training_reference_value":self.defaults.get(feature),"prediction_change_after_reference_replacement":base-output(changed),"method":"one-feature reference replacement; changes are model-specific and not additive or causal"})
        return sorted(result,key=lambda x:abs(x["prediction_change_after_reference_replacement"]),reverse=True)

    def predict(self, request: dict[str,Any], include_explanations: bool=True) -> dict:
        if not isinstance(request,dict): raise TypeError("request must be a dictionary")
        required={"complaint_type","borough"}; missing=required.difference(request)
        if missing: raise ValueError(f"Missing required request fields: {sorted(missing)}")
        category=str(request["complaint_type"]).strip().upper()
        supported=self.manifest.get("input_schema",{}).get("supported_complaint_types",["WATER SYSTEM","STREET LIGHT CONDITION"])
        if category not in supported:
            raise ValueError("complaint_type is outside the two trained categories")
        frame,history=self.lookup.features_for({**request,"complaint_type":category})
        if "constant_hours" in self.regression: point=float(self.regression["constant_hours"])
        else: point=max(0,float(self.regression["model"].predict(frame)[0]))
        interval_cfg=self.manifest["resolution"]["intervals"]
        low80,high80=nonnegative_interval([point],float(interval_cfg["80"]["radius_hours"]))
        low90,high90=nonnegative_interval([point],float(interval_cfg["90"]["radius_hours"]))
        delay_probability=float(self.delay["model"].predict_proba(frame[FEATURES])[0,1]); recurrence_probability=float(self.recurrence["model"].predict_proba(frame[FEATURES])[0,1])
        explanations=[]
        if include_explanations:
            explanations={"resolution_duration":self._local_counterfactuals(frame,"resolution_hours",None),"delay":self._local_counterfactuals(frame,"delayed",self.delay["model"]),"recurrence":self._local_counterfactuals(frame,"recurrence_30d",self.recurrence["model"])}
        limitations=list(self.manifest["historical_limitations"])
        limitations.append("Optional absent fields are imputed by the fitted training pipeline; missing coordinates leave location-history features unknown.")
        if history["mode"]=="historical_demonstration": limitations.append("This is historical demonstration mode: feature history ends in 2023 and current service patterns are unvalidated.")
        return {"resolution_duration_hours":point,"prediction_interval_80_hours":[float(low80[0]),float(high80[0])],"prediction_interval_90_hours":[float(low90[0]),float(high90[0])],
                "delay_probability":delay_probability,"delay_classification":int(delay_probability>=self.delay["threshold"]),"delay_threshold":float(self.delay["threshold"]),
                "recurrence_probability":recurrence_probability,"recurrence_classification":int(recurrence_probability>=self.recurrence["threshold"]),"recurrence_threshold":float(self.recurrence["threshold"]),
                "local_feature_contributions":explanations,"model_version":self.manifest["frozen_at_utc"],"historical_coverage":history,"limitations":limitations}
