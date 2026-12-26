from __future__ import annotations

import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference import CivicEchoPredictor


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "final"
DEPLOYMENT_ROOT = ROOT / "deployment" / "artifacts"
MODEL_DIR = Path(os.getenv("CIVICECHO_MODEL_DIR", DEPLOYMENT_ROOT / "models" / "final"))
REPORTS = Path(os.getenv("CIVICECHO_REPORTS_DIR", DEPLOYMENT_ROOT / "reports" / "final"))


def ensure_artifacts() -> None:
    archive_url = os.getenv("CIVICECHO_ARTIFACT_ARCHIVE_URL")
    if not archive_url:
        return
    if (MODEL_DIR / "resolution_model.joblib").exists() and (REPORTS / "dataset_summary.json").exists():
        return
    DEPLOYMENT_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        archive = Path(temp_dir) / "artifacts.zip"
        urllib.request.urlretrieve(archive_url, archive)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(DEPLOYMENT_ROOT)


ensure_artifacts()


class PredictionRequest(BaseModel):
    complaint_type: str = Field(..., description="WATER SYSTEM or STREET LIGHT CONDITION")
    borough: str
    created_date: str | None = None
    agency: str | None = None
    descriptor: str | None = None
    open_data_channel_type: str | None = None
    incident_zip: str | None = None
    council_district: str | None = None
    police_precinct: str | None = None
    latitude: float | None = None
    longitude: float | None = None


def read_json(name: str) -> dict[str, Any]:
    path = REPORTS / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


cors_origins = os.getenv("CIVICECHO_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
allowed_origins = [origin.strip() for origin in cors_origins.split(",") if origin.strip()]
app = FastAPI(title="CivicEcho API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
predictor = CivicEchoPredictor(MODEL_DIR)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "CivicEcho"}


@app.get("/api/schema")
def schema() -> dict[str, Any]:
    return read_json("input_schema.json")


@app.post("/api/predict")
def predict(payload: PredictionRequest) -> dict[str, Any]:
    try:
        return predictor.predict(payload.model_dump(exclude_none=True), include_explanations=True)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/analytics")
def analytics(
    category: str | None = None,
    borough: str | None = None,
    start_month: str | None = None,
    end_month: str | None = None,
) -> dict[str, Any]:
    names = [
        "dataset_summary.json",
        "complaint_category_counts.json",
        "borough_counts.json",
        "monthly_complaint_trends.json",
        "resolution_duration_distribution.json",
        "delayed_distribution.json",
        "recurrence_30d_distribution.json",
        "approximate_geographic_counts.json",
    ]
    result = {name.removesuffix(".json"): read_json(name) for name in names}

    if category:
        category_rows = result["complaint_category_counts"]
        result["complaint_category_counts"] = [
            row for row in category_rows if str(row.get("complaint_type", "")).upper() == category.upper()
        ]
        if not result["complaint_category_counts"]:
            raise HTTPException(status_code=422, detail="Unsupported complaint category filter.")
    if borough:
        borough_rows = result["borough_counts"]
        result["borough_counts"] = [
            row for row in borough_rows if str(row.get("borough", "")).upper() == borough.upper()
        ]
        if not result["borough_counts"]:
            raise HTTPException(status_code=422, detail="Unsupported borough filter.")

    monthly = result["monthly_complaint_trends"]
    if start_month:
        monthly = [row for row in monthly if str(row.get("month", "")) >= start_month]
    if end_month:
        monthly = [row for row in monthly if str(row.get("month", "")) <= end_month]
    result["monthly_complaint_trends"] = monthly
    return result


@app.get("/api/models")
def models() -> dict[str, Any]:
    def optional_reports(directory: str, names: list[str]) -> dict[str, Any]:
        output = {}
        for name in names:
            path = ROOT / "reports" / directory / name
            if path.exists():
                output[name] = json.loads(path.read_text(encoding="utf-8"))
        return output

    return {
        "manifest": json.loads((MODEL_DIR / "model_selection_manifest.json").read_text(encoding="utf-8")),
        "summary": read_json("final_model_summary.json"),
        "comparison": read_json("final_model_comparison.json"),
        "metrics": read_json("final_test_metrics.json"),
        "limitations": read_json("model_limitations.json"),
        "thresholds": read_json("classification_thresholds.json"),
        "stage4": optional_reports(
            "optimization",
            ["regression_optimization_comparison.json", "delayed_classification_optimization.json",
             "recurrence_30d_classification_optimization.json"],
        ),
        "stage3": optional_reports(
            "classification",
            ["delayed_model_comparison.json", "recurrence_30d_model_comparison.json", "multiclass_model_comparison.json"],
        ),
        "stage2": optional_reports("regression", ["regression_comparison.json"]),
    }


@app.get("/api/insights")
def insights() -> dict[str, Any]:
    return {
        "duration": read_json("resolution_hours_feature_importance.json"),
        "delay": read_json("delayed_feature_importance.json"),
        "recurrence": read_json("recurrence_30d_feature_importance.json"),
        "subgroups": read_json("subgroup_evaluation.json"),
    }
