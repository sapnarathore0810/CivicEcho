"""Download a bounded, contiguous sample from the official NYC 311 API.

Run from the repository root with ``python src/collect_data.py``. The default
window is 2024-01-01 through 2024-04-30, and the request is capped at 50,000
rows. Override dates and limit with command-line options when needed.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
SELECT = ",".join([
    "unique_key", "created_date", "closed_date", "agency", "agency_name",
    "complaint_type", "descriptor", "location_type", "incident_zip",
    "borough", "latitude", "longitude", "open_data_channel_type",
    "status", "council_district", "police_precinct",
])


def download(start: date, end_exclusive: date, limit: int, output: Path,
             categories: list[str] | None = None, followup_days: int = 30) -> int:
    """Write a contiguous category-filtered window plus recurrence follow-up."""
    if end_exclusive <= start:
        raise ValueError("end date must be later than start date")
    if not 1 <= limit <= 100_000:
        raise ValueError("limit must be between 1 and 100000")
    if followup_days < 30:
        raise ValueError("followup_days must be at least 30 for recurrence labels")
    output.parent.mkdir(parents=True, exist_ok=True)
    page_size = 10_000
    rows: list[dict] = []
    session = requests.Session()
    session.headers.update({"User-Agent": "CivicEcho educational project (NYC Open Data API)"})
    for offset in range(0, limit, page_size):
        download_end = (pd.Timestamp(end_exclusive) + pd.Timedelta(days=followup_days)).date()
        where = f"created_date >= '{start.isoformat()}T00:00:00' AND created_date < '{download_end.isoformat()}T00:00:00'"
        if categories:
            escaped = ",".join("'" + value.replace("'", "''") + "'" for value in categories)
            where += f" AND complaint_type IN ({escaped})"
        params = {
            "$select": SELECT,
            "$where": where,
            "$order": "created_date ASC, unique_key ASC",
            "$limit": min(page_size, limit - offset),
            "$offset": offset,
        }
        response = None
        for attempt in range(4):
            try:
                response = session.get(API_URL, params=params, timeout=(15, 90))
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        page = response.json()
        if not isinstance(page, list):
            raise ValueError("API returned an unexpected JSON structure")
        rows.extend(page)
        print(f"Received {len(rows):,} records")
        if len(page) < params["$limit"]:
            break
        time.sleep(0.25)
    if not rows:
        raise RuntimeError("API returned no records for the requested period")
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    metadata = {
        "source_url": "https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9",
        "api_url": API_URL,
        "created_date_start_inclusive": start.isoformat(),
        "label_creation_end_exclusive": end_exclusive.isoformat(),
        "download_created_date_end_exclusive": download_end.isoformat(),
        "followup_days": followup_days,
        "categories_filter": categories,
        "record_limit": limit,
        "records_downloaded": len(frame),
        "columns_downloaded": len(frame.columns),
        "column_names": list(frame.columns),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "note": "A capped sample ordered by creation timestamp. Confirm the final date range and recurrence follow-up coverage before analysis.",
    }
    output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(frame):,} rows and {len(frame.columns)} columns to {output}")
    return len(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 1, 1))
    parser.add_argument("--end-exclusive", type=date.fromisoformat, default=date(2024, 5, 1))
    parser.add_argument("--limit", type=int, default=50_000)
    parser.add_argument("--output", type=Path, default=Path("data/raw/nyc_311_sample.csv"))
    parser.add_argument("--categories", nargs="+", default=["Water System", "Street Light Condition"])
    parser.add_argument("--followup-days", type=int, default=30)
    args = parser.parse_args()
    download(args.start, args.end_exclusive, args.limit, args.output, args.categories, args.followup_days)


if __name__ == "__main__":
    main()
