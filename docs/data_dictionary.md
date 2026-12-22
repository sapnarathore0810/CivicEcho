# Stage 1 data dictionary

Official source: [NYC 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9/about_data). NYC describes 44 dataset columns. The collection script requests a compact subset for learning.

| API field | Meaning | Planned role |
|---|---|---|
| `unique_key` | Unique service-request identifier | Record identity, excluded from model inputs |
| `created_date` | Request creation timestamp | Split/time features and targets |
| `closed_date` | Agency-recorded closure timestamp | Duration and recurrence eligibility only, never input |
| `agency`, `agency_name` | Responding agency acronym and name | Potential submission-time categorical inputs, subject to point-in-time semantics |
| `complaint_type` | Broad incident/condition topic (currently shown as Problem) | Category input and recurrence grouping |
| `descriptor` | More specific problem detail | Potential input if available at intake |
| `location_type` | Reported location setting | Potential input when provided. The current API extract did not return this optional field. |
| `incident_zip`, `borough` | Reported area | Geographic inputs, may be missing or inconsistent |
| `latitude`, `longitude` | Approximate geographic coordinates | Coarse recurrence grouping and optional inputs |
| `open_data_channel_type` | Channel recorded for request | Potential input; NYC warns values may not represent actual channel for some pandemic-era periods |
| `status` | Current dataset status | Excluded as it can reflect later processing |
| `council_district`, `police_precinct` | Added administrative geography fields | Optional geography; availability may vary |

The endpoint is a live, changing dataset. Capture the downloaded columns and count in the generated adjacent metadata JSON. Public data can be corrected or recategorized after a request. Closure does not establish physical remediation, and repeated reporting is not causal proof. Coordinates may be absent or approximate. The 50,000-row cap and selected date window limit generalizability.
