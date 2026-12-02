# CarbonScope backend

Run the commands below in PowerShell from the repository root using Python 3.11. The API serves the local Vite frontend at either localhost or 127.0.0.1 on port 5173 by default.

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs) to try a request. The server loads each integration on demand. The first chat request can take longer while the embedding model loads.

## Integration setup

- **Chat** uses the dependencies in `rag/requirements.txt`, the populated index at `rag/data/vector_store`, and `GROQ_API_KEY` in the root or RAG `.env` file. See the [RAG setup](../rag/README.md) to build an index on a fresh machine.
- **Land screening** uses the dependencies in `ml/requirements.txt`, a trained model at `ml/models/landcover_rf.joblib` or `CARBONSCOPE_MODEL_PATH`, and an authenticated Earth Engine project. The [ML setup](../ml/README.md) covers training and Earth Engine configuration.
- **Frontend origin** can be configured with `CORS_ORIGINS` in the root `.env`. Use comma-separated origins including scheme and port.

## Requests

For custom parcels, the frontend tries the ML screen first. On HTTP 503 it calls
`POST /worldcover` with the same GeoJSON. This reads pixel counts from one local
ESA WorldCover 2021 v200 Map tile that contains the whole boundary. The result
describes historical land cover only. To enable this on a fresh checkout, place
the original GeoTIFFs in `backend/data/worldcover/` with their downloaded names.
The demo uses [N12E072](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E072_Map.tif)
and [N12E075](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E075_Map.tif).
The raster files are excluded from Git.

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports whether the API process is responding. |
| `POST /screen` | Accepts `geojson` plus optional integer `year` and `n_points`. Returns the ML result, including `parcel.geometry`, the parcel-wide `traffic_light`, `feedback`, `rules.missing_requirements`, data quality and disclaimers. |
| `POST /chat` | Accepts a nonblank `question` and optional `history` array of user and assistant messages with `role` and `content`. Returns `answer`, `sources`, `confidence` and `grounded`. An unsupported question can return HTTP 200 with `grounded: false` and an empty source list. |
| `GET /documents/{filename}` | Serves an original PDF from the corpus. Use the exact `source_file` from a citation. In a browser, build the link with `"/documents/" + encodeURIComponent(source.source_file) + "#page=" + source.page`. |

Try the example parcel and a question from another PowerShell window:

```powershell
$api = 'http://127.0.0.1:8000'
$parcel = Get-Content -Raw ml/tests/fixtures/sample_parcel_1km2.geojson | ConvertFrom-Json
$screenBody = @{ geojson = $parcel } | ConvertTo-Json -Depth 12
Invoke-RestMethod "$api/screen" -Method Post -ContentType application/json -Body $screenBody

$chatBody = @{ question = 'Which methodology covers afforestation on land other than wetlands?' } | ConvertTo-Json
Invoke-RestMethod "$api/chat" -Method Post -ContentType application/json -Body $chatBody
```

### Errors

Read `detail` in the JSON response. HTTP 422 reports a malformed request. HTTP 400 from screening lists the problems found by ML's parcel or sampling validator. HTTP 503 means a required dependency, index, model or service configuration is unavailable. HTTP 502 means satellite processing, retrieval or answer generation failed. The server logs carry diagnostic details.

## Backend tests

The tests exercise routing, validation, CORS, citations, PDF serving, and screening error handling. The screening integration test imports the ML package. Running the tests requires the ML Python dependencies but uses local inputs and works offline.

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt -r ml/requirements.txt
.\.venv\Scripts\python.exe -m pytest -q backend/tests
```
