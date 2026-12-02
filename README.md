# CarbonScope

CarbonScope helps landowners in Karnataka decide whether to investigate a parcel for an afforestation or reforestation project under India’s Carbon Credit Trading Scheme (CCTS). A user pastes a land boundary, sees why it raises a concern or merits further assessment, and learns what evidence to gather before applying. A separate document assistant answers methodology questions and links to the relevant PDF pages.

**CarbonScope provides preliminary guidance.** Formal eligibility, project validation and credit issuance require a separate assessment. A land-cover map alone cannot establish land-use history, additionality or the benefit of a proposed planting plan.

## Try the demo

The three saved parcel analyses run in the frontend alone. With Node.js 22.12+ and npm installed, run these commands from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open [CarbonScope locally](http://127.0.0.1:5173/land), choose a parcel under **Check your land**, then select **View saved analysis**. Each example pairs an illustrative boundary with pixel counts measured from ESA WorldCover 2021. The label on the button is for navigation. The coordinates identify the parcel.

| Example | What the 2021 map shows | What the landowner learns |
| --- | --- | --- |
| [Tree-covered parcel](frontend/src/examples/tree-cover.geojson) | 98.3% tree cover | Review existing trees and document what the proposed project would add beyond the baseline. |
| [Cropland mosaic](frontend/src/examples/cropland.geojson) | 69.3% cropland | Identify the fields proposed for planting and examine how the project would affect existing farming. |
| [Water-dominated parcel](frontend/src/examples/water-edge.geojson) | 93.2% permanent water | Verify the shoreline and wetland status before pursuing the non-wetland forestry methodology. |

## Enable custom parcels and document chat

The following commands use **Windows PowerShell and Python 3.11**. Start a second terminal at the repository root and keep the frontend running. On a fresh checkout:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt -r ml/requirements.txt
```

### Land-cover analysis for a new boundary

Download the [western demo tile N12E072](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E072_Map.tif) and [eastern demo tile N12E075](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E075_Map.tif). Place the GeoTIFFs in `backend/data/worldcover/` with their original filenames. This path works without a cloud account.

Paste a closed GeoJSON Polygon or a Feature containing one Polygon, using **[longitude, latitude]** positions and one outer ring. The pilot validator accepts parcels of 0.01–50 km² within its approximate Karnataka bounding box. For a new boundary, the frontend calls the live ML screen first. If that service returns HTTP 503, it requests a local WorldCover analysis. The backend counts mapped pixel centres inside the submitted polygon and returns a preliminary recommendation. The entire boundary must fit inside one installed tile.

**Optional live ML screening** uses Sentinel-2 observations, vegetation and water indices, and a Random Forest trained on WorldCover labels. It requires an authenticated Earth Engine project and a compatible model at `ml/models/landcover_rf.joblib` or the path in `CARBONSCOPE_MODEL_PATH`. The trained model and local GeoTIFFs are excluded from Git. See the [ML training and evaluation guide](ml/README.md).

### Document chat

Install the RAG dependencies and build the local search index from the three PDFs in `rag/data/pdf/`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r rag/requirements.txt
if (!(Test-Path .env)) { Copy-Item rag/.env.example .env }
.\.venv\Scripts\python.exe rag/scripts/ingest.py
```

Set `GROQ_API_KEY` in the root `.env` before starting the API. The first ingestion downloads the embedding model and writes the index to `rag/data/vector_store/`. Chat retrieves passages using all-MiniLM-L6-v2 and ChromaDB, then sends the question and retrieved context to Groq for answer generation.

### Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In **Ask questions**, try *“Which methodology covers afforestation on land other than wetlands?”* Open a numbered citation to check the passage in its original document. The corpus contains BEE methodologies **BM FR05.001** (degraded mangrove habitats) and **BM FR05.002** (lands except wetlands), plus the **Detailed Procedure for Offset Mechanism**. The land screen targets BM FR05.002. [BEE methodology catalogue](https://beeindia.gov.in/view_content.php?lang=1&lid=571)

## Codebase

| Directory | Responsibility |
| --- | --- |
| [frontend/](frontend/) | React, Vite and Leaflet. Handles GeoJSON input, boundary previews, saved analyses, application guidance and chat citations. |
| [backend/](backend/README.md) | FastAPI. Exposes screening, local raster analysis, chat and source PDFs to the frontend. |
| [ml/](ml/README.md) | Parcel validation, Earth Engine sampling, Random Forest inference, methodology checks, provisional scoring and feedback. |
| [rag/](rag/README.md) | PDF ingestion, page-aware retrieval, answer generation and citation metadata. |

The API exposes `POST /screen`, `POST /worldcover`, `POST /chat`, `GET /documents/{filename}` and `GET /health`. The health endpoint confirms the API process is responding. Use the [local interactive API docs](http://127.0.0.1:8000/docs) to exercise an individual service.

## Verify a checkout

From the repository root, run the backend tests and build the frontend:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q backend/tests
npm --prefix frontend run build
```

For a demo rehearsal, open each saved parcel, submit a different polygon inside an installed tile, then ask a methodology question and open its citation. Basemap tiles require internet access. Groq access is required for live answer generation.

## Data and team

Land-cover data: **ESA WorldCover 2021 v200**, 10 m, © ESA WorldCover project 2021, containing modified Copernicus Sentinel data, licensed under CC BY 4.0. Percentages describe the mapped pixels for that reference year. CarbonScope’s screening thresholds are provisional project indicators. [Dataset and attribution](https://esa-worldcover.org/en/data-access)

Developed by **Advaith, Gunjan, Lahari and Sushant** as a college AI/ML/NLP mini project aligned with **SDG 13 (Climate Action)** and **SDG 15 (Life on Land)**.
