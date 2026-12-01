# CarbonScope frontend

Run the FastAPI service from the repository root as described in [the backend README](../backend/README.md). From `frontend/`, run `npm ci` followed by `npm run dev`. Open the local Vite URL, normally http://localhost:5173. The default API is http://127.0.0.1:8000. To override it, set `VITE_API_URL` in `.env.local` and restart Vite. Allow the frontend origin in the backend CORS settings when using a different host or port.

Use **Ask questions** for live document retrieval. **Check your land** accepts Polygon geometry, a polygon Feature, or a coordinate array. The example button loads the repository's synthetic parcel boundary. Screening submits it to the backend and displays the returned assessment. Basemap tiles require internet access. Boundary outlines render independently.

Run `npm run build` to create the production bundle. A static host must serve index.html for client-side routes.
