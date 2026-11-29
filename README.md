# SatQuery AI

A React / FastAPI prototype for location lookup, weather context and satellite-image questions. The repository does **not** contain trained model weights or a training pipeline. Optional visual answers use a separately installed Ollama vision model; responses should be independently verified.

## Run locally

Requirements: Python 3.11, Node.js 20+, npm. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. Vite proxies `/api` to the backend; set `VITE_PROXY_TARGET` in `frontend/.env` if the backend runs elsewhere. For deployments, proxy `/api` to the backend or set `VITE_API_URL` to a browser-accessible backend URL. Check `GET /api/health` or visit `/docs` on the backend.

For visual Q&A, install and start Ollama, pull the model configured by `OLLAMA_VISION_MODEL` (default `qwen3-vl:7b`), and configure `backend/.env` using `backend/.env.example`. The backend must be able to reach `OLLAMA_BASE_URL`. Without Ollama, uploads are accepted but visual answers are marked unavailable. Satellite capture, weather and geocoding also require network access to their external providers; failures are surfaced rather than replaced with synthetic imagery.

## Current limits

- A text/location-only query does not provide satellite observations. No spectral indices, water counts, confidence scores or change measurements are inferred from coordinates.
- Single-image mode can send an uploaded image or acquired scene to Ollama. It does not provide validated object counts or grounding polygons. RGB images do not contain the identified NIR/SWIR bands required for NDVI/NDWI/NDBI.
- Temporal comparison requires two images with matching dimensions (and matching CRS/bounds when both are georeferenced). It compares 8-bit brightness, **not** land-cover change; users must ensure the images are co-registered and comparable. Optical–SAR fusion is not implemented.
- Weather may be a fallback estimate; check `isLive`. Unknown places return an error rather than silently resolving to India. Administrative boundaries may be incomplete. Dataset sample records in the BigEarthNet browser are demonstration metadata, not proof of a loaded dataset or model.
- Georeferencing cannot be inferred from ordinary uploaded images; no geographic object overlays are produced for them.

## Tests and build

```bash
pip install pytest
cd backend && python -m pytest -q
cd ../frontend && npm ci && npm run build
```

Tests mock external services, so they can run offline. An end-to-end visual-model check additionally requires an accessible Ollama installation and actual imagery.
