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

## Set up and check the vision model

Visual Q&A uses Ollama running **where the backend can reach it**. On a local Linux installation, install Ollama from its official instructions, start its service, and download the default model:

```bash
ollama serve                     # only if the Ollama service is not already running
# In another terminal:
ollama pull qwen3-vl:8b
ollama list
curl http://localhost:8000/api/snapshot/status
```

The model download can require several GB of storage and significant RAM. The input panel also has a **Check again** button. A ready status only confirms that Ollama lists the configured model; run an image question to check inference. For example, upload an RGB PNG or JPEG, ask “Describe the visible land cover”, and inspect the **Trace** tab for status, model and input. Answers are estimates, not validated detections.

The default model is `qwen3-vl:8b`. If you already created `backend/.env` with the old `qwen3-vl:7b` setting, update `OLLAMA_VISION_MODEL=qwen3-vl:8b` and restart the backend. To use a different installed vision model, set its exact tag in `backend/.env` (see `backend/.env.example`); setting a model name does not install it. The backend reads `OLLAMA_BASE_URL` from the same file. If the backend runs in a container or on another host, `localhost` refers to that environment, not your computer: use a backend-reachable Ollama address. For inference errors after a ready status, check Ollama logs, model compatibility and available memory.

Without Ollama, uploads are accepted but visual answers are marked unavailable. Satellite capture, weather and geocoding also require network access to their external providers; failures are surfaced rather than replaced with synthetic imagery.

## Current limits

- A text/location-only query does not provide satellite observations. No spectral indices, water counts, confidence scores or change measurements are inferred from coordinates.
- Single-image mode sends a resized visual preview (up to 1400 pixels on its longest side) to Ollama; the original upload is preserved. A TIFF preview uses its first three bands as RGB without verifying their identities, so prefer a true-colour RGB image. It does not provide validated object counts or grounding polygons. RGB images do not contain the identified NIR/SWIR bands required for NDVI/NDWI/NDBI.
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
