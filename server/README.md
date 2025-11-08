# AI Server
## Folder Structure Overview

```
carpark_api/
├── app.py             # FastAPI routes and API definitions
├── config.py          # Configuration constants (LTA API, intervals, etc.)
├── forecasting.py     # Time series model and carpark-level forecasting logic
├── store.py           # In-memory data store
├── ingestion.py       # LTA data polling + snapshot updater
├── predict.py         # Helper functions for producing API responses
└── requirements.txt   # Python dependencies
```

## AI server Installation & Setup

1. **Clone the repo**

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate       # for macOS / Linux
   venv\Scripts\activate        # for Windows
   ```

3. **Install dependencies**

   ```bash
   cd ai/server
   pip install -r requirements.txt
   ```

4. **Run the API**

   ```bash
   uvicorn main:app --reload --port 8080
   ```

   You should see:
   ```
   INFO:     Uvicorn running on http://0.0.0.0:8080
   INFO:     Started reloader process
   ```

---

## OneMap credentials

Set environment variables before starting the server so routing calls include a valid token:

```
ONEMAP_EMAIL=your-onemap-email@example.com
ONEMAP_PASSWORD=your-onemap-password
```

PowerShell (session only):

```powershell
$env:ONEMAP_EMAIL = "your-onemap-email@example.com"
$env:ONEMAP_PASSWORD = "your-onemap-password"
```

The server will request a token from OneMap and cache it until shortly before expiry. If these are missing, `/routes/plan` may return no routes for protected modes.

---

## API Usage

### 1. **Get Predictions for All Carparks**
```bash
GET http://localhost:8080/carparks/predictions
```
Response:
```json
{
  "timestampGenerated": "2025-10-28T14:30:00Z",
  "carparks": [
    { "carparkId": "A12", "availableLots": [85, 80, 75, 70] },
    { "carparkId": "B15", "availableLots": [300, 285, 270, 260] }
  ]
}
```

### 0. **Unified recommend: just source/destination + preferences/traffic**
```bash
POST http://localhost:8080/routes/recommend
Content-Type: application/json
```
Request body:
```json
{
  "source": { "lat": 1.3048, "lng": 103.8318 },
  "destination": { "lat": 1.2830, "lng": 103.8603 },
  "preferences": { "persona": "balanced", "modes": ["car", "walk", "taxi"] },
  "traffic": {
    "taxiPositions": [ { "lat": 1.3049, "lng": 103.8321 } ],
    "incidents": [ { "lat": 1.299, "lng": 103.85 } ],
    "roadworks": [ { "lat": 1.295, "lng": 103.848 } ]
  },
  "carparks": [ { "carparkId": "HLM1", "distanceMeters": 120 } ]
}
```
Behavior: server fetches OneMap routes internally (using your OneMap token), then re-ranks and returns the recommendations.

---

### 3. **Server-side planning: fetch from OneMap and re-rank**
```bash
POST http://localhost:8080/routes/plan
Content-Type: application/json
```
Request body:
```json
{
  "origin": { "lat": 1.3048, "lng": 103.8318 },
  "destination": { "lat": 1.283, "lng": 103.8603 },
  "modes": ["car", "walk", "taxi"],
  "signals": {
    "taxiPositions": [ { "lat": 1.3049, "lng": 103.8321 } ],
    "incidents": [ { "lat": 1.299, "lng": 103.85 } ],
    "roadworks": [ { "lat": 1.295, "lng": 103.848 } ]
  },
  "carparkCandidates": [ { "carparkId": "HLM1", "distanceMeters": 120 } ]
}
```
Response is identical in shape to `/routes/rerank`.

Notes:
- Modes default to `["car","walk","taxi"]` if omitted. PT support is best-effort and may require additional parameters in OneMap.
- If `carparkCandidates` are omitted, car routes are still ranked by ETA and flagged with `limited parking data`.

Tip: Prefer `/routes/recommend` for a simpler input contract. `/routes/plan` remains available for advanced control.

---

### 4. **Re-rank client-provided routes (origin/destination + signals supported)**
```bash
POST http://localhost:8080/routes/rerank
Content-Type: application/json
```
Request body (example):
```json
{
  "query": { "persona": "fastest" },
  "origin": { "lat": 1.3048, "lng": 103.8318 },
  "destination": { "lat": 1.283, "lng": 103.8603 },
  "signals": {
    "taxiPositions": [ { "lat": 1.3049, "lng": 103.8321 }, { "lat": 1.3052, "lng": 103.8315 } ],
    "incidents": [ { "lat": 1.299, "lng": 103.85 } ],
    "roadworks": [ { "lat": 1.295, "lng": 103.848 } ],
    "busLoadByService": { "14": "SDA" }
  },
  "routes": [
    {
      "id": "r1",
      "mode": "car",
      "etaSeconds": 1200,
      "distanceMeters": 8000,
      "legs": [{ "type": "drive", "durationSeconds": 1200 }],
      "path": [ { "lat": 1.3001, "lng": 103.84 }, { "lat": 1.295, "lng": 103.848 } ],
      "metadata": {
        "carparkCandidates": [ { "carparkId": "HLM1", "distanceMeters": 120 } ]
      }
    },
    {
      "id": "r2",
      "mode": "pt",
      "etaSeconds": 1400,
      "distanceMeters": 7800,
      "legs": [
        { "type": "walk", "durationSeconds": 180 },
        { "type": "bus", "service": "14", "durationSeconds": 900 },
        { "type": "walk", "durationSeconds": 120 }
      ],
      "path": [ { "lat": 1.302, "lng": 103.842 }, { "lat": 1.298, "lng": 103.846 } ]
    }
  ]
}
```
Response (abridged):
```json
{
  "routes": [
    {
      "id": "r1",
      "mode": "car",
      "score": 0.84,
      "rank": 1,
      "explanation": "fast, parking",
      "features": {
        "eta": 1200,
        "carparkSuccess": 0.8,
        "incidentHits": 1,
        "dataLimited": false
      }
    },
    {
      "id": "r2",
      "mode": "pt",
      "score": 0.62,
      "rank": 2,
      "explanation": "fast, fewer transfers",
      "features": {
        "eta": 1400,
        "transfers": 0,
        "walkSeconds": 300,
        "incidentHits": 0
      }
    }
  ]
}
```
Notes:
- If no `carparkCandidates` are provided for driving routes, the reranker still works using ETA only and marks `dataLimited`.
- If `signals` are omitted or `path` is not provided for a route, incident-related features are skipped gracefully.
- Weights are lightweight heuristics; upgrade path to ML is straightforward using the same feature schema.

### 2. **Get Prediction for a Specific Carpark**
```bash
GET http://localhost:8080/carparks/A10/prediction
```
Response:
```json
{
  "timestampGenerated": "2025-10-28T14:30:00Z",
  "carparkId": "A10",
  "availableLots": [15, 14, 14, 13]
}
```
