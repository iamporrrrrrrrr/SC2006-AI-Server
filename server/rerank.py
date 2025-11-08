from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field
from store import CarparkStore


# ------------ Pydantic models (request/response) ------------

class Position(BaseModel):
    lat: float
    lng: float


class Leg(BaseModel):
    type: str  # walk | bus | mrt | drive | taxi
    durationSeconds: Optional[float] = None
    distanceMeters: Optional[float] = None
    service: Optional[str] = None  # for bus/mrt if available


class CarparkCandidate(BaseModel):
    carparkId: str
    distanceMeters: Optional[float] = None  # distance from destination


class RouteMetadata(BaseModel):
    carparkCandidates: Optional[List[CarparkCandidate]] = None
    erpCostCents: Optional[int] = None
    # Optional override from pre-selected carpark decision in /modes/recommend
    chosenCarparkId: Optional[str] = None
    chosenLots: Optional[int] = None
    chosenBucketMin: Optional[int] = None


class RouteCandidate(BaseModel):
    id: str
    mode: str  # car | pt | taxi | walk
    etaSeconds: float
    distanceMeters: Optional[float] = None
    legs: Optional[List[Leg]] = None
    metadata: Optional[RouteMetadata] = None
    path: Optional[List[Position]] = None  # optional polyline simplified


class RerankRequest(BaseModel):
    query: Optional[Dict[str, Any]] = None  # persona, time, etc (optional)
    origin: Optional[Position] = None
    destination: Optional[Position] = None

    # Signals fetched by Wayfinder (all optional). Keep schema lightweight.
    signals: Optional[Dict[str, Any]] = None
    # expected keys if provided:
    #  - taxiPositions: [{lat,lng}, ...]
    #  - incidents: [{lat,lng}, ...]
    #  - roadworks: [{lat,lng}, ...]
    #  - busLoadByService: {"14": "SDA", "196": "SEA"}

    routes: List[RouteCandidate]


class RouteFeatures(BaseModel):
    eta: float
    distance: Optional[float] = None
    transfers: Optional[int] = None
    walkSeconds: Optional[float] = None
    carparkSuccess: Optional[float] = None  # 0..1, higher is better
    erpCostCents: Optional[int] = None
    dataLimited: Optional[bool] = None
    incidentHits: Optional[int] = None  # count of incidents/roadworks near path
    taxiAvailability: Optional[float] = None  # 0..1, from origin density


class ScoredRoute(BaseModel):
    id: str
    mode: str
    features: RouteFeatures
    score: float
    rank: int
    explanation: str
    original: RouteCandidate


class RerankResponse(BaseModel):
    routes: List[ScoredRoute]


# ------------ Feature extraction helpers ------------

def _count_transfers(legs: Optional[List[Leg]]) -> Optional[int]:
    if not legs:
        return None
    # Simple: count number of discrete PT vehicle segments minus 1
    vehicle_types = [l.type for l in legs if l.type in ("bus", "mrt")]
    if not vehicle_types:
        return 0
    # count changes between consecutive vehicle types/services
    transfers = 0
    prev = None
    for l in legs:
        if l.type in ("bus", "mrt"):
            cur = (l.type, l.service or "?")
            if prev is None:
                prev = cur
            else:
                if cur != prev:
                    transfers += 1
                    prev = cur
    return max(0, transfers)


def _sum_walk_seconds(legs: Optional[List[Leg]]) -> Optional[float]:
    if not legs:
        return None
    total = 0.0
    for l in legs:
        if l.type == "walk" and l.durationSeconds is not None:
            total += float(l.durationSeconds)
    return total


def _best_carpark_success(store: CarparkStore, meta: Optional[RouteMetadata]) -> Optional[float]:
    """
    Map available predicted lots (+15m) to a [0,1] success score.
    Heuristic: score = min(1.0, predictedLots / 5.0)
    Use the best candidate among provided carparks. If none available, return None.
    """
    if meta is None or not meta.carparkCandidates:
        return None
    best = None
    for cand in meta.carparkCandidates:
        hist = store.get_history_snapshot(cand.carparkId)
        if hist is None:
            continue
        preds = hist.forecast_future([15])
        # preds[0] is available lots in 15 mins (rounded)
        lots15 = preds[0] if preds else 0
        # simple distance preference if tie
        score = min(1.0, max(0.0, float(lots15)) / 5.0)
        entry = (score, -1.0 * (cand.distanceMeters or 0.0))
        if best is None or entry > best:
            best = entry
    return best[0] if best is not None else None


def _haversine_m(a: Position, b: Position) -> float:
    """Great-circle distance in meters."""
    from math import radians, sin, cos, asin, sqrt
    R = 6371000.0
    dlat = radians(b.lat - a.lat)
    dlon = radians(b.lng - a.lng)
    lat1 = radians(a.lat)
    lat2 = radians(b.lat)
    h = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return 2 * R * asin(min(1.0, sqrt(h)))


def _point_to_segment_distance_m(p: Position, a: Position, b: Position) -> float:
    # Project p onto segment ab in lat/lng space using a rough planar approximation (ok for short segments)
    # Convert to meters via local scaling at a
    import math
    # Local meters per degree
    m_per_deg_lat = 111320.0
    m_per_deg_lng = 111320.0 * math.cos(math.radians(a.lat))

    px, py = ( (p.lng - a.lng) * m_per_deg_lng, (p.lat - a.lat) * m_per_deg_lat )
    bx, by = ( (b.lng - a.lng) * m_per_deg_lng, (b.lat - a.lat) * m_per_deg_lat )
    ax, ay = (0.0, 0.0)

    seg_len2 = bx*bx + by*by
    if seg_len2 == 0.0:
        # a==b
        return _haversine_m(p, a)
    t = max(0.0, min(1.0, ((px-ax)*bx + (py-ay)*by) / seg_len2))
    projx = ax + t * bx
    projy = ay + t * by
    dx = px - projx
    dy = py - projy
    return math.hypot(dx, dy)


def _point_to_polyline_distance_m(p: Position, path: List[Position]) -> float:
    if not path or len(path) == 1:
        return float('inf')
    best = float('inf')
    for i in range(len(path) - 1):
        d = _point_to_segment_distance_m(p, path[i], path[i+1])
        if d < best:
            best = d
    return best


def _count_events_near_path(path: Optional[List[Position]], events: List[Position], radius_m: float = 60.0) -> Optional[int]:
    if not path or not events:
        return None
    hits = 0
    for ev in events:
        if _point_to_polyline_distance_m(ev, path) <= radius_m:
            hits += 1
    return hits


def _origin_taxi_availability(origin: Optional[Position], taxi_positions: Optional[List[Position]], radius_m: float = 500.0) -> Optional[float]:
    if origin is None or not taxi_positions:
        return None
    cnt = 0
    for tp in taxi_positions:
        if _haversine_m(origin, tp) <= radius_m:
            cnt += 1
    # map counts to [0,1] with a simple saturating curve
    # 0 taxis -> 0.0, 5+ taxis -> ~1.0
    return min(1.0, cnt / 5.0)


def extract_features(store: CarparkStore, r: RouteCandidate, request: RerankRequest) -> RouteFeatures:
    transfers = _count_transfers(r.legs)
    walk_sec = _sum_walk_seconds(r.legs)
    # Prefer success based on chosen carpark lots if provided by upstream logic
    carpark_succ: Optional[float]
    if r.metadata and r.metadata.chosenLots is not None:
        try:
            carpark_succ = min(1.0, max(0.0, float(r.metadata.chosenLots)) / 5.0)
        except Exception:
            carpark_succ = _best_carpark_success(store, r.metadata)
    else:
        carpark_succ = _best_carpark_success(store, r.metadata)
    data_limited = False
    if r.mode == "car" and carpark_succ is None:
        data_limited = True

    # Optional signals
    signals = request.signals or {}
    # normalize signals into typed lists; accept {lat,lng} or {Latitude,Longitude} or Location:"lat lng"
    def _coerce_positions(arr: Any) -> List[Position]:
        out: List[Position] = []
        if not isinstance(arr, list):
            return out
        for item in arr:
            try:
                if isinstance(item, Position):
                    out.append(item)
                    continue
                if isinstance(item, dict):
                    if "lat" in item and "lng" in item:
                        out.append(Position(lat=float(item["lat"]), lng=float(item["lng"])) )
                        continue
                    if "Latitude" in item and "Longitude" in item:
                        out.append(Position(lat=float(item["Latitude"]), lng=float(item["Longitude"])) )
                        continue
                    loc = item.get("Location") or item.get("location")
                    if isinstance(loc, str):
                        parts = loc.strip().split()
                        if len(parts) == 2:
                            out.append(Position(lat=float(parts[0]), lng=float(parts[1])))
                            continue
            except Exception:
                continue
        return out

    events_positions = _coerce_positions(signals.get("incidents")) + _coerce_positions(signals.get("roadworks"))
    taxi_positions = _coerce_positions(signals.get("taxiPositions"))

    incident_hits = _count_events_near_path(r.path, events_positions, radius_m=60.0)
    taxi_avail = _origin_taxi_availability(request.origin, taxi_positions, radius_m=500.0)

    return RouteFeatures(
        eta=float(r.etaSeconds),
        distance=float(r.distanceMeters) if r.distanceMeters is not None else None,
        transfers=transfers,
        walkSeconds=walk_sec,
        carparkSuccess=carpark_succ,
        erpCostCents=r.metadata.erpCostCents if r.metadata else None,
        dataLimited=data_limited,
        incidentHits=incident_hits,
        taxiAvailability=taxi_avail,
    )


# ------------ Normalization & scoring ------------

def _min_max(values: List[float]) -> Tuple[float, float]:
    if not values:
        return (0.0, 1.0)
    vmin = min(values)
    vmax = max(values)
    if vmin == vmax:
        return (vmin, vmin + 1.0)  # avoid div by zero
    return (vmin, vmax)


def _normalize(v: Optional[float], vmin: float, vmax: float, invert: bool = False) -> Optional[float]:
    if v is None:
        return None
    z = (v - vmin) / (vmax - vmin)
    z = min(1.0, max(0.0, z))
    return 1.0 - z if invert else z


def score_and_sort(routes: List[RouteCandidate], store: CarparkStore, persona: Optional[str] = None, request: Optional[RerankRequest] = None) -> List[ScoredRoute]:
    # Extract features first
    req = request or RerankRequest(routes=routes)
    feats: List[RouteFeatures] = [extract_features(store, r, req) for r in routes]

    # Collect per-feature arrays for normalization
    etas = [f.eta for f in feats if f.eta is not None]
    dists = [f.distance for f in feats if f.distance is not None]
    transfers = [float(f.transfers) for f in feats if f.transfers is not None]
    walks = [f.walkSeconds for f in feats if f.walkSeconds is not None]
    erps = [float(f.erpCostCents) for f in feats if f.erpCostCents is not None]
    incidents = [float(f.incidentHits) for f in feats if f.incidentHits is not None]
    taxi_avails = [float(f.taxiAvailability) for f in feats if f.taxiAvailability is not None]

    eta_min, eta_max = _min_max(etas)
    dist_min, dist_max = _min_max(dists)
    trans_min, trans_max = _min_max(transfers)
    walk_min, walk_max = _min_max(walks)
    erp_min, erp_max = _min_max(erps)
    inc_min, inc_max = _min_max(incidents)
    # taxiAvailability already in 0..1; will not renormalize to preserve meaning

    scored: List[Tuple[float, str, str, RouteFeatures, RouteCandidate, str]] = []

    for i, r in enumerate(routes):
        f = feats[i]
        # Lower is better for eta, distance, transfers, walk, erp
        n_eta = _normalize(f.eta, eta_min, eta_max, invert=True) if f.eta is not None else None
        n_dist = _normalize(f.distance, dist_min, dist_max, invert=True) if f.distance is not None else None
        n_trans = _normalize(float(f.transfers), trans_min, trans_max, invert=True) if f.transfers is not None else None
        n_walk = _normalize(f.walkSeconds, walk_min, walk_max, invert=True) if f.walkSeconds is not None else None
        n_erp = _normalize(float(f.erpCostCents), erp_min, erp_max, invert=True) if f.erpCostCents is not None else None
        # Higher is better n_cpark already in [0,1]
        n_cpark = f.carparkSuccess
        # Lower is better for incidents (fewer hits) -> invert
        n_incidents = _normalize(float(f.incidentHits), inc_min, inc_max, invert=True) if f.incidentHits is not None else None
        # Higher is better for taxi availability; already 0..1
        n_taxi = f.taxiAvailability

        # Mode-specific weights; rescale when features missing
        if r.mode == "car":
            parts: List[Tuple[float, Optional[float], str]] = [
                (0.6, n_eta, "fast"),
                (0.25, n_cpark, "parking"),  # if None -> weight redistributed
                (0.15, n_incidents, "avoids incidents"),
            ]
        elif r.mode == "pt":
            parts = [
                (0.55, n_eta, "fast"),
                (0.25, n_trans, "fewer transfers"),
                (0.15, n_walk, "less walking"),
                (0.05, n_incidents, "avoids incidents"),
            ]
        elif r.mode == "taxi":
            parts = [
                (0.7, n_eta, "fast"),
                (0.2, n_taxi, "nearby taxis"),
                (0.1, n_incidents, "avoids incidents"),
            ]
        else:  # walk or others
            parts = [
                (0.8, n_eta, "fast"),
                (0.2, n_dist, "shorter distance"),
            ]

        # Drop missing terms and renormalize weights to sum=1
        valid = [(w, v, label) for (w, v, label) in parts if v is not None]
        if not valid:
            # fallback to eta raw ordering if everything missing
            s = float(-f.eta)
            explanation = "insufficient data"
        else:
            wsum = sum(w for (w, _, _) in valid)
            s = sum((w / wsum) * float(v) for (w, v, _) in valid)
            # Simple explanation: top-2 labels by contribution
            contribs = sorted(((w / wsum) * float(v), label) for (w, v, label) in valid)
            top = [label for (_, label) in contribs[-2:]]
            expl = ", ".join(top)
            if f.dataLimited:
                expl += "; limited parking data"
            explanation = expl

        scored.append((s, r.id, r.mode, f, r, explanation))

    scored.sort(key=lambda x: x[0], reverse=True)

    out: List[ScoredRoute] = []
    for rank, (s, rid, mode, f, r, explanation) in enumerate(scored, start=1):
        out.append(ScoredRoute(
            id=rid,
            mode=mode,
            features=f,
            score=float(s),
            rank=rank,
            explanation=explanation,
            original=r,
        ))
    return out


def rerank(request: RerankRequest, store: CarparkStore) -> RerankResponse:
    persona = None
    if request.query and isinstance(request.query, dict):
        persona = request.query.get("persona")
    ranked = score_and_sort(request.routes, store, persona=persona, request=request)
    return RerankResponse(routes=ranked)
