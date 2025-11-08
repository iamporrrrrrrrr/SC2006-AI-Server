from fastapi import FastAPI, HTTPException
from fastapi import Body
from threading import Thread
from datetime import datetime, timezone
import random

from store import CarparkStore
from ingestion import ingestion_loop
from predict import predict_for_all, predict_for_carpark
from rerank import RerankRequest, rerank
from rerank import Position, CarparkCandidate, RouteCandidate, RouteMetadata
from onemap import get_route_summary, LAST_ROUTING_ERRORS
from erp import estimate_erp_cost
from fares import estimate_taxi_fare
from typing import List, Optional, Dict, Any
from pydantic import BaseModel

# create global store (was carpark_store in your code)
store = CarparkStore()

# start background ingestion thread immediately
Thread(target=ingestion_loop, args=(store,), daemon=True).start()

app = FastAPI(
    title="Carpark Prediction API",
    version="1.0.0",
    description="Predicts available lots for carparks in Singapore for +15, +30, +45, +60 minutes and re-ranks OneMap routes."
)

@app.get("/carparks/predictions")
def get_all_predictions():
    result = predict_for_all(store)
    if len(result["carparks"]) == 0:
        raise HTTPException(
            status_code=503,
            detail={"error": "not_ready", "message": "No carpark data ingested yet"}
        )
    return result

@app.get("/carparks/{carparkId}/prediction")
def get_single_prediction(carparkId: str):
    result = predict_for_carpark(store, carparkId)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "carpark_not_found",
                "message": f"No data found for carparkId={carparkId}"
            },
        )
    return result

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": "Carpark Prediction API",
        "carparksTracked": len(store.list_all_ids_snapshot())
    }


@app.post("/routes/rerank")
def routes_rerank(payload: RerankRequest = Body(...)):
        """
        Re-rank OneMap route candidates with simple heuristics.
        Input shape:
        {
            "query": {"persona": "fastest"},
            "routes": [
                {"id": "r1", "mode": "car", "etaSeconds": 1200, "distanceMeters": 8000,
                 "legs": [{"type": "drive", "durationSeconds": 1200}],
                 "metadata": {"carparkCandidates": [{"carparkId": "HLM1"}]}
                }
            ]
        } 
        """
        try:
                response = rerank(payload, store)
                return response
        except Exception as e:
                raise HTTPException(status_code=400, detail={"error": "bad_request", "message": str(e)})


class PlanBody(BaseModel):
    origin: Position
    destination: Position
    modes: Optional[List[str]] = None  # ["car","walk","taxi","pt"]
    signals: Optional[Dict[str, Any]] = None
    query: Optional[Dict[str, Any]] = None
    carparkCandidates: Optional[List[CarparkCandidate]] = None


@app.post("/routes/plan")
def routes_plan(payload: PlanBody = Body(...)):
    """Server-side planner: fetch OneMap routes for requested modes, then re-rank."""
    modes = payload.modes or ["car", "walk", "taxi"]
    built_routes: List[RouteCandidate] = []
    for m in modes:
        try:
            summary = get_route_summary(payload.origin, payload.destination, m, pt_params=None)
        except Exception:
            summary = None
        if not summary:
            continue
        meta = None
        if m == "car" and payload.carparkCandidates:
            meta = RouteMetadata(carparkCandidates=payload.carparkCandidates)
        built_routes.append(RouteCandidate(
            id=f"{m}-1",
            mode=m,
            etaSeconds=float(summary["durationSeconds"]),
            distanceMeters=float(summary["distanceMeters"]),
            legs=summary.get("legs"),
            metadata=meta,
            path=summary.get("path"),
        ))
    if not built_routes:
        raise HTTPException(status_code=502, detail={"error": "routing_failed", "message": "No routes from OneMap", "onemap": LAST_ROUTING_ERRORS})
    rr = RerankRequest(
        query=payload.query or {},
        origin=payload.origin,
        destination=payload.destination,
        signals=payload.signals or {},
        routes=built_routes,
    )
    try:
        return rerank(rr, store)
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "rerank_failed", "message": str(e)})


class RecommendBody(BaseModel):
    source: Position
    destination: Position
    preferences: Optional[Dict[str, Any]] = None
    traffic: Optional[Dict[str, Any]] = None
    carparks: Optional[List[CarparkCandidate]] = None


@app.post("/routes/recommend")
def routes_recommend(payload: RecommendBody = Body(...)):
    """Unified recommendation endpoint using only source/destination + optional context."""
    modes = (payload.preferences or {}).get("modes") if payload.preferences else None
    modes = modes or ["car", "walk", "taxi"]
    persona = (payload.preferences or {}).get("persona") if payload.preferences else None
    built_routes: List[RouteCandidate] = []
    # Extract optional PT preferences to pass through to OneMap
    pt_params = None
    if payload.preferences and isinstance(payload.preferences, dict):
        pt_raw = payload.preferences.get("pt")
        if isinstance(pt_raw, dict):
            # Only include OneMap PT spec keys
            allowed = {"date", "time", "mode", "maxWalkDistance", "numItineraries"}
            pt_params = {k: v for k, v in pt_raw.items() if k in allowed}
    for m in modes:
        try:
            summary = get_route_summary(payload.source, payload.destination, m, pt_params=pt_params if m == "pt" else None)
        except Exception:
            summary = None
        if not summary:
            continue
        meta = None
        if m == "car" and payload.carparks:
            meta = RouteMetadata(carparkCandidates=payload.carparks)
        built_routes.append(RouteCandidate(
            id=f"{m}-1",
            mode=m,
            etaSeconds=float(summary["durationSeconds"]),
            distanceMeters=float(summary["distanceMeters"]),
            legs=summary.get("legs"),
            metadata=meta,
            path=summary.get("path"),
        ))
    if not built_routes:
        raise HTTPException(status_code=502, detail={"error": "routing_failed", "message": "No routes from OneMap", "onemap": LAST_ROUTING_ERRORS})
    rr = RerankRequest(
        query={"persona": persona} if persona else {},
        origin=payload.source,
        destination=payload.destination,
        signals=payload.traffic or {},
        routes=built_routes,
    )
    try:
        return rerank(rr, store)
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "recommend_failed", "message": str(e)})


# ----------------- Mode-only recommendation -----------------

class ModeRecommendBody(BaseModel):
    source: Position
    destination: Position
    traffic: Optional[Dict[str, Any]] = None
    # Raw carpark objects (frontend sends full LTA schema). Each item expected to have CarParkID and Location "lat lng".
    carparksRaw: Optional[List[Dict[str, Any]]] = None


@app.post("/modes/recommend")
def modes_recommend(payload: ModeRecommendBody = Body(...)):
    """Recommend a mode among car, taxi, bus with a brief reason and comparison.
    - car: drive ETA + parking feasibility (via carparks + predictions)
    - taxi: drive ETA proxy + taxi availability near source
    - bus: PT (BUS) ETA; ruled out if no itineraries
    Costs are stubbed to 0 for now.
    """
    # Build route summaries
    built: List[RouteCandidate] = []
    ruled_out: List[str] = []
    ruled_reasons: Dict[str, str] = {}

    # Prepare carpark candidates (prefer raw if supplied)
    dest_pos = payload.destination
    chosen_carparks: Optional[List[CarparkCandidate]] = None
    mode_meta: Dict[str, Any] = {"car": {}, "taxi": {}, "bus": {}}
    # small helper
    def _haversine(a: Position, b: Position) -> float:
        from math import radians, sin, cos, asin, sqrt
        R = 6371000.0
        dlat = radians(b.lat - a.lat)
        dlon = radians(b.lng - a.lng)
        lat1 = radians(a.lat)
        lat2 = radians(b.lat)
        h = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
        return 2*R*asin(min(1.0, sqrt(h)))
    if payload.carparksRaw:
        transformed: List[CarparkCandidate] = []
        for raw in payload.carparksRaw:
            try:
                cid = raw.get("CarParkID") or raw.get("carParkId")
                loc = raw.get("Location") or raw.get("location")
                if not cid or not loc:
                    continue
                parts = str(loc).strip().split()
                if len(parts) != 2:
                    continue
                lat, lng = float(parts[0]), float(parts[1])
                dist_m = _haversine(Position(lat=lat, lng=lng), dest_pos)
                transformed.append(CarparkCandidate(carparkId=str(cid), distanceMeters=dist_m))
            except Exception:
                continue
        if transformed:
            chosen_carparks = transformed
    # If no raw carparks provided, chosen_carparks remains None

    # car
    car_sum = None
    try:
        car_sum = get_route_summary(payload.source, payload.destination, "car")
    except Exception:
        car_sum = None
    if car_sum:
        # Start with base drive ETA (no walking)
        base_eta_sec = float(car_sum["durationSeconds"])
        adjusted_eta = base_eta_sec
        car_meta = RouteMetadata(carparkCandidates=chosen_carparks) if chosen_carparks else None
        # ERP estimation (stubbed to zero for now)
        try:
            depart_dt = datetime.now(timezone.utc)
            erp_res = estimate_erp_cost(car_sum.get("path"), depart_dt, vehicle_class="car")
            if car_meta is None:
                car_meta = RouteMetadata()
            car_meta.erpCostCents = erp_res.get("total_cents", 0)
            mode_meta["car"]["fare"] = (mode_meta["car"].get("fare") or 0) + (erp_res.get("total_cents", 0) / 100.0)
        except Exception:
            pass

        # Choose carpark based on arrival-time bucket and nearest-first within 1km
        chosen = None
        chosen_lots = None
        chosen_bucket = None
        if chosen_carparks:
            try:
                # Determine nearest prediction bucket to arrival time
                arr_min = int(round(base_eta_sec / 60.0))
                buckets = [15, 30, 45, 60]
                nearest_bucket = min(buckets, key=lambda b: abs(b - arr_min))
                # Filter to within 1km and sort by distance asc
                nearby = [c for c in chosen_carparks if (c.distanceMeters is not None and float(c.distanceMeters) <= 1000.0)]
                if not nearby:
                    nearby = list(chosen_carparks)
                nearby.sort(key=lambda c: float(c.distanceMeters or 1e9))
                # Forecast and pick first with >0 lots
                idx_map = {15: 0, 30: 1, 45: 2, 60: 3}
                for cand in nearby:
                    lots_val = 0
                    hist = store.get_history_snapshot(cand.carparkId)
                    if hist is not None:
                        preds = hist.forecast_future([15, 30, 45, 60])
                        if preds and len(preds) > idx_map[nearest_bucket]:
                            lots_val = int(preds[idx_map[nearest_bucket]] or 0)
                    if lots_val > 0:
                        chosen = cand
                        chosen_lots = lots_val
                        chosen_bucket = nearest_bucket
                        break
                # If none had >0, fallback to nearest regardless of lots
                if chosen is None and nearby:
                    chosen = nearby[0]
                    # Try to populate lots for transparency
                    hist = store.get_history_snapshot(chosen.carparkId)
                    if hist is not None:
                        preds = hist.forecast_future([15, 30, 45, 60])
                        if preds:
                            chosen_lots = int(preds[idx_map[nearest_bucket]] or 0) if len(preds) > idx_map[nearest_bucket] else None
                    chosen_bucket = nearest_bucket

                if chosen is not None:
                    walk_dist_m = float(chosen.distanceMeters or 0.0)
                    walk_speed_mps = 1.33
                    walk_sec = int(round(walk_dist_m / walk_speed_mps))
                    adjusted_eta = base_eta_sec + walk_sec
                    # populate mode meta and route metadata overrides
                    mode_meta["car"].update({
                        "carparkId": chosen.carparkId,
                        "predLotsAtArrival": chosen_lots,
                        "arrivalBucketMin": chosen_bucket,
                        "walkSeconds": walk_sec,
                    })
                    if car_meta is None:
                        car_meta = RouteMetadata()
                    car_meta.chosenCarparkId = chosen.carparkId
                    car_meta.chosenLots = int(chosen_lots or 0) if chosen_lots is not None else None
                    car_meta.chosenBucketMin = int(chosen_bucket) if chosen_bucket is not None else None
            except Exception:
                pass

        built.append(RouteCandidate(
            id="car-1", mode="car",
            etaSeconds=float(adjusted_eta),
            distanceMeters=float(car_sum["distanceMeters"]),
            legs=car_sum.get("legs"),
            metadata=car_meta,
            path=car_sum.get("path"),
        ))
        # Placeholder drive cost: random 3.0..10.0 in 0.5 steps depending on distance
        try:
            dist_km = float(car_sum.get("distanceMeters") or 0.0) / 1000.0
            steps = [3.0 + 0.5 * i for i in range(15)]  # 3.0 to 10.0
            # Center index grows with distance (~every 2km one step), clamped to range
            idx_center = max(0, min(14, int(dist_km // 2)))
            lo = max(0, idx_center - 2)
            hi = min(14, idx_center + 2)
            rng = random.Random(int(dist_km * 100))  # distance-dependent but stable
            placeholder_cost = rng.choice(steps[lo:hi+1])
            mode_meta["car"]["fare"] = placeholder_cost
        except Exception:
            mode_meta["car"]["fare"] = 0
    else:
        ruled_out.append("car"); ruled_reasons["car"] = "no route from OneMap"

    # taxi (use drive ETA proxy)
    taxi_sum = None
    try:
        taxi_sum = get_route_summary(payload.source, payload.destination, "taxi")
    except Exception:
        taxi_sum = None
    if taxi_sum:
        # Estimate taxi fare using distance and depart time now (ERP to be added later)
        try:
            depart_dt = datetime.now(timezone.utc)
            taxi_fare = estimate_taxi_fare(
                distance_m=float(taxi_sum["distanceMeters"]),
                depart_dt=depart_dt,
                pickup_zone=None,
                drop_zone=None,
                is_public_holiday=False,
            )
            mode_meta["taxi"]["fare"] = taxi_fare.get("total_cents", 0) / 100.0
        except Exception:
            mode_meta["taxi"]["fare"] = 0
        # ERP estimation for taxi (stub)
        try:
            erp_res = estimate_erp_cost(taxi_sum.get("path"), depart_dt, vehicle_class="taxi")
            # Include ERP in displayed taxi fare
            mode_meta["taxi"]["fare"] = (mode_meta["taxi"].get("fare") or 0) + (erp_res.get("total_cents", 0) / 100.0)
        except Exception:
            pass
        built.append(RouteCandidate(
            id="taxi-1", mode="taxi",
            etaSeconds=float(taxi_sum["durationSeconds"]),
            distanceMeters=float(taxi_sum["distanceMeters"]),
            legs=taxi_sum.get("legs"),
            metadata=None,
            path=taxi_sum.get("path"),
        ))
    else:
        ruled_out.append("taxi"); ruled_reasons["taxi"] = "no route from OneMap"

    # bus (PT BUS)
    bus_sum = None
    try:
        bus_sum = get_route_summary(payload.source, payload.destination, "pt", pt_params={"mode": "BUS", "numItineraries": 1})
    except Exception:
        bus_sum = None
    if bus_sum:
        # Adjust ETA using real-time BusArrival when possible
        adjusted_bus_eta = float(bus_sum["durationSeconds"])
        bus_wait_sec: Optional[int] = None
        bus_fare: Optional[float] = bus_sum.get("fare") if isinstance(bus_sum.get("fare"), (int, float)) else None
        try:
            legs = bus_sum.get("legs") or []
            bus_leg = next((l for l in legs if l.get("type") == "bus"), None)
            stop_code = (bus_leg.get("stopCode") if bus_leg else None)
            service = (bus_leg.get("service") if bus_leg else None)
            if stop_code and service:
                import requests, datetime as _dt
                from config import LTA_HEADERS
                resp = requests.get(f"https://datamall2.mytransport.sg/ltaodataservice/BusArrivalv2?BusStopCode={stop_code}", headers=LTA_HEADERS, timeout=8)
                if resp.status_code == 200:
                    data = resp.json()
                    arrivals = data.get("Services") or []
                    match = next((svc for svc in arrivals if (svc.get("ServiceNo") == str(service))), None)
                    if match:
                        est_iso = (match.get("NextBus") or {}).get("EstimatedArrival")
                        if est_iso:
                            try:
                                arr_dt = _dt.datetime.fromisoformat(est_iso.replace("Z","+00:00"))
                                now_dt = _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc)
                                wait_sec = max(0, int((arr_dt - now_dt).total_seconds()))
                                bus_wait_sec = wait_sec
                                # Replace an assumed wait (e.g., 15% of total up to 5min) with actual wait
                                assumed_wait = min(300, int(adjusted_bus_eta * 0.15))
                                adjusted_bus_eta = max(0, adjusted_bus_eta - assumed_wait + wait_sec)
                            except Exception:
                                pass
        except Exception:
            pass
        if bus_leg:
            mode_meta["bus"].update({
                "service": service,
                "stopCode": stop_code,
                "waitSeconds": bus_wait_sec,
                "fare": bus_fare,
            })
        built.append(RouteCandidate(
            id="bus-1", mode="pt",
            etaSeconds=float(adjusted_bus_eta),
            distanceMeters=float(bus_sum["distanceMeters"]),
            legs=bus_sum.get("legs"),
            metadata=None,
            path=bus_sum.get("path"),
        ))
    else:
        ruled_out.append("bus"); ruled_reasons["bus"] = "no bus itineraries"

    if not built:
        raise HTTPException(status_code=502, detail={"error": "routing_failed", "message": "No routes from OneMap", "onemap": LAST_ROUTING_ERRORS})

    # Score using existing reranker
    rr = RerankRequest(
        query={}, origin=payload.source, destination=payload.destination,
        signals=payload.traffic or {}, routes=built,
    )
    ranked = rerank(rr, store).routes

    # Apply rule-outs based on features
    def label(mode: str) -> str:
        return "bus" if mode == "pt" else mode

    # Feature-based rule-outs
    available: List[Dict[str, Any]] = []
    for sr in ranked:
        m = label(sr.mode)
        # car: if we had carparks and carparkSuccess available and ~0 -> rule out
        if m == "car" and chosen_carparks:
            cps = sr.features.carparkSuccess
            if cps is not None and cps <= 0.001:
                if "car" not in ruled_out:
                    ruled_out.append("car"); ruled_reasons["car"] = "carparks near destination are full"
                continue
        # taxi: low availability near source
        if m == "taxi":
            ta = sr.features.taxiAvailability
            if ta is not None and ta < 0.2:
                if "taxi" not in ruled_out:
                    ruled_out.append("taxi"); ruled_reasons["taxi"] = "low taxi availability nearby"
                continue
        available.append(sr)

    # Choose recommended among available
    if available:
        best = max(available, key=lambda x: x.score)
    else:
        # fallback to best of ranked if everything ruled out
        best = ranked[0]

    # Build comparison list (no explanations per item)
    comparison: List[Dict[str, Any]] = []
    for sr in ranked:
        mlabel = label(sr.mode)
        cost_val = mode_meta.get(mlabel, {}).get("fare")
        if not isinstance(cost_val, (int, float)):
            cost_val = 0
        comparison.append({
            "mode": mlabel,
            "etaSeconds": sr.features.eta,
            "estimatedCost": cost_val,
            "score": sr.score,
        })

    # Enrich meta with taxi counts (for reasoning)
    taxi_count_nearby: Optional[int] = None
    try:
        tx = ((payload.traffic or {}).get("taxiPositions") or [])
        src = payload.source
        cnt = 0
        for item in tx:
            try:
                if isinstance(item, dict):
                    if "lat" in item and "lng" in item:
                        tp = Position(lat=float(item["lat"]), lng=float(item["lng"]))
                    elif "Latitude" in item and "Longitude" in item:
                        tp = Position(lat=float(item["Latitude"]), lng=float(item["Longitude"]))
                    else:
                        continue
                    if _haversine(src, tp) <= 500.0:
                        cnt += 1
            except Exception:
                continue
        taxi_count_nearby = cnt
        mode_meta["taxi"]["nearbyTaxis"] = cnt
    except Exception:
        pass

    # Construct a more robust reason for the recommended mode
    rec_mode = label(best.mode)
    eta_min = int(round((best.features.eta or 0) / 60))
    reason = ""
    if rec_mode == "car":
        meta = mode_meta.get("car", {})
        walk_min = int(round((meta.get("walkSeconds") or 0)/60))
        lots = meta.get("predLots15m")
        cpid = meta.get("carparkId")
        parts = []
        if lots is not None:
            lots_i = int(lots)
            if lots_i >= 10:
                parts.append(f"high parking likelihood at {cpid} (~{lots_i} lots in 15m)")
            elif lots_i >= 3:
                parts.append(f"moderate parking likelihood at {cpid} (~{lots_i} lots in 15m)")
            else:
                parts.append(f"parking may be scarce (~{lots_i} lots in 15m)")
        if walk_min:
            parts.append(f"short final walk (~{walk_min} min)")
        if best.features.incidentHits is not None and best.features.incidentHits == 0:
            parts.append("no incidents along the way")
        if not parts:
            parts.append("convenient and flexible for this trip")
        reason = f"Car recommended: {', '.join(parts)}"
    elif rec_mode == "taxi":
        avail = best.features.taxiAvailability or 0.0
        if taxi_count_nearby is not None:
            if taxi_count_nearby >= 5:
                avail_txt = f"high availability ({taxi_count_nearby} taxis nearby)"
            elif taxi_count_nearby >= 2:
                avail_txt = f"moderate availability ({taxi_count_nearby} taxis nearby)"
            else:
                avail_txt = f"low availability ({taxi_count_nearby} taxi nearby)"
        else:
            avail_txt = "high availability" if avail >= 0.6 else ("moderate availability" if avail >= 0.3 else "some availability")
        parts = ["door-to-door convenience", avail_txt]
        if best.features.incidentHits is not None and best.features.incidentHits == 0:
            parts.append("no incidents along the way")
        reason = f"Taxi recommended: {', '.join(parts)}"
    else:
        meta = mode_meta.get("bus", {})
        wait_s = meta.get("waitSeconds")
        if isinstance(wait_s, int):
            wait_min = int(round(wait_s/60))
        else:
            wait_min = None
        parts = []
        if wait_min is not None:
            if wait_min <= 3:
                parts.append(f"very short wait (~{wait_min} min)")
            elif wait_min <= 7:
                parts.append(f"short wait (~{wait_min} min)")
            else:
                parts.append(f"longer wait (~{wait_min} min)")
        if best.features.transfers is not None and best.features.transfers <= 1:
            parts.append("few transfers")
        if best.features.incidentHits is not None and best.features.incidentHits == 0:
            parts.append("avoids incidents")
        if not parts:
            parts.append("reliable option with current conditions")
        reason = f"Bus recommended: {', '.join(parts)}"

    response = {
        "recommended": {
            "mode": rec_mode,
            "reason": reason,
        },
        "comparison": comparison,
    }
    if ruled_out:
        response["ruledOut"] = [{"mode": m, "reason": ruled_reasons.get(m, "ruled out") } for m in ruled_out]
    return response
