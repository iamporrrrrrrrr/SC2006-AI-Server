from typing import Optional, List, Dict, Any
import requests
from datetime import datetime, timezone, timedelta
from rerank import Position
from config import ONEMAP_EMAIL, ONEMAP_PASSWORD, ONEMAP_TOKEN_URL, ONEMAP_TOKEN_SKEW_SECS


BASE_URL = "https://www.onemap.gov.sg/api/public/routingsvc/route"
LAST_ROUTING_ERRORS: Dict[str, Any] = {}


def _decode_polyline(encoded: str) -> List[Position]:
    """Decode an encoded polyline to a list of Positions.
    Port of the standard Google polyline decoder.
    """
    points: List[Position] = []
    index = 0
    lat = 0
    lng = 0
    length = len(encoded)

    while index < length:
        shift = 0
        result = 0
        while True:
            b = ord(encoded[index]) - 63
            index += 1
            result |= (b & 0x1f) << shift
            shift += 5
            if b < 0x20:
                break
        dlat = ~(result >> 1) if (result & 1) else (result >> 1)
        lat += dlat

        shift = 0
        result = 0
        while True:
            b = ord(encoded[index]) - 63
            index += 1
            result |= (b & 0x1f) << shift
            shift += 5
            if b < 0x20:
                break
        dlng = ~(result >> 1) if (result & 1) else (result >> 1)
        lng += dlng

        points.append(Position(lat=lat / 1e5, lng=lng / 1e5))

    return points


def _call_onemap_route(start: Position, end: Position, route_type: str,
                       extra_params: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    params = {
        "start": f"{start.lat},{start.lng}",
        "end": f"{end.lat},{end.lng}",
        "routeType": route_type,
    }
    if extra_params:
        params.update(extra_params)
    token = _get_onemap_token()
    headers = {}
    # OneMap expects the raw token in the Authorization header (no Bearer prefix).
    if token:
        headers["Authorization"] = str(token)
    try:
        resp = requests.get(BASE_URL, params=params, headers=headers, timeout=20)
        status_code = resp.status_code
        resp.raise_for_status()
        data = resp.json()
        return data
    except Exception as exc:
        LAST_ROUTING_ERRORS[route_type] = {
            "exception": str(exc),
            "params": params,
            "status_code": status_code if 'status_code' in locals() else None
        }
        return None


def get_route_summary(start: Position, end: Position, mode: str, pt_params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Fetch route for non-PT modes or delegate to PT handler.
    Returns a dict with keys: path, distanceMeters, durationSeconds, legs (optional for scoring).
    """
    if mode == "pt":
        return get_route_pt(start, end, pt_params=pt_params)
    route_type = {
        "car": "drive",
        "taxi": "drive",
        "walk": "walk",
        "cycle": "cycle",
    }.get(mode, "drive")
    data = _call_onemap_route(start, end, route_type)
    if not data:
        LAST_ROUTING_ERRORS[mode] = LAST_ROUTING_ERRORS.get(route_type, {"error": "no_data"})
        return None
    route_geom = data.get("route_geometry")
    summary = data.get("route_summary", {})
    total_distance = summary.get("total_distance")
    total_time = summary.get("total_time")
    path = _decode_polyline(route_geom) if isinstance(route_geom, str) else []
    if total_distance is None or total_time is None or not path:
        LAST_ROUTING_ERRORS[mode] = {
            "reason": "missing_fields",
            "route_type": route_type,
            "raw_keys": list(data.keys()),
            "has_geometry": bool(route_geom),
            "summary": summary,
        }
        total_distance = int(summary.get("distance", 0))
        total_time = int(summary.get("duration", 0))
    # Build a single-leg summary for scoring clarity
    legs = [{
        "type": "drive" if mode in ("car", "taxi") else mode,
        "durationSeconds": int(total_time or 0),
        "distanceMeters": int(total_distance or 0),
    }]
    return {
        "path": path,
        "distanceMeters": int(total_distance or 0),
        "durationSeconds": int(total_time or 0),
        "legs": legs,
    }


def get_route_pt(start: Position, end: Position, pt_params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Fetch a public transport itinerary (best-effort single itinerary).
    pt_params can include OneMap PT params such as date, time, mode, arriveBy, preferredRoutes, etc.
    """
    # Build default parameters: current date/time SGT, TRANSIT mode
    now = datetime.now(timezone.utc)
    sgt_now = now + timedelta(hours=8)
    date_str = sgt_now.strftime("%m-%d-%Y")
    # OneMap PT requires 24h HH:MM:SS format (zero-padded)
    time_str = sgt_now.strftime("%H:%M:%S")
    extra: Dict[str, str] = {
        "date": date_str,
        "time": time_str,
        "mode": "TRANSIT",
        "maxWalkDistance": "1000",
        "numItineraries": "3",
    }
    # Merge caller-provided params, restricting to OneMap PT spec
    if pt_params:
        allowed = {"date", "time", "mode", "maxWalkDistance", "numItineraries"}
        for k, v in pt_params.items():
            if k not in allowed or v is None:
                continue
            if k == "mode":
                extra[k] = str(v).upper()
            elif k == "time":
                # Normalize to 24h HH:MM:SS; accept inputs like "07:35", "07:35:00", or "7:35am"
                vs = str(v).strip()
                try:
                    if vs.lower().endswith("am") or vs.lower().endswith("pm"):
                        # parse 12h like 7:35am
                        dt_tmp = datetime.strptime(vs.lower(), "%I:%M%p")
                        extra[k] = dt_tmp.strftime("%H:%M:%S")
                    else:
                        # try HH:MM:SS, then HH:MM
                        try:
                            dt_tmp = datetime.strptime(vs, "%H:%M:%S")
                        except ValueError:
                            dt_tmp = datetime.strptime(vs, "%H:%M")
                        extra[k] = dt_tmp.strftime("%H:%M:%S")
                except Exception:
                    # fallback to raw string
                    extra[k] = vs
            else:
                extra[k] = str(v)

    data = _call_onemap_route(start, end, "pt", extra_params=extra)
    if not data:
        LAST_ROUTING_ERRORS["pt"] = LAST_ROUTING_ERRORS.get("pt", {"error": "no_data"})
        return None
    plan = data.get("plan") or {}
    itineraries = plan.get("itineraries") or []
    if not itineraries:
        LAST_ROUTING_ERRORS["pt"] = {
            "reason": "no_itineraries",
            "raw_keys": list(data.keys()),
            "plan_keys": list(plan.keys()),
        }
        return None
    # Choose shortest duration itinerary
    best = min(itineraries, key=lambda it: it.get("duration", 10**9))
    duration = int(best.get("duration", 0))
    # Try to capture fare from itinerary if provided by OneMap
    fare_val: Optional[float] = None
    try:
        # Common possibilities observed in routing APIs
        # Prefer a direct numeric 'fare' or 'totalFare'; otherwise inspect nested dicts
        for key in ("fare", "totalFare", "fareValue", "cashFare", "cardFare"):
            if key in best:
                v = best.get(key)
                if isinstance(v, (int, float)):
                    fare_val = float(v)
                    break
                if isinstance(v, dict):
                    cand = v.get("totalFare") or v.get("fare") or v.get("adult") or v.get("Regular") or v.get("regular")
                    if isinstance(cand, (int, float)):
                        fare_val = float(cand)
                        break
    except Exception:
        fare_val = None
    # Aggregate legs geometry and build simplified legs for scoring
    full_points: List[Position] = []
    legs_out: List[Dict[str, Any]] = []
    for leg in best.get("legs", []):
        geom = leg.get("legGeometry", {}).get("points")
        if isinstance(geom, str):
            decoded = _decode_polyline(geom)
            if full_points:
                # Avoid duplicating last point when concatenating
                if decoded and decoded[0] == full_points[-1]:
                    decoded = decoded[1:]
            full_points.extend(decoded)
        # normalize leg type
        mode_raw = (leg.get("mode") or "").upper()
        if mode_raw in ("WALK",):
            ltype = "walk"
        elif mode_raw in ("BUS",):
            ltype = "bus"
        elif mode_raw in ("RAIL", "SUBWAY", "TRAM", "METRO"):
            ltype = "mrt"
        else:
            ltype = "pt"
        from_obj = leg.get("from") or {}
        legs_out.append({
            "type": ltype,
            "durationSeconds": int(leg.get("endTime", 0) - leg.get("startTime", 0)) // 1000 if leg.get("endTime") and leg.get("startTime") else int(leg.get("duration", 0) or 0),
            "distanceMeters": int(float(leg.get("distance", 0) or 0)),
            "service": leg.get("routeShortName") or leg.get("route") or None,
            "stopCode": from_obj.get("stopCode") or None,
        })
    # Approximate distance: sum leg distances if available else count segments * average step
    dist = 0.0
    for leg in best.get("legs", []):
        d = leg.get("distance")
        if d is not None:
            dist += float(d)
    return {
        "path": full_points,  # may be empty if legGeometry omitted; caller should tolerate
        "distanceMeters": int(round(dist)),
        "durationSeconds": duration,
        "legs": legs_out,
        "fare": fare_val,
    }


_token_cache: Dict[str, Any] = {"token": None, "expiry": None}


def _get_onemap_token() -> Optional[str]:
    """Retrieve and cache OneMap access token using email/password env vars.
    Returns token string or None if credentials missing or retrieval fails.
    """
    # Check cache
    tok = _token_cache.get("token")
    exp = _token_cache.get("expiry")
    now = datetime.now(timezone.utc)
    if tok and isinstance(exp, datetime) and now < (exp - timedelta(seconds=ONEMAP_TOKEN_SKEW_SECS)):
        return tok

    # Need to refresh token
    if not ONEMAP_EMAIL or not ONEMAP_PASSWORD:
        return None

    try:
        resp = requests.post(
            ONEMAP_TOKEN_URL,
            json={"email": ONEMAP_EMAIL, "password": ONEMAP_PASSWORD},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        token = data.get("access_token") or data.get("token")
        # expiry_timestamp is seconds since epoch (SGT) per docs; handle both string and int
        expiry_ts = data.get("expiry_timestamp") or data.get("expiry")
        expiry_dt = None
        if expiry_ts is not None:
            try:
                expiry_dt = datetime.fromtimestamp(int(expiry_ts), tz=timezone.utc)
            except Exception:
                expiry_dt = now + timedelta(hours=12)
        else:
            expiry_dt = now + timedelta(hours=12)

        if token:
            _token_cache["token"] = token
            _token_cache["expiry"] = expiry_dt
            return token
    except Exception:
        return None

    return None
