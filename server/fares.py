"""Fare estimation utilities.

Currently focuses on taxi fare estimation using a configurable tariff table.
Designed to be extended with ERP and parking estimators later.

Main entrypoint:
  estimate_taxi_fare(distance_m, duration_s, depart_dt, ..., config=None)

Returns a dict with a breakdown in cents and a total_cents field.
"""
from __future__ import annotations

from typing import Optional, Dict, Any, List
from math import ceil
from datetime import datetime, time


# Default taxi tariff config (based on the JSON you provided). This can be
# replaced by loading from a file or passed directly into the estimator.
DEFAULT_TAXI_CONFIG: Dict[str, Any] = {
    "taxi_types": {
        "standard": {
            "flagdown_fare_range": [4.40, 5.00],
            "distance_fare": {
                "first_km_included": 1.0,
                "per_unit_1_10km": {
                    "unit_m": 400,
                    "fare": 0.26
                },
                "per_unit_above_10km": {
                    "unit_m": 350,
                    "fare": 0.26
                }
            }
        }
    },
    "surcharges": {
        "time_based": {
            "peak_periods": [
                {
                    "name": "weekday_morning_peak",
                    "days": ["Mon", "Tue", "Wed", "Thu", "Fri"],
                    "exclude_public_holidays": True,
                    "start_time": "06:00",
                    "end_time": "09:29",
                    "multiplier_on_metered": 1.25
                },
                {
                    "name": "weekday_evening_peak",
                    "days": ["Mon", "Tue", "Wed", "Thu", "Fri"],
                    "exclude_public_holidays": False,
                    "start_time": "17:00",
                    "end_time": "23:59",
                    "multiplier_on_metered": 1.25
                },
                {
                    "name": "weekend_midday_peak",
                    "days": ["Sat", "Sun", "PublicHoliday"],
                    "start_time": "10:00",
                    "end_time": "13:59",
                    "multiplier_on_metered": 1.25
                },
                {
                    "name": "weekend_evening_peak",
                    "days": ["Sat", "Sun", "PublicHoliday"],
                    "start_time": "17:00",
                    "end_time": "23:59",
                    "multiplier_on_metered": 1.25
                }
            ],
            "late_night": [
                {
                    "name": "late_night_all_days",
                    "days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "PublicHoliday"],
                    "start_time": "00:00",
                    "end_time": "05:59",
                    "multiplier_on_metered": 1.50
                }
            ]
        },
        "location_based": [
            {"name": "city_area", "amount": 3.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "17:00", "end_time": "23:59"}]},
            {"name": "changi_airport_peak", "amount": 8.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "17:00", "end_time": "23:59"}]},
            {"name": "changi_airport_offpeak", "amount": 6.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "16:59"}]},
            {"name": "fuji_xerox_towers", "amount_type": "erp_passthrough", "erp_location": "anson_keppel_junction", "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri"], "exclude_public_holidays": True, "start_time": "00:00", "end_time": "23:59"}]},
            {"name": "gardens_by_the_bay", "amount": 3.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "23:59"}]},
            {"name": "mandai_wildlife_east_west_and_resort", "amount": 5.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "13:00", "end_time": "23:59"}]},
            {"name": "marina_bay_cruise_centre_peak", "amount": 5.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "07:00", "end_time": "10:59"}]},
            {"name": "marina_bay_cruise_centre_offpeak", "amount": 3.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "06:59"}, {"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "11:00", "end_time": "23:59"}]},
            {"name": "marina_bay_sands", "amount": 3.00, "applies_to": ["Prime","Strides Premier"], "time_rules": [{"days": ["Sun","PublicHoliday"], "start_time": "06:00", "end_time": "17:00"}]},
            {"name": "resorts_world_sentosa", "amount": 3.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "23:59"}]},
            {"name": "seletar_airport", "amount": 3.00, "applies_within_boundary": True, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "23:59"}]},
            {"name": "singapore_expo", "amount": 2.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "23:59"}]},
            {"name": "tanah_merah_ferry_terminal", "amount": 3.00, "time_rules": [{"days": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun","PublicHoliday"], "start_time": "00:00", "end_time": "23:59"}]}
        ]
    }
}


def _parse_time(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _matches_time_rule(dt: datetime, rule: Dict[str, Any], is_public_holiday: bool = False) -> bool:
    # Exclude by public holiday flag
    if rule.get("exclude_public_holidays") and is_public_holiday:
        return False
    day = dt.strftime("%a")
    days = rule.get("days") or []
    if "PublicHoliday" in days and is_public_holiday:
        pass
    elif day not in days and "PublicHoliday" not in days:
        return False
    # time range
    try:
        start = _parse_time(rule.get("start_time", "00:00"))
        end = _parse_time(rule.get("end_time", "23:59"))
        t = dt.time()
        if start <= end:
            return start <= t <= end
        else:
            # overnight range (e.g., 23:00 - 04:00)
            return t >= start or t <= end
    except Exception:
        return False


def estimate_taxi_fare(
    distance_m: float,
    depart_dt: datetime,
    pickup_zone: Optional[str] = None,
    drop_zone: Optional[str] = None,
    is_public_holiday: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Estimate taxi fare (SGD) and return a breakdown.

    Returns keys (values in cents):
      base_flagdown_cents, distance_cents, metered_before_multiplier_cents,
      multiplier, multiplier_amount_cents, location_surcharges_cents,
      booking_cents, total_cents, breakdown (list)
    """
    cfg = config or DEFAULT_TAXI_CONFIG
    # Always use standard operator as requested
    ty = cfg.get("taxi_types", {}).get("standard")
    if ty is None:
        raise ValueError("Missing 'standard' taxi type in config")

    # Flagdown: choose lower bound by default
    flagdown = float(ty.get("flagdown_fare_range", [0.0])[0])

    dist_cfg = ty.get("distance_fare", {})
    first_km = float(dist_cfg.get("first_km_included", 1.0)) * 1000.0

    remaining = max(0.0, float(distance_m) - first_km)

    # Apply tiers: up to 10km total uses per_unit_1_10km, above uses per_unit_above_10km
    cap_10km = 10000.0 - first_km
    tier1 = min(remaining, max(0.0, cap_10km))
    tier2 = max(0.0, remaining - tier1)

    def units_for(dist_m: float, unit_m: float) -> int:
        if dist_m <= 0:
            return 0
        return int(ceil(dist_m / float(unit_m)))

    d1_cfg = dist_cfg.get("per_unit_1_10km", {})
    d2_cfg = dist_cfg.get("per_unit_above_10km", {})

    u1 = units_for(tier1, float(d1_cfg.get("unit_m", 400)))
    u2 = units_for(tier2, float(d2_cfg.get("unit_m", 350)))
    dist_fare = u1 * float(d1_cfg.get("fare", 0.0)) + u2 * float(d2_cfg.get("fare", 0.0))

    # Waiting fare removed from inputs; assume 0
    metered_before_multiplier = dist_fare

    # Time-based multipliers (take the maximum applicable)
    mult = 1.0
    tb = cfg.get("surcharges", {}).get("time_based", {})
    for group in (tb.get("peak_periods", []) + tb.get("late_night", [])):
        if _matches_time_rule(depart_dt, group, is_public_holiday=is_public_holiday):
            try:
                mval = float(group.get("multiplier_on_metered", 1.0))
                if mval > mult:
                    mult = mval
            except Exception:
                continue

    multiplier_amount = max(0.0, (mult - 1.0) * metered_before_multiplier)

    # Location-based fixed surcharges (apply if pickup/drop zone matches name and time rules)
    loc_sum = 0.0
    loc_cfgs = cfg.get("surcharges", {}).get("location_based", [])
    loc_matches: List[Dict[str, Any]] = []
    for loc in loc_cfgs:
        name = loc.get("name")
        rules = loc.get("time_rules") or []
        applies = False
        for rule in rules:
            if _matches_time_rule(depart_dt, rule, is_public_holiday=is_public_holiday):
                applies = True
                break
        if not applies:
            continue
        # Check zones (caller must pass pickup_zone/drop_zone matching these names)
        if pickup_zone == name or drop_zone == name:
            if loc.get("amount_type") == "erp_passthrough":
                # record passthrough artifact; do not add amount here
                loc_matches.append({"name": name, "erp_passthrough": loc.get("erp_location")})
            else:
                amt = float(loc.get("amount", 0.0))
                loc_sum += amt
                loc_matches.append({"name": name, "amount": amt})

    # Booking is always false per requirement
    booking_fee = 0.0

    pre_total = float(flagdown) + metered_before_multiplier
    total = float(flagdown) + metered_before_multiplier * mult + loc_sum + booking_fee

    # Assemble result with cents
    result = {
        "base_flagdown_cents": int(round(flagdown * 100)),
        "distance_cents": int(round(dist_fare * 100)),
        "metered_before_multiplier_cents": int(round(metered_before_multiplier * 100)),
        "multiplier": float(mult),
        "multiplier_amount_cents": int(round(multiplier_amount * 100)),
        "location_surcharges_cents": int(round(loc_sum * 100)),
    "booking_cents": 0,
        "erp_passthrough": [m for m in loc_matches if m.get("erp_passthrough")],
        "breakdown": {
            "flagdown_sgd": flagdown,
            "metered_sgd": metered_before_multiplier,
            "location_sgd": loc_sum,
            "booking_sgd": booking_fee,
            "multiplier": mult,
        },
        "total_cents": int(round(total * 100)),
        "total_sgd": total,
    }
    return result


if __name__ == "__main__":
    # Simple demo
    from datetime import datetime as _dt
    print(estimate_taxi_fare(distance_m=5500, depart_dt=_dt.now()))
