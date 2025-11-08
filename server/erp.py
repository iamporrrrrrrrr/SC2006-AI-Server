"""ERP cost estimation (stub).

This module provides a placeholder ERP estimator to be wired into taxi and car cost calculations.
Future implementation will match route polylines against gantry locations and sum time-banded rates.
"""
from __future__ import annotations

from typing import Dict, Any, List, Optional
from datetime import datetime


def estimate_erp_cost(
    path: Optional[List[Dict[str, float]]],
    depart_dt: datetime,
    vehicle_class: str = "car",
) -> Dict[str, Any]:
    """Return an ERP estimation result.

    Currently returns zero cost and an empty breakdown. Structure is forward-compatible.
    """
    return {
        "total_cents": 0,
        "hits": [],
        "vehicle_class": vehicle_class,
    }
