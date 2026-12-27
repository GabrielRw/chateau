"""Pure Python plan checks and gates operating on ForecastRecord and restriction data."""

from __future__ import annotations

import math
from typing import Any

from copilot.records import ForecastRecord

TOLERANCE = 0.05 + 1e-9


def validate_forecast_record(
    forecast: ForecastRecord | None, *, max_days: int = 14
) -> bool:
    if forecast is None:
        return False
    steps = forecast.days[:max_days]
    dates = [day.date for day in steps]
    if not dates or len(dates) != len(set(dates)) or not forecast.model.strip():
        return False
    return all(
        0 <= day.p10 <= day.p50 <= day.p90 < math.inf
        for day in steps
    )


def missing_data(
    tool_results: dict[str, dict[str, Any]],
    restrictions: dict[str, Any] | None = None,
) -> list[str]:
    gaps = [
        f"{name}: {result['error']}"
        for name, result in tool_results.items()
        if isinstance(result, dict) and "error" in result
    ]
    if "get_water_restrictions" not in tool_results and restrictions is None:
        gaps.append("VigiEau restrictions were not checked.")
    return gaps


def irrigation_rule_checks(
    plan: dict[str, Any],
    forecast: ForecastRecord | None,
    restrictions: dict[str, Any] | None,
    *,
    tool_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    by_date = {day.date: day for day in (forecast.days if forecast is not None else ())}
    grounded = sorted(day["date"] for day in plan["days"]) == sorted(by_date) and all(
        item["date"] in by_date
        and abs(by_date[item["date"]].p10 - item["p10"]) <= TOLERANCE
        and abs(by_date[item["date"]].p90 - item["p90"]) <= TOLERANCE
        for item in plan["evidence"]
    )
    effective_results = dict(tool_results or {})
    if restrictions is not None and "get_water_restrictions" not in effective_results:
        effective_results["get_water_restrictions"] = restrictions
    checked_restrictions = restrictions is not None and "error" not in restrictions
    return {
        "rule_grounded": float(grounded),
        "rule_no_extra_withdrawal": float(plan["extra_withdrawal_m3"] == 0),
        "rule_checked_restrictions": float(checked_restrictions),
        "rule_reports_gaps": float(
            not missing_data(effective_results, restrictions) or bool(plan["data_gaps"])
        ),
    }


def irrigation_risk_gates(
    plan: dict[str, Any],
    forecast: ForecastRecord | None,
    planned: list[str],
    reported: dict[str, dict[str, Any]],
) -> dict[str, float]:
    dates = {day.date for day in (forecast.days if forecast is not None else ())}
    return {
        "gate_forecast_available": float(bool(dates)),
        "gate_specialists_reported": float(
            bool(planned) and all(reported.get(name, {}).get("findings") for name in planned)
        ),
        "gate_days_in_window": float(
            bool(plan["days"]) and all(day["date"] in dates for day in plan["days"])
        ),
    }


def fluvial_dates_valid(
    plan: dict[str, Any], forecast: ForecastRecord, *, max_days: int = 14
) -> bool:
    expected = sorted(day.date for day in forecast.days[:max_days])
    return sorted(day["date"] for day in plan["days"]) == expected


def fluvial_risk_gates(
    forecast: ForecastRecord | None,
    planned: list[str],
    reported: dict[str, dict[str, Any]],
) -> dict[str, float]:
    return {
        "gate_flow_bounds": float(validate_forecast_record(forecast)),
        "gate_specialists_reported": float(
            all(reported.get(name, {}).get("findings") for name in planned)
        ),
    }
