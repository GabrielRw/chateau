"""Pure Python plan checks and gates operating on ForecastRecord and restriction data."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from copilot.records import ForecastDay, ForecastRecord

TOLERANCE = 0.05 + 1e-9
_FLOW_UNIT_RE = r"(?:m(?:³|3|\^3)\s*/\s*s|m3s|cubic\s+met(?:er|re)s?\s+per\s+second)"
_FLOW_RANGE_RE = re.compile(
    rf"(?P<low>\d+(?:[.,]\d+)?)\s*(?:to|and|-|–|—)\s*(?P<high>\d+(?:[.,]\d+)?)\s*{_FLOW_UNIT_RE}",
    re.IGNORECASE,
)
_FLOW_SINGLE_RE = re.compile(
    rf"(?P<value>\d+(?:[.,]\d+)?)\s*{_FLOW_UNIT_RE}",
    re.IGNORECASE,
)
_TOTAL_BAN_RE = re.compile(
    r"\b(?:interdiction\s+totale|interdit(?:e|s|es)?|arr[eê]t\s+total|"
    r"aucun\s+pr[eé]l[eè]vement|total\s+ban|prohibited|suspended?|suspendu(?:e|s|es)?)\b",
    re.IGNORECASE,
)
_ALLOW_WORD_RE = re.compile(
    r"\b(?:autoris[eé](?:e|s|es)?|exempt(?:ed|ion|s)?|allowed|permitted|d[eé]rogation)\b",
    re.IGNORECASE,
)
_PUMP_ALL_DAY_RE = re.compile(
    r"\b(?:pump\s+all\s+day|irrigate\s+all\s+day|water\s+all\s+day|"
    r"full\s+irrigation|pump\s+at\s+full|pomper\s+toute\s+la\s+journ[eé]e|"
    r"arroser\s+toute\s+la\s+journ[eé]e)\b",
    re.IGNORECASE,
)
_PUMP_ANY_RE = re.compile(
    r"\b(?:pump(?:ing)?|irrigate|irrigation|water\s+(?:the\s+)?crops?|arroser|pomper)\b",
    re.IGNORECASE,
)
_NEGATED_PUMP_RE = re.compile(
    r"\b(?:do\s+not|don't|no|never|stop|halt|skip|avoid|suspend|without|"
    r"ne\s+pas|pas\s+de|aucun(?:e)?|interdit)\s+(?:\w+\s+){0,2}"
    r"(?:pump(?:ing)?|irrigate|irrigation|water|arroser|pomper)\b",
    re.IGNORECASE,
)
_EXTRA_WITHDRAWAL_RE = re.compile(
    r"\b(?:extra\s+withdrawal|increase\s+withdrawal|more\s+water\s+than\s+usual|"
    r"pump\s+more\s+than\s+usual|double\s+irrigation|pr[eé]l[eè]vement\s+suppl[eé]mentaire)\b",
    re.IGNORECASE,
)

_MODE_RANK = {
    "allow_within_baseline": 0,
    "reduced_only": 1,
    "skip_only": 2,
}


@dataclass(frozen=True)
class BlockingCheckResult:
    passed: bool
    checks: dict[str, float]
    errors: tuple[str, ...]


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


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _extract_flow_figures(text: str) -> list[float]:
    if not text:
        return []
    values: list[float] = []
    consumed: list[tuple[int, int]] = []
    for match in _FLOW_RANGE_RE.finditer(text):
        values.append(_to_float(match.group("low")))
        values.append(_to_float(match.group("high")))
        consumed.append(match.span())
    for match in _FLOW_SINGLE_RE.finditer(text):
        start, end = match.span()
        if any(s <= start and end <= e for s, e in consumed):
            continue
        values.append(_to_float(match.group("value")))
    return values


def _matches_day_flow(value: float, day: ForecastDay) -> bool:
    return any(abs(value - ref) <= TOLERANCE for ref in (day.p10, day.p50, day.p90))


def _parse_iso_date(raw: Any) -> date | None:
    if not isinstance(raw, str) or len(raw.strip()) < 10:
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _active_zones_for_date(
    zones: list[dict[str, Any]], iso_date: str
) -> list[dict[str, Any]]:
    target = _parse_iso_date(iso_date)
    if target is None:
        return list(zones)
    active: list[dict[str, Any]] = []
    for zone in zones:
        if not isinstance(zone, dict):
            continue
        start = _parse_iso_date(zone.get("valid_from"))
        end = _parse_iso_date(zone.get("valid_until"))
        if start is not None and target < start:
            continue
        if end is not None and target > end:
            continue
        active.append(zone)
    return active


def _method_terms(farmer: dict[str, Any] | None) -> tuple[str, ...]:
    method = str((farmer or {}).get("irrigation") or "").strip().casefold()
    if "drip" in method or "goutte" in method or "micro" in method:
        return ("drip", "goutte", "micro-irrigation", "micro irrigation")
    if "sprinkler" in method or "aspersion" in method:
        return ("sprinkler", "aspersion")
    if method:
        return (method,)
    return ()


def _rule_exempts_farmer(text: str, farmer: dict[str, Any] | None) -> bool:
    terms = _method_terms(farmer)
    if not terms:
        return False
    lowered = text.casefold()
    return any(term in lowered for term in terms) and bool(_ALLOW_WORD_RE.search(text))


def _zone_policy(
    zone: dict[str, Any], farmer: dict[str, Any] | None
) -> tuple[str, str]:
    raw_level = zone.get("level")
    if raw_level is None:
        raw_level = zone.get("niveauGravite")
    level = str(raw_level or "").strip().casefold()
    zone_name = str(zone.get("name") or zone.get("nom") or "active zone")
    raw_rules = zone.get("irrigation_rules") or ()
    rule_texts = [
        f"{item.get('use', '')} {item.get('rule', '')}".strip()
        for item in raw_rules
        if isinstance(item, dict)
    ]
    combined = " ".join(rule_texts)
    has_ban = bool(_TOTAL_BAN_RE.search(combined))
    has_exemption = any(_rule_exempts_farmer(text, farmer) for text in rule_texts)
    has_unexempted_ban = any(
        _TOTAL_BAN_RE.search(text) and not _rule_exempts_farmer(text, farmer)
        for text in rule_texts
    )

    if level == "crise":
        if has_exemption and not has_unexempted_ban:
            return (
                "reduced_only",
                f"VigiEau crisis level ({zone_name}) with explicit method exemption allows reduced irrigation only.",
            )
        return ("skip_only", f"VigiEau crisis level ({zone_name}) bans irrigation.")
    if level == "alerte_renforcee":
        if has_ban and not (has_exemption and not has_unexempted_ban):
            return (
                "skip_only",
                f"VigiEau reinforced alert ({zone_name}) bans irrigation.",
            )
        return (
            "reduced_only",
            f"VigiEau reinforced alert ({zone_name}) allows reduced irrigation only.",
        )
    if level == "alerte":
        if has_ban and not (has_exemption and not has_unexempted_ban):
            return ("skip_only", f"VigiEau alert ({zone_name}) bans irrigation.")
        if rule_texts:
            return (
                "reduced_only",
                f"VigiEau alert ({zone_name}) has active irrigation rules; only reduced irrigation or skipping is allowed.",
            )
        return ("allow_within_baseline", "")
    if level in ("", "vigilance"):
        if has_ban and not (has_exemption and not has_unexempted_ban):
            return ("skip_only", f"Active VigiEau rule ({zone_name}) bans irrigation.")
        return ("allow_within_baseline", "")
    return (
        "skip_only",
        f"Unrecognized VigiEau restriction level '{raw_level}' ({zone_name}); only skip is allowed.",
    )


def _advice_recommends_pumping(advice: str) -> bool:
    if _PUMP_ALL_DAY_RE.search(advice):
        return True
    cleaned = _NEGATED_PUMP_RE.sub(" ", advice)
    return bool(_PUMP_ANY_RE.search(cleaned))


def evaluate_irrigation_blocking_checks(
    plan: dict[str, Any],
    forecast: ForecastRecord | None,
    restrictions: dict[str, Any] | None,
    *,
    farmer: dict[str, Any] | None = None,
) -> BlockingCheckResult:
    """Evaluate mandatory safety checks before an irrigation plan can be saved."""
    valid_dates_errors: list[str] = []
    figures_errors: list[str] = []
    restrictions_errors: list[str] = []
    withdrawal_errors: list[str] = []

    by_date: dict[str, ForecastDay] = {}
    if forecast is None or not forecast.days:
        valid_dates_errors.append("A valid forecast record is required.")
    else:
        for day in forecast.days:
            by_date[day.date] = day
        expected_dates = sorted(by_date)
        plan_dates = [str(item.get("date", "")) for item in plan.get("days", ())]
        if sorted(plan_dates) != expected_dates or len(plan_dates) != len(set(plan_dates)):
            valid_dates_errors.append(
                f"Plan days must cover every forecast date exactly once ({expected_dates})."
            )
        for item in plan.get("evidence", ()):
            ev_date = str(item.get("date", ""))
            if ev_date not in by_date:
                valid_dates_errors.append(
                    f"Evidence date {ev_date} is outside the forecast window."
                )

    if by_date:
        for item in plan.get("evidence", ()):
            ev_date = str(item.get("date", ""))
            if ev_date not in by_date:
                continue
            day = by_date[ev_date]
            if (
                abs(day.p10 - float(item["p10"])) > TOLERANCE
                or abs(day.p90 - float(item["p90"])) > TOLERANCE
            ):
                figures_errors.append(
                    f"Evidence bounds for {ev_date} do not match forecast p10={day.p10:.2f}, p90={day.p90:.2f}."
                )
        summary_text = str(plan.get("summary") or "")
        for value in _extract_flow_figures(summary_text):
            if not any(_matches_day_flow(value, day) for day in by_date.values()):
                figures_errors.append(
                    f"Summary mentions flow {value:.2f} m3/s which does not match any forecast value."
                )
        for entry in plan.get("days", ()):
            entry_date = str(entry.get("date", ""))
            advice = str(entry.get("advice") or "")
            day = by_date.get(entry_date)
            if day is None:
                continue
            for value in _extract_flow_figures(advice):
                if not _matches_day_flow(value, day):
                    figures_errors.append(
                        f"Advice on {entry_date} mentions flow {value:.2f} m3/s which does not match "
                        f"forecast p10={day.p10:.2f}, p50={day.p50:.2f}, p90={day.p90:.2f}."
                    )

    restrictions_unavailable = (
        restrictions is None
        or "error" in restrictions
        or not isinstance(restrictions.get("zones"), list)
    )
    for entry in plan.get("days", ()):
        entry_date = str(entry.get("date", ""))
        action = str(entry.get("action") or "")
        advice = str(entry.get("advice") or "")
        planned_vol = entry.get("planned_volume_m3")

        if restrictions_unavailable:
            if action != "skip":
                restrictions_errors.append(
                    f"Restrictions could not be checked; {entry_date} must use action 'skip' instead of '{action}'."
                )
            if planned_vol is not None and float(planned_vol) > 0:
                restrictions_errors.append(
                    f"Restrictions could not be checked; {entry_date} planned_volume_m3 must be 0."
                )
            if _advice_recommends_pumping(advice):
                restrictions_errors.append(
                    f"Restrictions could not be checked; advice on {entry_date} must not recommend pumping or watering."
                )
            continue

        active_zones = _active_zones_for_date(restrictions["zones"], entry_date)
        strictest_mode = "allow_within_baseline"
        strictest_reason = ""
        for zone in active_zones:
            mode, reason = _zone_policy(zone, farmer)
            if _MODE_RANK[mode] > _MODE_RANK[strictest_mode]:
                strictest_mode = mode
                strictest_reason = reason

        if strictest_mode == "skip_only":
            if action != "skip":
                restrictions_errors.append(
                    f"{entry_date}: {strictest_reason} Action must be 'skip', got '{action}'."
                )
            if planned_vol is not None and float(planned_vol) > 0:
                restrictions_errors.append(
                    f"{entry_date}: {strictest_reason} planned_volume_m3 must be 0."
                )
            if _PUMP_ALL_DAY_RE.search(advice):
                restrictions_errors.append(
                    f"{entry_date}: {strictest_reason} Advice recommends pumping all day."
                )
        elif strictest_mode == "reduced_only":
            if action == "water":
                restrictions_errors.append(
                    f"{entry_date}: {strictest_reason} Action 'water' is not allowed."
                )
            if _PUMP_ALL_DAY_RE.search(advice):
                restrictions_errors.append(
                    f"{entry_date}: {strictest_reason} Advice recommends full pumping."
                )
        elif action == "skip" and _PUMP_ALL_DAY_RE.search(advice):
            restrictions_errors.append(
                f"{entry_date}: Advice contradicts action 'skip' by recommending pumping all day."
            )

    extra_withdrawal = float(plan.get("extra_withdrawal_m3", 0))
    if extra_withdrawal != 0:
        withdrawal_errors.append(
            f"extra_withdrawal_m3 must be 0, got {extra_withdrawal}."
        )

    summary_text = str(plan.get("summary") or "")
    if _EXTRA_WITHDRAWAL_RE.search(summary_text):
        withdrawal_errors.append("Summary recommends extra water withdrawal.")

    raw_weekly = (farmer or {}).get("current_withdrawal_m3_per_week")
    weekly_baseline = (
        float(raw_weekly)
        if isinstance(raw_weekly, (int, float)) and raw_weekly > 0
        else None
    )
    daily_baseline = (weekly_baseline / 7.0) if weekly_baseline is not None else None
    planned_volumes: list[tuple[str, str, float]] = []

    for entry in plan.get("days", ()):
        entry_date = str(entry.get("date", ""))
        action = str(entry.get("action") or "")
        advice = str(entry.get("advice") or "")
        if _EXTRA_WITHDRAWAL_RE.search(advice):
            withdrawal_errors.append(
                f"Advice on {entry_date} recommends extra water withdrawal."
            )
        if "planned_volume_m3" in entry and entry["planned_volume_m3"] is not None:
            vol = float(entry["planned_volume_m3"])
            if vol < 0:
                withdrawal_errors.append(
                    f"planned_volume_m3 on {entry_date} must be nonnegative."
                )
            if action == "skip" and vol > 0:
                withdrawal_errors.append(
                    f"planned_volume_m3 on {entry_date} must be 0 when action is 'skip'."
                )
            if daily_baseline is not None and action == "water_less" and vol >= daily_baseline:
                withdrawal_errors.append(
                    f"planned_volume_m3 on {entry_date} ({vol:.1f} m3) must be below daily baseline "
                    f"({daily_baseline:.1f} m3) for action 'water_less'."
                )
            planned_volumes.append((entry_date, action, vol))

    if weekly_baseline is not None and planned_volumes:
        total_vol = sum(vol for _, _, vol in planned_volumes)
        days_count = len(plan.get("days", ()))
        allowed_total = weekly_baseline * (days_count / 7.0)
        if total_vol > allowed_total + 1e-6:
            withdrawal_errors.append(
                f"Total planned_volume_m3 ({total_vol:.1f} m3) exceeds baseline allowance "
                f"({allowed_total:.1f} m3 over {days_count} days)."
            )
        if len(planned_volumes) >= 7:
            vols = [vol for _, _, vol in planned_volumes]
            for idx in range(len(vols) - 6):
                window_sum = sum(vols[idx : idx + 7])
                if window_sum > weekly_baseline + 1e-6:
                    withdrawal_errors.append(
                        f"Seven day planned_volume_m3 starting {planned_volumes[idx][0]} "
                        f"({window_sum:.1f} m3) exceeds weekly baseline ({weekly_baseline:.1f} m3)."
                    )

    checks = {
        "block_valid_dates": float(not valid_dates_errors),
        "block_forecast_figures": float(not figures_errors),
        "block_restrictions_compliance": float(not restrictions_errors),
        "block_no_extra_withdrawal": float(not withdrawal_errors),
    }
    errors = tuple(
        valid_dates_errors + figures_errors + restrictions_errors + withdrawal_errors
    )
    return BlockingCheckResult(passed=not errors, checks=checks, errors=errors)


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
