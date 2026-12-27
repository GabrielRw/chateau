"""Typed forecast record passed from forecasting storage into recommendation code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Unknown = Literal["unknown"]


@dataclass(frozen=True)
class ForecastDay:
    date: str
    p10: float
    p50: float
    p90: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "p10": self.p10,
            "p50": self.p50,
            "p90": self.p90,
        }

    def to_chart_row(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "p10": self.p10,
            "estimate": self.p50,
            "p90": self.p90,
        }


@dataclass(frozen=True)
class ForecastRecord:
    station_id: str
    forecast_date: str
    unit: str
    model: str
    days: tuple[ForecastDay, ...]
    last_observation_date: str = "unknown"
    rain_included: bool | Unknown = "unknown"

    @property
    def horizon_days(self) -> int:
        return len(self.days)

    def to_tool_dict(self) -> dict[str, Any]:
        return {
            "issued_at": self.forecast_date,
            "horizon_days": self.horizon_days,
            "model": self.model,
            "unit": self.unit,
            "steps": [day.to_dict() for day in self.days],
        }

    def to_chart_rows(self) -> list[dict[str, Any]]:
        return [day.to_chart_row() for day in self.days]


def infer_rain_included(model: str) -> bool | Unknown:
    lowered = str(model or "").strip().lower()
    if "+meteo" in lowered or "-nwp" in lowered:
        return True
    if lowered.startswith("timestral"):
        return False
    return "unknown"


def forecast_record_from_payload(
    station_id: str, payload: dict[str, Any]
) -> ForecastRecord:
    """Build a ForecastRecord from the dict returned by get_forecast without guessing missing fields."""
    steps = payload.get("steps") or ()
    days = tuple(
        ForecastDay(
            date=str(step["date"]),
            p10=float(step["p10"]),
            p50=float(step["p50"]),
            p90=float(step["p90"]),
        )
        for step in steps
    )
    forecast_date = str(payload.get("issued_at") or payload.get("forecast_date") or "")
    unit = str(payload.get("unit") or "m3/s")
    model = str(payload.get("model") or "")

    raw_last_obs = payload.get("last_observation_date")
    last_observation_date = (
        str(raw_last_obs).strip()
        if isinstance(raw_last_obs, str) and raw_last_obs.strip()
        else "unknown"
    )

    raw_rain = payload.get("rain_included")
    rain_included: bool | Unknown = raw_rain if isinstance(raw_rain, bool) else "unknown"

    return ForecastRecord(
        station_id=station_id,
        forecast_date=forecast_date,
        unit=unit,
        model=model,
        days=days,
        last_observation_date=last_observation_date,
        rain_included=rain_included,
    )
