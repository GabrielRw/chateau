"""Adapter converting hydrological model quantile arrays into ForecastRecord."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal

import numpy as np

_APP_DIR = Path(__file__).resolve().parents[2] / "streamlit_app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from copilot.records import ForecastDay, ForecastRecord  # noqa: E402


def _extract_quantile_vector(
    quantiles: dict[str, np.ndarray],
    key: str,
    horizon: int,
) -> np.ndarray:
    if key not in quantiles:
        raise KeyError(f"Missing quantile key {key!r}")
    arr = np.asarray(quantiles[key], dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim != 1:
        raise ValueError(
            f"Quantile {key!r} must have shape (H,) or (1, H), got {arr.shape}"
        )
    if arr.shape[0] != horizon:
        raise ValueError(
            f"Quantile {key!r} length {arr.shape[0]} does not match {horizon} target dates"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Quantile {key!r} contains non finite values")
    return arr


def to_forecast_record(
    station_id: str,
    forecast_date: str,
    target_dates: list[str],
    quantiles: dict[str, np.ndarray],
    *,
    model_name: str,
    last_observation_date: str = "unknown",
    rain_included: bool | str = "unknown",
    decimals: int = 4,
) -> ForecastRecord:
    """Convert single window p10, p50, p90 arrays into a validated ForecastRecord."""
    if not target_dates:
        raise ValueError("target_dates must be non empty")
    horizon = len(target_dates)

    p10 = _extract_quantile_vector(quantiles, "p10", horizon)
    p50 = _extract_quantile_vector(quantiles, "p50", horizon)
    p90 = _extract_quantile_vector(quantiles, "p90", horizon)

    if rain_included is True or rain_included is False:
        rain_flag: bool | Literal["unknown"] = rain_included
    else:
        rain_flag = "unknown"

    days: list[ForecastDay] = []
    for date_str, raw_10, raw_50, raw_90 in zip(target_dates, p10, p50, p90):
        v50 = round(max(float(raw_50), 0.0), decimals)
        v10 = round(min(max(float(raw_10), 0.0), v50), decimals)
        v90 = round(max(float(raw_90), v50), decimals)
        if not (math.isfinite(v10) and math.isfinite(v50) and math.isfinite(v90)):
            raise ValueError("Rounded forecast quantiles must be finite")
        if v10 > v50:
            v10 = v50
        if v90 < v50:
            v90 = v50
        days.append(
            ForecastDay(
                date=str(date_str),
                p10=v10,
                p50=v50,
                p90=v90,
            )
        )

    return ForecastRecord(
        station_id=str(station_id),
        forecast_date=str(forecast_date),
        unit="m3/s",
        model=str(model_name),
        days=tuple(days),
        last_observation_date=str(last_observation_date),
        rain_included=rain_flag,
    )


__all__ = ["to_forecast_record"]
