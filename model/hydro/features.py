"""MIT clean hydrological feature engineering for multi basin forecasting.

Provides a lightweight degree day elevation band snow model, multi scale causal
water balance features via Oudin (2005) PET, and static catchment attribute
extraction. Depends only on the standard library, NumPy, Pandas, and
model.pet.oudin_pet.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from model.pet import oudin_pet

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "log_area_km2",
    "lat",
    "lon",
    "elev_median_m",
    "elev_range_m",
    "slope_mean",
    "aridity",
    "forest_frac",
    "karst_frac",
    "urban_frac",
    "q_mean_train",
    "q20_train",
)

EMA_SPANS: tuple[int, ...] = (7, 30, 90, 180)


def _clean_temperature(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        series = pd.Series(np.where(np.isfinite(arr), arr, np.nan))
        arr = series.interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
    return arr


def _clean_precip(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.maximum(arr, 0.0)


def _band_elevations(hypso: object, n_bands: int) -> tuple[np.ndarray, float]:
    if hypso is None:
        return np.array([0.0], dtype=np.float64), 0.0
    raw = np.asarray(hypso, dtype=np.float64).ravel()
    finite = raw[np.isfinite(raw)]
    if finite.size < 2:
        return np.array([0.0], dtype=np.float64), 0.0
    sorted_h = np.sort(finite)
    median_elev = float(np.median(sorted_h))
    k = max(1, int(n_bands))
    probs = (np.arange(k, dtype=np.float64) + 0.5) / k
    band_elevs = np.quantile(sorted_h, probs)
    return band_elevs, median_elev


def elevation_snow_model(
    dates: object,
    precip_mm: object,
    temp_c: object,
    hypso: object,
    *,
    lapse_c_per_100m: float = 0.65,
    t_snow_c: float = 0.0,
    melt_factor_mm_c: float = 3.0,
    n_bands: int = 5,
) -> pd.DataFrame:
    """Run a mass conserving degree day snow model across elevation bands."""
    idx = pd.DatetimeIndex(dates)
    n_days = len(idx)
    columns = [
        "liquid_precip_mm",
        "snow_precip_mm",
        "snowmelt_mm",
        "effective_precip_mm",
        "snowpack_mm",
    ]
    if n_days == 0:
        return pd.DataFrame(index=idx, columns=columns, dtype=np.float64)

    precip = _clean_precip(np.asarray(precip_mm, dtype=np.float64))
    temp = _clean_temperature(np.asarray(temp_c, dtype=np.float64))
    if precip.shape[0] != n_days or temp.shape[0] != n_days:
        raise ValueError("dates, precip_mm, and temp_c must have the same length")

    band_elevs, median_elev = _band_elevations(hypso, n_bands)
    n_active = band_elevs.shape[0]

    total_liquid = np.zeros(n_days, dtype=np.float64)
    total_snow_p = np.zeros(n_days, dtype=np.float64)
    total_melt = np.zeros(n_days, dtype=np.float64)
    total_pack = np.zeros(n_days, dtype=np.float64)

    for elev_band in band_elevs:
        t_band = temp - lapse_c_per_100m * (elev_band - median_elev) / 100.0
        solid_frac = np.clip((t_snow_c + 1.0 - t_band) / 2.0, 0.0, 1.0)
        snow_p = precip * solid_frac
        liquid_p = precip - snow_p

        melt = np.zeros(n_days, dtype=np.float64)
        pack_hist = np.zeros(n_days, dtype=np.float64)
        pack = 0.0
        for i in range(n_days):
            pack += snow_p[i]
            degree_days = t_band[i] - t_snow_c
            if degree_days > 0.0 and pack > 0.0:
                pot_melt = melt_factor_mm_c * degree_days
                m = pack if pack < pot_melt else pot_melt
                pack -= m
                melt[i] = m
            pack_hist[i] = pack

        total_liquid += liquid_p
        total_snow_p += snow_p
        total_melt += melt
        total_pack += pack_hist

    inv_n = 1.0 / n_active
    liquid_avg = total_liquid * inv_n
    snow_p_avg = total_snow_p * inv_n
    melt_avg = total_melt * inv_n
    pack_avg = total_pack * inv_n
    effective_avg = liquid_avg + melt_avg

    return pd.DataFrame(
        {
            "liquid_precip_mm": liquid_avg,
            "snow_precip_mm": snow_p_avg,
            "snowmelt_mm": melt_avg,
            "effective_precip_mm": effective_avg,
            "snowpack_mm": pack_avg,
        },
        index=idx,
    )


def _resolve_column(df: pd.DataFrame, primary: str, fallback: str) -> np.ndarray:
    if primary in df.columns:
        return df[primary].to_numpy(dtype=np.float64)
    if fallback in df.columns:
        return df[fallback].to_numpy(dtype=np.float64)
    raise KeyError(f"Expected column {primary!r} or {fallback!r} in input DataFrame")


def build_dynamic_features(
    df: pd.DataFrame,
    hypso: object,
    lat_deg: float,
    *,
    upstream_flow: object | None = None,
) -> pd.DataFrame:
    """Build dynamic daily forcing, snow, PET, water balance, and seasonality features."""
    idx = pd.DatetimeIndex(df.index)
    precip_raw = _resolve_column(df, "precip_mm", "precip_obs")
    temp_raw = _resolve_column(df, "temp_c", "temp_obs")

    precip_clean = _clean_precip(precip_raw)
    temp_clean = _clean_temperature(temp_raw)

    pet_mm = np.asarray(oudin_pet(idx, temp_clean, float(lat_deg)), dtype=np.float64)
    pet_mm = np.where(np.isfinite(pet_mm), np.maximum(pet_mm, 0.0), 0.0)

    snow = elevation_snow_model(idx, precip_clean, temp_clean, hypso)
    water_balance = snow["effective_precip_mm"] - pet_mm

    out = pd.DataFrame(index=idx)
    out["precip_mm"] = precip_clean
    out["temp_c"] = temp_clean
    out["pet_mm"] = pet_mm
    for col in snow.columns:
        out[col] = snow[col]
    out["water_balance_mm"] = water_balance

    for span in EMA_SPANS:
        out[f"ema{span}"] = water_balance.ewm(span=span, adjust=False).mean()

    doy = idx.day_of_year.to_numpy(dtype=np.float64)
    out["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    if upstream_flow is None:
        out["upstream_flow_norm"] = 0.0
        out["has_upstream"] = 0.0
    else:
        if isinstance(upstream_flow, pd.Series):
            up_series = upstream_flow.copy()
            up_series.index = pd.DatetimeIndex(up_series.index)
            up = up_series.reindex(idx).to_numpy(dtype=np.float64)
        else:
            up = np.asarray(upstream_flow, dtype=np.float64)
            if up.shape[0] != len(idx):
                raise ValueError("upstream_flow length must match df length")
        valid = np.isfinite(up)
        safe_up = np.where(valid, up, 0.0)
        out["upstream_flow_norm"] = np.where(valid, np.log1p(np.maximum(safe_up, 0.0)), 0.0)
        out["has_upstream"] = valid.astype(np.float64)

    return out


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def extract_static_vector(meta: Mapping[str, object]) -> np.ndarray:
    """Extract a fixed length finite float64 static catchment feature vector."""
    values: list[float] = []
    for name in STATIC_FEATURE_NAMES:
        if name == "log_area_km2":
            if "area_km2" in meta and meta["area_km2"] is not None:
                area = _safe_float(meta.get("area_km2"), float("nan"))
                if math.isfinite(area):
                    values.append(math.log1p(max(area, 0.0)))
                    continue
            values.append(_safe_float(meta.get("log_area_km2"), 0.0))
        else:
            values.append(_safe_float(meta.get(name), 0.0))
    return np.asarray(values, dtype=np.float64)
