"""Vectorized PREMHYCE style 1 to 90 day seasonal streamflow forecasting (ESP).

Combines:
  - Days 1 to 14: real OpenMeteo NWP forecast (p10, p50, p90 from regional_lstm_200.pt)
  - Days 15 to 90: Ensemble Streamflow Prediction (ESP) rolling regional_lstm_200.pt
    autoregressively across 11 historical climate years (2011 to 2021) from the
    compact French climate grid (esp_climate_grid_11yr.npz).

Outputs a compact gzipped JSON snapshot:
  benchmark/multi_basin/results/live_forecasts_90d.json.gz

Usage (standalone refresh using Hub'Eau + cached/live 14d anchor):
  .venv/bin/python -u -m benchmark.multi_basin.seasonal_90d
"""

from __future__ import annotations

import gzip
import json
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import requests
import torch
from scipy.stats import norm

from model.hydro.features import (
    EMA_SPANS,
    _band_elevations,
    build_dynamic_features,
    extract_static_vector,
)
from model.hydro.regional_lstm import (
    DYNAMIC_COLS,
    RegionalLSTMForecaster,
    _last_valid_value,
    _mask_upstream_features,
    _resolve_q_mean,
    from_log_norm,
    to_log_norm,
)
from model.pet import oudin_pet

BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
ESP_GRID_PATH = ARTIFACTS_DIR / "esp_climate_grid_11yr.npz"
LIVE_14D_PATH = RESULTS_DIR / "live_forecasts_latest.json"
LIVE_90D_PATH = RESULTS_DIR / "live_forecasts_90d.json.gz"

HORIZON_90D = 90
NWP_DAYS = 14
ESP_YEARS: tuple[int, ...] = tuple(range(2011, 2022))
OPENMETEO_SEASONAL_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"


def load_esp_climate_grid(path: Path = ESP_GRID_PATH) -> dict[str, Any]:
    """Load the compressed 11 year French ESP climate grid."""
    data = np.load(path)
    dates_i32 = data["dates"]
    date_to_idx = {int(d): i for i, d in enumerate(dates_i32.tolist())}
    return {
        "lats": np.asarray(data["lats"], dtype=np.float64),
        "lons": np.asarray(data["lons"], dtype=np.float64),
        "dates": dates_i32,
        "date_to_idx": date_to_idx,
        "precip_mm": np.asarray(data["precip_mm"], dtype=np.float32),
        "temp_c": np.asarray(data["temp_c"], dtype=np.float32),
    }


def nearest_grid_cell(lat: float, lon: float, grid_lats: np.ndarray, grid_lons: np.ndarray) -> int:
    """Return index of nearest grid cell using equirectangular km distance."""
    cos_lat = math.cos(math.radians(lat))
    dlat = (grid_lats - lat) * 111.0
    dlon = (grid_lons - lon) * 111.0 * cos_lat
    dist2 = dlat * dlat + dlon * dlon
    return int(np.argmin(dist2))


def extract_esp_weather_scenarios(
    grid: Mapping[str, Any],
    cell_idx: int,
    fut_dates: pd.DatetimeIndex,
    years: Sequence[int] = ESP_YEARS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (precip, temp) arrays of shape (n_years, len(fut_dates)) for calendar dates."""
    date_to_idx: dict[int, int] = grid["date_to_idx"]
    p_row = grid["precip_mm"][cell_idx]
    t_row = grid["temp_c"][cell_idx]

    n_y = len(years)
    n_d = len(fut_dates)
    out_p = np.zeros((n_y, n_d), dtype=np.float64)
    out_t = np.zeros((n_y, n_d), dtype=np.float64)

    for yi, yr in enumerate(years):
        for di, ts in enumerate(fut_dates):
            m = int(ts.month)
            d = int(ts.day)
            if m == 2 and d > 28:
                d = 28
            key = yr * 10000 + m * 100 + d
            g_idx = date_to_idx.get(key)
            if g_idx is not None:
                out_p[yi, di] = float(p_row[g_idx])
                out_t[yi, di] = float(t_row[g_idx])
    return out_p, out_t


def _continue_dynamic_features_esp(
    fut_esp_dates: pd.DatetimeIndex,
    precip_scen: np.ndarray,
    temp_scen: np.ndarray,
    init_snow_bands: np.ndarray,
    init_emas: np.ndarray,
    hypso: object,
    lat_deg: float,
    *,
    lapse_c_per_100m: float = 0.65,
    t_snow_c: float = 0.0,
    melt_factor_mm_c: float = 3.0,
    n_bands: int = 5,
) -> np.ndarray:
    """Vectorized continuation of snow, PET, water balance, EMA, and DOY over ESP years.

    Returns array of shape (n_years, len(fut_esp_dates), len(DYNAMIC_COLS)).
    """
    n_y, n_d = precip_scen.shape
    out = np.zeros((n_y, n_d, len(DYNAMIC_COLS)), dtype=np.float32)

    band_elevs, median_elev = _band_elevations(hypso, n_bands)
    n_bands_eff = band_elevs.shape[0]
    lapse_offsets = lapse_c_per_100m * (band_elevs - median_elev) / 100.0

    # PET per day per year using Oudin formula (loop over n_y ~ 11, super fast)
    pet_all = np.zeros((n_y, n_d), dtype=np.float64)
    for yi in range(n_y):
        pet_y = np.asarray(oudin_pet(fut_esp_dates, temp_scen[yi], float(lat_deg)), dtype=np.float64)
        pet_all[yi] = np.where(np.isfinite(pet_y), np.maximum(pet_y, 0.0), 0.0)

    precip = np.where(np.isfinite(precip_scen), np.maximum(precip_scen, 0.0), 0.0)
    temp = np.where(np.isfinite(temp_scen), temp_scen, 10.0)

    # Vectorized elevation band degree day snow model across all n_y scenarios
    pack = np.repeat(init_snow_bands[None, :], n_y, axis=0).astype(np.float64)  # (n_y, n_bands_eff)
    liq_avg = np.zeros((n_y, n_d), dtype=np.float64)
    snow_avg = np.zeros((n_y, n_d), dtype=np.float64)
    melt_avg = np.zeros((n_y, n_d), dtype=np.float64)
    pack_avg = np.zeros((n_y, n_d), dtype=np.float64)

    for di in range(n_d):
        t_band = temp[:, di : di + 1] - lapse_offsets[None, :]  # (n_y, n_bands_eff)
        solid_frac = np.clip((t_snow_c + 1.0 - t_band) / 2.0, 0.0, 1.0)
        snow_p = precip[:, di : di + 1] * solid_frac
        liq_p = precip[:, di : di + 1] - snow_p
        pack = pack + snow_p
        deg_days = np.maximum(t_band - t_snow_c, 0.0)
        pot_melt = melt_factor_mm_c * deg_days
        melt = np.minimum(pack, pot_melt)
        pack = pack - melt

        liq_avg[:, di] = liq_p.mean(axis=1)
        snow_avg[:, di] = snow_p.mean(axis=1)
        melt_avg[:, di] = melt.mean(axis=1)
        pack_avg[:, di] = pack.mean(axis=1)

    eff_p = liq_avg + melt_avg
    wb = eff_p - pet_all

    # Vectorized EMA continuation matching pandas ewm(span=span, adjust=False)
    emas = np.zeros((len(EMA_SPANS), n_y, n_d), dtype=np.float64)
    for si, span in enumerate(EMA_SPANS):
        alpha = 2.0 / (span + 1.0)
        cur = np.full(n_y, float(init_emas[si]), dtype=np.float64)
        for di in range(n_d):
            cur = alpha * wb[:, di] + (1.0 - alpha) * cur
            emas[si, :, di] = cur

    doy = fut_esp_dates.day_of_year.to_numpy(dtype=np.float64)
    sin_doy = np.sin(2.0 * np.pi * doy / 365.25)[None, :]
    cos_doy = np.cos(2.0 * np.pi * doy / 365.25)[None, :]

    col_idx = {c: i for i, c in enumerate(DYNAMIC_COLS)}
    out[:, :, col_idx["precip_mm"]] = precip
    out[:, :, col_idx["temp_c"]] = temp
    out[:, :, col_idx["pet_mm"]] = pet_all
    out[:, :, col_idx["liquid_precip_mm"]] = liq_avg
    out[:, :, col_idx["snow_precip_mm"]] = snow_avg
    out[:, :, col_idx["snowmelt_mm"]] = melt_avg
    out[:, :, col_idx["effective_precip_mm"]] = eff_p
    out[:, :, col_idx["snowpack_mm"]] = pack_avg
    out[:, :, col_idx["water_balance_mm"]] = wb
    for si, span in enumerate(EMA_SPANS):
        out[:, :, col_idx[f"ema{span}"]] = emas[si]
    out[:, :, col_idx["sin_doy"]] = sin_doy
    out[:, :, col_idx["cos_doy"]] = cos_doy
    # upstream_flow_norm & has_upstream stay 0.0
    return out


def _initial_snow_bands(
    dates: pd.DatetimeIndex,
    precip_mm: np.ndarray,
    temp_c: np.ndarray,
    hypso: object,
    *,
    lapse_c_per_100m: float = 0.65,
    t_snow_c: float = 0.0,
    melt_factor_mm_c: float = 3.0,
    n_bands: int = 5,
) -> np.ndarray:
    """Compute ending per elevation band snowpack (mm) for seamless ESP continuation."""
    band_elevs, median_elev = _band_elevations(hypso, n_bands)
    p = np.where(np.isfinite(precip_mm), np.maximum(precip_mm, 0.0), 0.0)
    t = pd.Series(np.where(np.isfinite(temp_c), temp_c, np.nan)).interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
    packs = np.zeros(band_elevs.shape[0], dtype=np.float64)
    for bi, elev_band in enumerate(band_elevs):
        t_band = t - lapse_c_per_100m * (elev_band - median_elev) / 100.0
        solid_frac = np.clip((t_snow_c + 1.0 - t_band) / 2.0, 0.0, 1.0)
        snow_p = p * solid_frac
        pack = 0.0
        for i in range(len(dates)):
            pack += snow_p[i]
            deg = t_band[i] - t_snow_c
            if deg > 0.0 and pack > 0.0:
                m = min(pack, melt_factor_mm_c * deg)
                pack -= m
        packs[bi] = pack
    return packs


def _member_keys(daily: Mapping[str, Any], base: str) -> list[str]:
    keys: list[str] = []
    if base in daily:
        keys.append(base)
    member_suffixes = sorted(
        k for k in daily.keys() if k.startswith(f"{base}_member")
    )
    keys.extend(member_suffixes)
    return keys


def fetch_ecmwf_seas5_grid(
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    forecast_days: int = 100,
    batch_size: int = 8,
    delay_s: float = 1.5,
) -> dict[str, Any] | None:
    """Fetch live ECMWF SEAS5 51 member daily weather across French grid cells.

    Returns None if fewer than 80% of grid cells succeed so callers can fall back
    to the offline 11 year ESP climate grid.
    """
    n_cells = len(lats)
    if n_cells == 0:
        return None
    n_batches = (n_cells + batch_size - 1) // batch_size

    raw_cells: dict[int, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    ref_times: list[str] | None = None
    n_members_ref: int | None = None

    for b0 in range(0, n_cells, batch_size):
        b1 = min(n_cells, b0 + batch_size)
        lat_str = ",".join(f"{float(x):.4f}" for x in lats[b0:b1])
        lon_str = ",".join(f"{float(x):.4f}" for x in lons[b0:b1])
        payload = None
        for attempt in range(1, 5):
            try:
                resp = requests.get(
                    OPENMETEO_SEASONAL_URL,
                    params={
                        "latitude": lat_str,
                        "longitude": lon_str,
                        "daily": "precipitation_sum,temperature_2m_mean",
                        "forecast_days": int(forecast_days),
                        "models": "ecmwf_seas5",
                        "timezone": "UTC",
                    },
                    timeout=60,
                )
                if resp.status_code == 429:
                    wait = 3.0 * attempt * attempt
                    print(
                        f"  429 on SEAS5 batch {(b0 // batch_size) + 1}/{n_batches}, sleeping {wait:.0f}s...",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:
                wait = 3.0 * attempt
                print(
                    f"  retry {attempt} SEAS5 batch {(b0 // batch_size) + 1}/{n_batches}: {exc}",
                    flush=True,
                )
                time.sleep(wait)

        if payload is None:
            continue
        items = payload if isinstance(payload, list) else [payload]
        for offset, item in enumerate(items):
            daily = item.get("daily") or {}
            times = daily.get("time") or []
            p_keys = _member_keys(daily, "precipitation_sum")
            t_keys = _member_keys(daily, "temperature_2m_mean")
            n_m = min(len(p_keys), len(t_keys))
            if not times or n_m == 0:
                continue
            if ref_times is None:
                ref_times = list(times)
            if n_members_ref is None:
                n_members_ref = n_m
            n_use = min(n_m, n_members_ref)
            n_d = len(times)
            p_arr = np.zeros((n_use, n_d), dtype=np.float32)
            t_arr = np.zeros((n_use, n_d), dtype=np.float32)
            for mi in range(n_use):
                pv = pd.to_numeric(daily[p_keys[mi]], errors="coerce")
                pv = np.asarray(pv, dtype=np.float64)
                p_arr[mi] = np.where(np.isfinite(pv), np.maximum(pv, 0.0), 0.0).astype(np.float32)
                tv = pd.to_numeric(daily[t_keys[mi]], errors="coerce")
                ts = pd.Series(np.asarray(tv, dtype=np.float64)).interpolate(limit_direction="both").fillna(10.0)
                t_arr[mi] = ts.to_numpy(dtype=np.float32)
            raw_cells[b0 + offset] = (p_arr, t_arr, list(times))

        if b1 < n_cells:
            time.sleep(delay_s)

    if ref_times is None or n_members_ref is None or len(raw_cells) < 0.8 * n_cells:
        print(
            f"  SEAS5 coverage too low ({len(raw_cells)}/{n_cells}); falling back to 11yr ESP grid.",
            flush=True,
        )
        return None

    n_days = len(ref_times)
    dates_i32 = np.array([int(str(d).replace("-", "")) for d in ref_times], dtype=np.int32)
    date_to_idx = {int(d): i for i, d in enumerate(dates_i32.tolist())}
    precip_all = np.zeros((n_cells, n_members_ref, n_days), dtype=np.float32)
    temp_all = np.zeros((n_cells, n_members_ref, n_days), dtype=np.float32)
    valid_mask = np.zeros(n_cells, dtype=bool)
    for ci, (pa, ta, _) in raw_cells.items():
        if pa.shape[1] == n_days and pa.shape[0] == n_members_ref:
            precip_all[ci] = pa
            temp_all[ci] = ta
            valid_mask[ci] = True

    if int(valid_mask.sum()) < 0.8 * n_cells:
        return None

    # Fill any missing cell (<=20%) from nearest valid cell
    valid_idxs = np.flatnonzero(valid_mask)
    for ci in range(n_cells):
        if valid_mask[ci]:
            continue
        near = valid_idxs[nearest_grid_cell(float(lats[ci]), float(lons[ci]), lats[valid_idxs], lons[valid_idxs])]
        precip_all[ci] = precip_all[near]
        temp_all[ci] = temp_all[near]

    print(
        f"  Fetched ECMWF SEAS5 ({n_members_ref} members, {n_days} days, "
        f"{int(valid_mask.sum())}/{n_cells} exact cells).",
        flush=True,
    )
    return {
        "lats": np.asarray(lats, dtype=np.float64),
        "lons": np.asarray(lons, dtype=np.float64),
        "dates": dates_i32,
        "date_to_idx": date_to_idx,
        "precip_mm": precip_all,
        "temp_c": temp_all,
        "n_members": int(n_members_ref),
    }


def extract_seas5_weather_scenarios(
    seas5_grid: Mapping[str, Any],
    cell_idx: int,
    fut_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (precip, temp) arrays of shape (n_members, len(fut_dates)) from SEAS5 grid.

    Safely forward/backward fills dates outside the SEAS5 range so zero NaNs reach the LSTM.
    """
    date_to_idx: dict[int, int] = seas5_grid["date_to_idx"]
    p_cell = np.asarray(seas5_grid["precip_mm"][cell_idx], dtype=np.float64)
    t_cell = np.asarray(seas5_grid["temp_c"][cell_idx], dtype=np.float64)
    n_m, max_d = p_cell.shape
    n_d = len(fut_dates)
    out_p = np.zeros((n_m, n_d), dtype=np.float64)
    out_t = np.zeros((n_m, n_d), dtype=np.float64)
    last_valid = max(0, max_d - 1)
    for di, ts in enumerate(fut_dates):
        key = int(ts.year) * 10000 + int(ts.month) * 100 + int(ts.day)
        g_idx = date_to_idx.get(key)
        if g_idx is None:
            g_idx = last_valid if key > int(seas5_grid["dates"][-1]) else 0
        else:
            last_valid = g_idx
        out_p[:, di] = p_cell[:, g_idx]
        out_t[:, di] = t_cell[:, g_idx]
    return out_p, out_t


def _prepare_station_esp_inputs(
    model: RegionalLSTMForecaster,
    df: pd.DataFrame,
    meta: Mapping[str, object],
    issued_at: date,
    grid: Mapping[str, Any],
    *,
    nwp_days: int = NWP_DAYS,
    horizon: int = HORIZON_90D,
    years: Sequence[int] = ESP_YEARS,
    seas5_grid: Mapping[str, Any] | None = None,
    nwp_p10_p50_p90: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Prepare initial 180d encoder state and (n_members, 90, dyn_dim) future features."""
    frame = df.sort_index()
    t0 = pd.Timestamp(issued_at)
    seq_len = model.seq_len
    esp_days = horizon - nwp_days

    fut_all_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")
    fut_nwp_idx = fut_all_idx[:nwp_days]
    fut_esp_idx = fut_all_idx[nwp_days:]
    # Pad future ESP features to a multiple of 14 so every AR step has full 14 day decoder input.
    n_ar_steps = (esp_days + 13) // 14
    fut_esp_padded_idx = pd.date_range(fut_esp_idx[0], periods=n_ar_steps * 14, freq="D")

    if "precip_nwp" not in frame.columns or "temp_nwp" not in frame.columns:
        return None
    p_nwp = frame["precip_nwp"].reindex(fut_nwp_idx).to_numpy(dtype=np.float64)
    t_nwp = frame["temp_nwp"].reindex(fut_nwp_idx).to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(p_nwp)) or np.any(~np.isfinite(t_nwp)):
        return None

    lat_deg = float(meta.get("lat", 46.0)) if meta.get("lat") is not None else 46.0
    if not math.isfinite(lat_deg):
        lat_deg = 46.0
    hypso = meta.get("hypso")

    warm_start = t0 - pd.Timedelta(days=max(seq_len, 365) - 1)
    hist_idx = pd.date_range(warm_start, t0, freq="D")
    p_col = "precip_obs" if "precip_obs" in frame.columns else "precip_mm"
    t_col = "temp_obs" if "temp_obs" in frame.columns else "temp_c"
    hist_weather = pd.DataFrame(
        {
            "precip_mm": pd.to_numeric(frame[p_col].reindex(hist_idx), errors="coerce"),
            "temp_c": pd.to_numeric(frame[t_col].reindex(hist_idx), errors="coerce"),
        },
        index=hist_idx,
    )
    fut_nwp_weather = pd.DataFrame({"precip_mm": p_nwp, "temp_c": t_nwp}, index=fut_nwp_idx)
    comb_weather = pd.concat([hist_weather, fut_nwp_weather], axis=0)
    comb_dyn_df = build_dynamic_features(comb_weather, hypso, lat_deg, upstream_flow=None)
    comb_dyn_df = comb_dyn_df.loc[:, list(DYNAMIC_COLS)]

    past_idx = pd.date_range(t0 - pd.Timedelta(days=seq_len - 1), t0, freq="D")
    past_raw = np.where(np.isfinite(comb_dyn_df.reindex(past_idx).to_numpy(dtype=np.float64)),
                        comb_dyn_df.reindex(past_idx).to_numpy(dtype=np.float64), 0.0)
    nwp_raw = np.where(np.isfinite(comb_dyn_df.reindex(fut_nwp_idx).to_numpy(dtype=np.float64)),
                       comb_dyn_df.reindex(fut_nwp_idx).to_numpy(dtype=np.float64), 0.0)

    # Ending snow bands and EMAs at day 14 (end of NWP window)
    init_bands = _initial_snow_bands(
        comb_weather.index,
        comb_weather["precip_mm"].to_numpy(dtype=np.float64),
        comb_weather["temp_c"].to_numpy(dtype=np.float64),
        hypso,
    )
    init_emas = np.array([float(comb_dyn_df[f"ema{span}"].iloc[-1]) for span in EMA_SPANS], dtype=np.float64)

    # Extract ensemble weather scenarios for days 15..98 (ECMWF SEAS5 51m or offline 11yr ESP)
    cell_idx = nearest_grid_cell(lat_deg, float(meta.get("lon", 2.0)), grid["lats"], grid["lons"])
    if seas5_grid is not None:
        p_esp, t_esp = extract_seas5_weather_scenarios(seas5_grid, cell_idx, fut_esp_padded_idx)
    else:
        p_esp, t_esp = extract_esp_weather_scenarios(grid, cell_idx, fut_esp_padded_idx, years=years)
    n_y = int(p_esp.shape[0])
    esp_raw = _continue_dynamic_features_esp(
        fut_esp_padded_idx, p_esp, t_esp, init_bands, init_emas, hypso, lat_deg
    )  # (n_members, n_ar_steps*14, dyn_dim)

    q_mean = _resolve_q_mean(frame, meta)
    static_z = model._standardize_static(
        extract_static_vector(meta, feature_names=model.static_feature_names)
    )

    flow_series = (
        frame["flow_m3s"].astype(np.float64)
        if "flow_m3s" in frame.columns
        else pd.Series(np.nan, index=frame.index, dtype=np.float64)
    )
    q_past = flow_series.reindex(past_idx).to_numpy(dtype=np.float64)
    has_y_past = np.isfinite(q_past) & (q_past >= 0.0)
    y_past = np.where(has_y_past, to_log_norm(np.where(has_y_past, q_past, 0.0), q_mean), 0.0).astype(np.float32)

    if nwp_p10_p50_p90 is not None:
        p10_nwp, p50_nwp, p90_nwp = nwp_p10_p50_p90
    else:
        out_nwp = model.predict(frame, dict(meta), [issued_at], horizon=nwp_days, weather_mode="nwp", device="cpu")
        p10_nwp, p50_nwp, p90_nwp = out_nwp["p10"][0], out_nwp["p50"][0], out_nwp["p90"][0]

    # Build initial 180d encoder state ending at day 14 with deterministic quantile seeding
    # across the NWP p10..p50..p90 interval so Day 15 inherits Day 14 uncertainty (no pinch).
    p10_arr = np.maximum(np.asarray(p10_nwp, dtype=np.float64), 0.0)
    p50_arr = np.maximum(np.asarray(p50_nwp, dtype=np.float64), 0.0)
    p90_arr = np.maximum(np.asarray(p90_nwp, dtype=np.float64), p50_arr)
    y_nwp_log = to_log_norm(p50_arr, q_mean).astype(np.float64)
    log_p10 = to_log_norm(np.minimum(p10_arr, p50_arr), q_mean).astype(np.float64)
    log_p90 = to_log_norm(p90_arr, q_mean).astype(np.float64)
    sigma_log = np.maximum((log_p90 - log_p10) / (2.0 * 1.2815515655446004), 0.0)

    # Fixed coprime permutation decorrelates initial state quantile from SEAS5 member index.
    step_p = 17 if n_y > 17 and math.gcd(17, n_y) == 1 else (3 if n_y > 3 and math.gcd(3, n_y) == 1 else 1)
    ranks = np.array([(((m * step_p) % n_y) + 0.5) / n_y for m in range(n_y)], dtype=np.float64)
    z_offsets = np.clip(norm.ppf(ranks), -2.2, 2.2)  # (n_y,)

    full_dyn_past_nwp = np.concatenate([past_raw, nwp_raw], axis=0)  # (seq_len + 14, dyn_dim)
    dyn_z_0 = model._standardize_dyn(full_dyn_past_nwp[nwp_days:])  # (seq_len, dyn_dim)
    y_0_base = np.concatenate([y_past[nwp_days:], y_nwp_log.astype(np.float32)], axis=0)
    y_0_members = np.repeat(y_0_base[None, :], n_y, axis=0).astype(np.float32)
    y_0_members[:, -nwp_days:] = (y_nwp_log[None, :] + z_offsets[:, None] * sigma_log[None, :]).astype(np.float32)
    has_0 = np.concatenate([has_y_past[nwp_days:].astype(np.float32), np.ones(nwp_days, dtype=np.float32)], axis=0)

    esp_z = model._standardize_dyn(esp_raw)  # (n_members, n_ar_steps*14, dyn_dim)
    esp_dec_z = _mask_upstream_features(esp_z)

    return {
        "q_mean": float(q_mean),
        "static_z": static_z,
        "dyn_z_0": dyn_z_0,
        "y_0": y_0_base,
        "y_0_members": y_0_members,
        "has_0": has_0,
        "esp_z": esp_z,
        "esp_dec_z": esp_dec_z,
        "p10_nwp": p10_arr,
        "p50_nwp": p50_arr,
        "p90_nwp": p90_arr,
        "n_ar_steps": n_ar_steps,
        "n_y": n_y,
    }


def rollout_90d_esp_batch(
    model: RegionalLSTMForecaster,
    station_items: list[tuple[str, dict[str, Any]]],
    *,
    nwp_days: int = NWP_DAYS,
    horizon: int = HORIZON_90D,
    batch_size: int = 512,
    device: str = "cpu",
) -> dict[str, dict[str, np.ndarray]]:
    """Run batched autoregressive ESP rollout for days 15..90 across all stations and years.

    Returns {station_id: {"p10": (90,), "p50": (90,), "p90": (90,), "members": (n_y, 76)}}.
    """
    if not station_items:
        return {}
    if device == "cpu":
        torch.backends.mkldnn.enabled = False
    dev = torch.device(device)
    model.model.to(dev)
    model.model.eval()

    n_st = len(station_items)
    n_y = station_items[0][1]["n_y"]
    n_ar_steps = station_items[0][1]["n_ar_steps"]
    esp_days = horizon - nwp_days
    total_traj = n_st * n_y
    seq_len = model.seq_len
    dyn_dim = len(DYNAMIC_COLS)
    static_dim = len(model.static_feature_names)

    # Flatten (station, year) trajectories into contiguous arrays
    enc_dyn = np.empty((total_traj, seq_len, dyn_dim), dtype=np.float32)
    enc_y = np.empty((total_traj, seq_len), dtype=np.float32)
    enc_has = np.empty((total_traj, seq_len), dtype=np.float32)
    static = np.empty((total_traj, static_dim), dtype=np.float32)
    esp_z_all = np.empty((total_traj, n_ar_steps * 14, dyn_dim), dtype=np.float32)
    esp_dec_all = np.empty((total_traj, n_ar_steps * 14, dyn_dim), dtype=np.float32)
    q_means = np.empty(n_st, dtype=np.float64)

    for si, (_, item) in enumerate(station_items):
        r0 = si * n_y
        r1 = r0 + n_y
        enc_dyn[r0:r1] = item["dyn_z_0"][None, :, :]
        y_mem = item.get("y_0_members")
        enc_y[r0:r1] = y_mem if y_mem is not None else item["y_0"][None, :]
        enc_has[r0:r1] = item["has_0"][None, :]
        static[r0:r1] = item["static_z"][None, :]
        esp_z_all[r0:r1] = item["esp_z"]
        esp_dec_all[r0:r1] = item["esp_dec_z"]
        q_means[si] = item["q_mean"]

    esp_preds_log = np.empty((total_traj, n_ar_steps * 14), dtype=np.float32)

    with torch.no_grad():
        for step in range(n_ar_steps):
            s0 = step * 14
            s1 = s0 + 14
            step_pred = np.empty((total_traj, 14), dtype=np.float32)
            for b0 in range(0, total_traj, batch_size):
                b1 = min(total_traj, b0 + batch_size)
                ed = torch.from_numpy(enc_dyn[b0:b1]).to(dev)
                ey = torch.from_numpy(enc_y[b0:b1]).to(dev)
                eh = torch.from_numpy(enc_has[b0:b1]).to(dev)
                st = torch.from_numpy(static[b0:b1]).to(dev)
                dd = torch.from_numpy(esp_dec_all[b0:b1, s0:s1, :]).to(dev)
                yl = ey[:, -1]
                _, yp50, _ = model.model(ed, ey, eh, st, dd, yl)
                step_pred[b0:b1] = yp50.cpu().numpy()

            esp_preds_log[:, s0:s1] = step_pred
            # Advance 180 day encoder window by 14 days
            enc_dyn = np.concatenate([enc_dyn[:, 14:, :], esp_z_all[:, s0:s1, :]], axis=1)
            enc_y = np.concatenate([enc_y[:, 14:], step_pred], axis=1)
            enc_has = np.concatenate([enc_has[:, 14:], np.ones((total_traj, 14), dtype=np.float32)], axis=1)

    results: dict[str, dict[str, np.ndarray]] = {}
    for si, (sid, item) in enumerate(station_items):
        r0 = si * n_y
        r1 = r0 + n_y
        members_log = esp_preds_log[r0:r1, :esp_days]
        members_q = from_log_norm(members_log, q_means[si])  # (n_y, esp_days)
        esp_p10, esp_p50, esp_p90 = np.nanpercentile(members_q, [10, 50, 90], axis=0)
        p10 = np.concatenate([item["p10_nwp"], esp_p10], axis=0)
        p50 = np.concatenate([item["p50_nwp"], esp_p50], axis=0)
        p90 = np.concatenate([item["p90_nwp"], esp_p90], axis=0)
        p10 = np.minimum(np.maximum(0.0, p10), p50)
        p90 = np.maximum(np.maximum(0.0, p90), p50)
        results[sid] = {"p10": p10, "p50": p50, "p90": p90, "members": members_q}
    return results


def _empirical_drought_probs(
    members_q: np.ndarray,
    thresholds_by_day: Sequence[tuple[float, float, float, float] | None],
) -> list[list[int]]:
    """Compute exact empirical 5 class PREMHYCE integer percentages [Bon, Vig, Al, AR, Cr]."""
    n_days = members_q.shape[1]
    out: list[list[int]] = []
    for d in range(n_days):
        th = thresholds_by_day[d] if d < len(thresholds_by_day) else None
        vals = members_q[:, d]
        vals = vals[np.isfinite(vals)]
        if th is None or vals.size == 0:
            out.append([0, 0, 0, 0, 0])
            continue
        q05, q10, q15, q25 = th
        n = float(vals.size)
        cr = int(np.sum(vals <= q05))
        ar = int(np.sum((vals > q05) & (vals <= q10)))
        al = int(np.sum((vals > q10) & (vals <= q15)))
        vg = int(np.sum((vals > q15) & (vals <= q25)))
        bn = int(np.sum(vals > q25))
        raw = [100.0 * x / n for x in (bn, vg, al, ar, cr)]
        floored = [int(math.floor(x)) for x in raw]
        rem = 100 - sum(floored)
        if rem > 0:
            order = sorted(range(5), key=lambda i: raw[i] - floored[i], reverse=True)
            for k in order[:rem]:
                floored[k] += 1
        out.append(floored)
    return out


def _station_thresholds_for_dates(
    meta: Mapping[str, Any],
    esp_dates: Sequence[str],
    mode: str,
) -> list[tuple[float, float, float, float] | None]:
    out: list[tuple[float, float, float, float] | None] = []
    if mode == "seasonal":
        mq = meta.get("monthly_q") or {}
        for d_str in esp_dates:
            m_key = str(int(str(d_str).split("-")[1]))
            mv = mq.get(m_key)
            if mv and len(mv) >= 4:
                out.append((float(mv[0]), float(mv[1]), float(mv[2]), float(mv[3])))
            else:
                out.append(None)
    else:
        keys = ("q05_train", "q10_train", "q15_train", "q25_train")
        if all(meta.get(k) is not None for k in keys):
            th = (float(meta["q05_train"]), float(meta["q10_train"]), float(meta["q15_train"]), float(meta["q25_train"]))
            out = [th] * len(esp_dates)
        else:
            out = [None] * len(esp_dates)
    return out


def _round_list(arr: np.ndarray, ndigits: int = 3) -> list[float | None]:
    out: list[float | None] = []
    for x in arr:
        fx = float(x)
        out.append(round(fx, ndigits) if math.isfinite(fx) else None)
    return out


def run_live_seasonal_90d(
    lstm: RegionalLSTMForecaster,
    stations: list[dict[str, Any]],
    frames_by_id: dict[str, pd.DataFrame],
    nwp_14d_by_id: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    issued_at: date,
    *,
    output_path: Path = LIVE_90D_PATH,
    grid_path: Path = ESP_GRID_PATH,
    device: str = "cpu",
    checkpoint_name: str = "regional_lstm_200.pt",
    use_seas5: bool = True,
    chunk_size: int = 100,
) -> dict[str, Any]:
    """Generate and save gzipped 90 day seasonal forecasts (ECMWF SEAS5 51m or ESP 11yr)."""
    t0 = time.perf_counter()
    grid = load_esp_climate_grid(grid_path)
    seas5_grid: dict[str, Any] | None = None
    if use_seas5:
        print(
            f"Fetching live ECMWF SEAS5 seasonal weather for {len(grid['lats'])} French grid cells...",
            flush=True,
        )
        try:
            seas5_grid = fetch_ecmwf_seas5_grid(grid["lats"], grid["lons"])
        except Exception as exc:
            print(f"  Warning: ECMWF SEAS5 fetch failed ({exc}); using 11yr ESP grid.", flush=True)
            seas5_grid = None

    weather_source = "ecmwf_seas5" if seas5_grid is not None else "esp_11yr"
    n_members = int(seas5_grid["n_members"]) if seas5_grid is not None else len(ESP_YEARS)

    forecast_dates = [
        (issued_at + timedelta(days=k)).isoformat() for k in range(1, HORIZON_90D + 1)
    ]
    esp_dates = forecast_dates[NWP_DAYS:]
    meta_by_id = {str(s["station_id"]): s for s in stations}

    stations_out: dict[str, Any] = {}
    pending: list[tuple[str, dict[str, Any]]] = []

    def _flush_chunk(chunk: list[tuple[str, dict[str, Any]]]) -> None:
        if not chunk:
            return
        rollouts = rollout_90d_esp_batch(lstm, chunk, device=device, batch_size=512)
        for sid, res in rollouts.items():
            smeta = meta_by_id.get(sid, {})
            th_seas = _station_thresholds_for_dates(smeta, esp_dates, "seasonal")
            th_ann = _station_thresholds_for_dates(smeta, esp_dates, "annual")
            entry: dict[str, Any] = {
                "p10": _round_list(res["p10"], 2),
                "p50": _round_list(res["p50"], 2),
                "p90": _round_list(res["p90"], 2),
            }
            if any(t is not None for t in th_seas):
                entry["probs_seasonal"] = _empirical_drought_probs(res["members"], th_seas)
            if any(t is not None for t in th_ann):
                entry["probs_annual"] = _empirical_drought_probs(res["members"], th_ann)
            stations_out[sid] = entry

    for meta in stations:
        sid = str(meta["station_id"])
        df = frames_by_id.get(sid)
        nwp = nwp_14d_by_id.get(sid)
        if df is None or df.empty or nwp is None:
            continue
        item = _prepare_station_esp_inputs(
            lstm, df, meta, issued_at, grid, seas5_grid=seas5_grid, nwp_p10_p50_p90=nwp
        )
        if item is not None:
            pending.append((sid, item))
        if len(pending) >= chunk_size:
            _flush_chunk(pending)
            pending.clear()
    _flush_chunk(pending)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_at": issued_at.isoformat(),
        "horizon_days": HORIZON_90D,
        "nwp_days": NWP_DAYS,
        "weather_source": weather_source,
        "ensemble_members": n_members,
        "esp_years": list(ESP_YEARS) if weather_source == "esp_11yr" else None,
        "forecast_dates": forecast_dates,
        "checkpoint": checkpoint_name,
        "coverage": {
            "stations_total": len(stations),
            "stations_with_90d": len(stations_out),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "stations": stations_out,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    output_path.write_bytes(gzip.compress(raw, compresslevel=9))
    print(
        f"Wrote {output_path} ({output_path.stat().st_size / 1024:.1f} KB gz) | "
        f"source={weather_source} ({n_members} members), "
        f"stations={len(stations_out)}/{len(stations)} in {payload['runtime_seconds']:.1f}s.",
        flush=True,
    )
    return payload


def main() -> None:
    """Standalone generator reusing live_forecasts_latest.json + Hub'Eau + 11yr climate grid.

    Intended for local generation when OpenMeteo rate limits prevent a full live fetch.
    """
    from concurrent.futures import ThreadPoolExecutor
    from benchmark.multi_basin.run_live_forecasts import fetch_hubeau_flow

    live = json.loads(LIVE_14D_PATH.read_text(encoding="utf-8"))
    issued_at = date.fromisoformat(live["issued_at"])
    stations = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    grid = load_esp_climate_grid(ESP_GRID_PATH)
    lstm_ckpt = ARTIFACTS_DIR / "regional_lstm_200.pt"
    lstm = RegionalLSTMForecaster.load(lstm_ckpt)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(
        f"Standalone 90d ESP generation (issued_at={issued_at}, device={device}, "
        f"stations={len(stations)})...",
        flush=True,
    )
    hist_start = issued_at - timedelta(days=365)

    def _fetch(sid: str) -> tuple[str, pd.Series]:
        try:
            return sid, fetch_hubeau_flow(sid, hist_start, end_date=issued_at)
        except Exception:
            return sid, pd.Series(dtype=np.float64)

    print("Fetching Hub'Eau daily flows (past 365 days) for 654 stations...", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        flow_map = dict(pool.map(lambda s: _fetch(str(s["station_id"])), stations))

    hist_idx = pd.date_range(pd.Timestamp(hist_start), pd.Timestamp(issued_at), freq="D")
    fut_idx = pd.to_datetime(live["forecast_dates"][:NWP_DAYS])
    full_idx = hist_idx.append(fut_idx)

    # Build station frames using live 14d forecast rain + climate grid past weather
    # (temperature from nearest grid cell climatology; precip from live_forecasts_latest.json for days 1..14)
    frames_by_id: dict[str, pd.DataFrame] = {}
    nwp_by_id: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    live_stations = live.get("stations") or {}

    for meta in stations:
        sid = str(meta["station_id"])
        rec = live_stations.get(sid)
        if not rec:
            continue
        fc = (rec.get("forecasts") or {}).get("regional_lstm") or {}
        p10, p50, p90 = fc.get("p10") or [], fc.get("p50") or [], fc.get("p90") or []
        if len(p50) < NWP_DAYS or any(x is None for x in p50[:NWP_DAYS]):
            continue
        lat = float(meta.get("lat", 46.0))
        lon = float(meta.get("lon", 2.0))
        cidx = nearest_grid_cell(lat, lon, grid["lats"], grid["lons"])
        hp, ht = extract_esp_weather_scenarios(grid, cidx, hist_idx, years=ESP_YEARS)
        fp_clim, ft_clim = extract_esp_weather_scenarios(grid, cidx, fut_idx, years=ESP_YEARS)
        p_hist = np.nanmedian(hp, axis=0)
        t_hist = np.nanmedian(ht, axis=0)
        fp_live = rec.get("forecast_precip_mm") or []
        p_nwp = np.array(
            [float(fp_live[i]) if (i < len(fp_live) and fp_live[i] is not None) else float(fp_clim.mean(axis=0)[i]) for i in range(NWP_DAYS)],
            dtype=np.float64,
        )
        t_nwp = np.nanmedian(ft_clim, axis=0)

        df = pd.DataFrame(index=full_idx)
        df["flow_m3s"] = flow_map.get(sid, pd.Series(dtype=np.float64)).reindex(full_idx).to_numpy(dtype=np.float64)
        df["precip_obs"] = np.concatenate([p_hist, np.full(NWP_DAYS, np.nan)])
        df["temp_obs"] = np.concatenate([t_hist, np.full(NWP_DAYS, np.nan)])
        df["precip_nwp"] = np.concatenate([np.full(len(hist_idx), np.nan), p_nwp])
        df["temp_nwp"] = np.concatenate([np.full(len(hist_idx), np.nan), t_nwp])

        frames_by_id[sid] = df
        nwp_by_id[sid] = (
            np.asarray(p10[:NWP_DAYS], dtype=np.float64),
            np.asarray(p50[:NWP_DAYS], dtype=np.float64),
            np.asarray(p90[:NWP_DAYS], dtype=np.float64),
        )

    run_live_seasonal_90d(
        lstm,
        stations,
        frames_by_id,
        nwp_by_id,
        issued_at,
        device=device,
        checkpoint_name=lstm_ckpt.name,
    )


if __name__ == "__main__":
    main()
