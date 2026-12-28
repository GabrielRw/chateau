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
import torch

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
    nwp_p10_p50_p90: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Prepare initial 180d encoder state and (n_y, 90, dyn_dim) future features."""
    frame = df.sort_index()
    t0 = pd.Timestamp(issued_at)
    seq_len = model.seq_len
    n_y = len(years)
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

    # Extract 11 historical climate scenarios for days 15..98 (padded to multiple of 14)
    cell_idx = nearest_grid_cell(lat_deg, float(meta.get("lon", 2.0)), grid["lats"], grid["lons"])
    p_esp, t_esp = extract_esp_weather_scenarios(grid, cell_idx, fut_esp_padded_idx, years=years)
    esp_raw = _continue_dynamic_features_esp(
        fut_esp_padded_idx, p_esp, t_esp, init_bands, init_emas, hypso, lat_deg
    )  # (n_y, n_ar_steps*14, dyn_dim)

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

    # Build initial 180d encoder state ending at day 14 (shift forward by 14 days, fill days 1..14 with p50_nwp)
    y_nwp_log = to_log_norm(np.maximum(p50_nwp, 0.0), q_mean).astype(np.float32)
    full_dyn_past_nwp = np.concatenate([past_raw, nwp_raw], axis=0)  # (seq_len + 14, dyn_dim)
    dyn_z_0 = model._standardize_dyn(full_dyn_past_nwp[nwp_days:])  # (seq_len, dyn_dim)
    y_0 = np.concatenate([y_past[nwp_days:], y_nwp_log], axis=0).astype(np.float32)
    has_0 = np.concatenate([has_y_past[nwp_days:].astype(np.float32), np.ones(nwp_days, dtype=np.float32)], axis=0)

    esp_z = model._standardize_dyn(esp_raw)  # (n_y, n_ar_steps*14, dyn_dim)
    esp_dec_z = _mask_upstream_features(esp_z)

    return {
        "q_mean": float(q_mean),
        "static_z": static_z,
        "dyn_z_0": dyn_z_0,
        "y_0": y_0,
        "has_0": has_0,
        "esp_z": esp_z,
        "esp_dec_z": esp_dec_z,
        "p10_nwp": np.asarray(p10_nwp, dtype=np.float64),
        "p50_nwp": np.asarray(p50_nwp, dtype=np.float64),
        "p90_nwp": np.asarray(p90_nwp, dtype=np.float64),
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
        enc_y[r0:r1] = item["y_0"][None, :]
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
) -> dict[str, Any]:
    """Generate and save gzipped 90 day ESP forecasts for all stations."""
    t0 = time.perf_counter()
    grid = load_esp_climate_grid(grid_path)
    items: list[tuple[str, dict[str, Any]]] = []
    for meta in stations:
        sid = str(meta["station_id"])
        df = frames_by_id.get(sid)
        nwp = nwp_14d_by_id.get(sid)
        if df is None or df.empty or nwp is None:
            continue
        item = _prepare_station_esp_inputs(
            lstm, df, meta, issued_at, grid, nwp_p10_p50_p90=nwp
        )
        if item is not None:
            items.append((sid, item))

    rollouts = rollout_90d_esp_batch(lstm, items, device=device, batch_size=512)
    forecast_dates = [
        (issued_at + timedelta(days=k)).isoformat() for k in range(1, HORIZON_90D + 1)
    ]
    stations_out = {
        sid: {
            "p10": _round_list(res["p10"], 2),
            "p50": _round_list(res["p50"], 2),
            "p90": _round_list(res["p90"], 2),
        }
        for sid, res in rollouts.items()
    }
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_at": issued_at.isoformat(),
        "horizon_days": HORIZON_90D,
        "nwp_days": NWP_DAYS,
        "esp_years": list(ESP_YEARS),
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
