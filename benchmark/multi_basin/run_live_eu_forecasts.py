"""Generate daily live 1 to 90 day forecasts for England (UK EA) and Germany (PEGELONLINE).

Uses the compact Pan European checkpoint benchmark/multi_basin/artifacts/regional_lstm_eu.pt.gz.
Maintains a persistent rolling flow history file (eu_flow_history.json.gz) so German PEGELONLINE
gauges organically accumulate from 31 days up to 180+ days across daily GitHub Actions runs.

Outputs:
  - benchmark/multi_basin/results/eu_flow_history.json.gz
  - benchmark/multi_basin/results/live_forecasts_eu_latest.json.gz

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.run_live_eu_forecasts
"""

from __future__ import annotations

import gzip
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch

from benchmark.multi_basin.eval_cross_country import _fetch_nasa_power_point
from benchmark.multi_basin.run_live_forecasts import (
    DISPLAY_HISTORY_DAYS,
    HORIZON_DAYS,
    _latest_observed_flow,
    _merge_arch_and_fcst,
    _round_list,
    build_station_live_frame,
)
from benchmark.multi_basin.seasonal_90d import (
    HORIZON_90D,
    NWP_DAYS,
    _empirical_drought_probs,
    _prepare_station_esp_inputs,
    _station_thresholds_for_dates,
    extract_seas5_weather_scenarios,
    fetch_ecmwf_seas5_grid,
    nearest_grid_cell,
    rollout_90d_esp_batch,
)
from model.hydro import RegionalLSTMForecaster

BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
STATIONS_EU_PATH = BENCHMARK_DIR / "stations_eu.json"
EU_CKPT_PATH = ARTIFACTS_DIR / "regional_lstm_eu.pt.gz"
HISTORY_PATH = RESULTS_DIR / "eu_flow_history.json.gz"
OUT_PATH = RESULTS_DIR / "live_forecasts_eu_latest.json.gz"

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PEGEL_BASE = "https://pegelonline.wsv.de/webservices/rest-api/v2/stations"
MAX_KEEP_DAYS = 210
GRID_DEG = 0.75
SEAS5_GRID_DEG = 1.5


def _load_history() -> dict[str, dict[str, float]]:
    if not HISTORY_PATH.is_file():
        return {}
    try:
        return json.loads(gzip.decompress(HISTORY_PATH.read_bytes()).decode("utf-8"))
    except (OSError, ValueError):
        return {}


def _save_history(history: dict[str, dict[str, float]], cutoff: str) -> None:
    pruned: dict[str, dict[str, float]] = {}
    for sid, dmap in sorted(history.items()):
        keep = {d: round(float(v), 4) for d, v in sorted(dmap.items()) if d >= cutoff and math.isfinite(float(v))}
        if keep:
            pruned[sid] = keep
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_bytes(gzip.compress(json.dumps(pruned, separators=(",", ":")).encode("utf-8"), compresslevel=9))


def _fetch_ea_recent_flow(station: dict[str, Any], since_date: str) -> tuple[str, pd.Series]:
    sid = station["station_id"]
    mid = station["ea_measure_id"]
    url = f"https://environment.data.gov.uk/hydrology/id/measures/{mid}/readings.json"
    for attempt in range(3):
        try:
            r = requests.get(url, params={"mineq-date": since_date, "_limit": 400}, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return sid, pd.Series(dtype=np.float64)
            pts = r.json().get("items") or []
            rows = [(p["date"], float(p["value"])) for p in pts if p.get("value") is not None and float(p["value"]) >= 0.0]
            if not rows:
                return sid, pd.Series(dtype=np.float64)
            dates = pd.to_datetime([x[0] for x in rows], errors="coerce").normalize()
            vals = [x[1] for x in rows]
            return sid, pd.Series(vals, index=dates, dtype=np.float64).groupby(level=0).mean().sort_index()
        except requests.RequestException:
            if attempt == 2:
                return sid, pd.Series(dtype=np.float64)
            time.sleep(1.5 * (attempt + 1))
    return sid, pd.Series(dtype=np.float64)


def _fetch_pegel_recent_flow(station: dict[str, Any]) -> tuple[str, pd.Series]:
    sid = station["station_id"]
    uid = station["pegelonline_uuid"]
    url = f"{PEGEL_BASE}/{uid}/Q/measurements.json"
    for attempt in range(3):
        try:
            r = requests.get(url, params={"start": "P31D"}, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return sid, pd.Series(dtype=np.float64)
            pts = r.json()
            dates, vals = [], []
            for p in pts:
                v = p.get("value")
                ts = p.get("timestamp")
                if v is not None and ts and float(v) >= 0.0:
                    dates.append(str(ts)[:10])
                    vals.append(float(v))
            if not dates:
                return sid, pd.Series(dtype=np.float64)
            df = pd.DataFrame({"d": pd.to_datetime(dates), "v": vals})
            ser = df.groupby("d")["v"].mean().sort_index()
            return sid, ser.astype(np.float64)
        except requests.RequestException:
            if attempt == 2:
                return sid, pd.Series(dtype=np.float64)
            time.sleep(1.5 * (attempt + 1))
    return sid, pd.Series(dtype=np.float64)


def _fetch_forecast_grid(points: list[tuple[float, float]]) -> dict[tuple[float, float], pd.DataFrame]:
    out: dict[tuple[float, float], pd.DataFrame] = {}
    batch_size = 10
    for i in range(0, len(points), batch_size):
        chunk = points[i : i + batch_size]
        lats = ",".join(f"{lat:.4f}" for lat, _ in chunk)
        lons = ",".join(f"{lon:.4f}" for _, lon in chunk)
        for attempt in range(4):
            try:
                r = requests.get(
                    OPENMETEO_FORECAST_URL,
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "daily": "precipitation_sum,temperature_2m_mean",
                        "past_days": 92,
                        "forecast_days": 15,
                        "timezone": "UTC",
                    },
                    timeout=30,
                )
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                r.raise_for_status()
                payload = r.json()
                items = payload if isinstance(payload, list) else [payload]
                for pt, item in zip(chunk, items):
                    daily = item.get("daily") or {}
                    idx = pd.to_datetime(daily.get("time") or []).normalize()
                    out[pt] = pd.DataFrame(
                        {
                            "precip_mm": pd.to_numeric(daily.get("precipitation_sum"), errors="coerce"),
                            "temp_c": pd.to_numeric(daily.get("temperature_2m_mean"), errors="coerce"),
                        },
                        index=idx,
                    )
                break
            except requests.RequestException:
                time.sleep(2.0 * (attempt + 1))
        if i + batch_size < len(points):
            time.sleep(0.8)
    return out


def _warm_start_flow(ser: pd.Series, issued_at: date, warm_days: int = 195) -> tuple[pd.Series, int]:
    """Return flow series with gaps prior to oldest reading warm started from station median."""
    if ser.empty:
        return ser, 0
    real_days = int(ser.notna().sum())
    start_ts = pd.Timestamp(issued_at - timedelta(days=warm_days))
    full_idx = pd.date_range(start_ts, pd.Timestamp(issued_at), freq="D")
    reidx = ser.reindex(full_idx)
    if reidx.isna().all():
        return reidx, 0
    first_valid = reidx.first_valid_index()
    med_val = float(np.nanmedian(ser.to_numpy(dtype=np.float64)))
    if first_valid is not None and first_valid > start_ts:
        reidx.loc[start_ts : first_valid - pd.Timedelta(days=1)] = med_val
    return reidx, real_days


def main() -> None:
    torch.backends.mkldnn.enabled = False
    t0 = time.perf_counter()
    if not STATIONS_EU_PATH.is_file():
        raise FileNotFoundError(f"Missing {STATIONS_EU_PATH}; run build_stations_eu first.")
    if not EU_CKPT_PATH.is_file():
        raise FileNotFoundError(f"Missing {EU_CKPT_PATH}.")

    stations: list[dict[str, Any]] = json.loads(STATIONS_EU_PATH.read_text(encoding="utf-8"))
    issued_at = date.today()
    since_uk = (issued_at - timedelta(days=200)).isoformat()
    cutoff_keep = (issued_at - timedelta(days=MAX_KEEP_DAYS)).isoformat()

    print(f"Loading Pan European model {EU_CKPT_PATH.name}...", flush=True)
    lstm = RegionalLSTMForecaster.load(EU_CKPT_PATH)

    # 1. Fetch live flows and merge into persistent rolling history
    uk_st = [s for s in stations if s.get("country") == "UK"]
    de_st = [s for s in stations if s.get("country") == "DE"]
    history = _load_history()

    print(f"Fetching live flows: {len(uk_st)} UK EA + {len(de_st)} DE PEGELONLINE...", flush=True)
    raw_flows: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for sid, ser in pool.map(lambda s: _fetch_ea_recent_flow(s, since_uk), uk_st):
            raw_flows[sid] = ser
        for sid, ser in pool.map(_fetch_pegel_recent_flow, de_st):
            raw_flows[sid] = ser

    merged_flows: dict[str, pd.Series] = {}
    real_hist_days: dict[str, int] = {}
    for s in stations:
        sid = s["station_id"]
        prev = history.get(sid, {})
        combined = dict(prev)
        fresh = raw_flows.get(sid, pd.Series(dtype=np.float64))
        for ts, val in fresh.items():
            if math.isfinite(float(val)):
                combined[pd.Timestamp(ts).date().isoformat()] = float(val)
        history[sid] = combined
        if combined:
            ser_all = pd.Series(
                list(combined.values()),
                index=pd.to_datetime(list(combined.keys())),
                dtype=np.float64,
            ).sort_index()
            ws, rdays = _warm_start_flow(ser_all, issued_at)
            merged_flows[sid] = ws
            real_hist_days[sid] = rdays
        else:
            merged_flows[sid] = pd.Series(dtype=np.float64)
            real_hist_days[sid] = 0

    _save_history(history, cutoff_keep)

    # 2. Fetch past 200d weather via NASA POWER (zero 429s) + live 14d NWP via OpenMeteo Forecast
    grid_by_sid: dict[str, tuple[float, float]] = {}
    grid_pts: set[tuple[float, float]] = set()
    for s in stations:
        gpt = (
            round(round(float(s["lat"]) / GRID_DEG) * GRID_DEG, 4),
            round(round(float(s["lon"]) / GRID_DEG) * GRID_DEG, 4),
        )
        grid_by_sid[s["station_id"]] = gpt
        grid_pts.add(gpt)
    pts_sorted = sorted(grid_pts)
    start_arch = (issued_at - timedelta(days=200)).strftime("%Y%m%d")
    end_arch = (issued_at - timedelta(days=1)).strftime("%Y%m%d")
    print(f"Fetching past 200d NASA POWER weather for {len(pts_sorted)} EU grid cells...", flush=True)

    def _fetch_arch_one(pt: tuple[float, float]) -> tuple[tuple[float, float], pd.DataFrame]:
        try:
            df_p = _fetch_nasa_power_point(pt[0], pt[1], start_arch, end_arch)
            return pt, df_p.rename(columns={"precip_obs": "precip_mm", "temp_obs": "temp_c"})
        except Exception as exc:
            print(f"  Warning: NASA POWER failed for {pt}: {exc}", flush=True)
            return pt, pd.DataFrame(columns=["precip_mm", "temp_c"])

    arch_map: dict[tuple[float, float], pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for pt, df_p in pool.map(_fetch_arch_one, pts_sorted):
            arch_map[pt] = df_p

    print(f"Fetching live 14d OpenMeteo NWP for {len(pts_sorted)} EU grid cells...", flush=True)
    fcst_map = _fetch_forecast_grid(pts_sorted)

    # 3. Run Days 1 to 14 NWP forecasts
    forecast_dates_14 = [(issued_at + timedelta(days=h)).isoformat() for h in range(1, HORIZON_DAYS + 1)]
    forecast_dates_90 = [(issued_at + timedelta(days=h)).isoformat() for h in range(1, HORIZON_90D + 1)]
    hist_start = pd.Timestamp(issued_at - timedelta(days=DISPLAY_HISTORY_DAYS - 1))
    hist_idx = pd.date_range(hist_start, pd.Timestamp(issued_at), freq="D")
    history_dates = [d.date().isoformat() for d in hist_idx]

    stations_out: dict[str, Any] = {}
    frames_by_id: dict[str, pd.DataFrame] = {}
    nwp_14d_by_id: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for meta in stations:
        sid = meta["station_id"]
        gpt = grid_by_sid[sid]
        arch_df = arch_map.get(gpt, pd.DataFrame(columns=["precip_mm", "temp_c"]))
        fcst_df = fcst_map.get(gpt, pd.DataFrame(columns=["precip_mm", "temp_c"]))
        weather_df = _merge_arch_and_fcst(arch_df, fcst_df)
        fser = merged_flows.get(sid, pd.Series(dtype=np.float64))
        if weather_df.empty or fser.empty:
            continue

        df = build_station_live_frame(fser, weather_df, issued_at)
        last_obs_date, last_obs_flow, gap_days = _latest_observed_flow(df, issued_at)
        pred = lstm.predict(df, meta, [issued_at], horizon=HORIZON_DAYS, weather_mode="nwp", device="cpu")
        p10, p50, p90 = pred["p10"][0], pred["p50"][0], pred["p90"][0]
        frames_by_id[sid] = df
        nwp_14d_by_id[sid] = (p10, p50, p90)

        # Display real observed history only (don't plot flat warm-start line)
        prev_real = history.get(sid, {})
        disp_hist = [
            round(float(prev_real[d]), 3) if d in prev_real else None
            for d in history_dates
        ]
        hist_p = weather_df["precip_mm"].reindex(hist_idx).to_numpy(dtype=np.float64)
        fut_p = weather_df["precip_mm"].reindex(pd.to_datetime(forecast_dates_14)).to_numpy(dtype=np.float64)
        stations_out[sid] = {
            "country": meta["country"],
            "history_days": real_hist_days.get(sid, 0),
            "last_observed_date": last_obs_date.isoformat() if hasattr(last_obs_date, "isoformat") else last_obs_date,
            "last_observed_flow_m3s": round(float(last_obs_flow), 3) if last_obs_flow is not None else None,
            "flow_gap_days": gap_days,
            "history": {
                "flow_m3s": disp_hist,
                "precip_mm": _round_list(hist_p, 2),
            },
            "forecast_precip_mm": _round_list(fut_p, 2),
            "forecasts": {
                "regional_lstm": {
                    "p10": _round_list(p10, 3),
                    "p50": _round_list(p50, 3),
                    "p90": _round_list(p90, 3),
                }
            },
        }

    # 4. Run Days 15 to 90 ECMWF SEAS5 seasonal forecasts (51 ensemble members)
    seas_pts = sorted(
        {
            (
                round(round(float(s["lat"]) / SEAS5_GRID_DEG) * SEAS5_GRID_DEG, 2),
                round(round(float(s["lon"]) / SEAS5_GRID_DEG) * SEAS5_GRID_DEG, 2),
            )
            for s in stations
            if s["station_id"] in frames_by_id
        }
    )
    seas5_grid: dict[str, Any] | None = None
    weather_source = "none"
    n_members = 0
    if seas_pts:
        lats_arr = np.array([p[0] for p in seas_pts], dtype=np.float64)
        lons_arr = np.array([p[1] for p in seas_pts], dtype=np.float64)
        print(f"Fetching live ECMWF SEAS5 for {len(seas_pts)} EU seasonal grid cells...", flush=True)
        try:
            seas5_grid = fetch_ecmwf_seas5_grid(lats_arr, lons_arr)
            weather_source = "ecmwf_seas5"
            n_members = int(seas5_grid["n_members"])
        except Exception as exc:
            print(f"  Warning: EU SEAS5 failed ({exc}); 90d seasonal omitted for EU.", flush=True)

    stations_90d_out: dict[str, Any] = {}
    if seas5_grid is not None:
        esp_dates = forecast_dates_90[NWP_DAYS:]
        pending: list[tuple[str, dict[str, Any]]] = []
        meta_by_id = {s["station_id"]: s for s in stations}
        for meta in stations:
            sid = meta["station_id"]
            if sid not in frames_by_id:
                continue
            prep = _prepare_station_esp_inputs(
                lstm,
                frames_by_id[sid],
                meta,
                issued_at,
                seas5_grid,
                seas5_grid=seas5_grid,
                nwp_p10_p50_p90=nwp_14d_by_id[sid],
            )
            if prep is not None:
                pending.append((sid, prep))

        if pending:
            rollouts = rollout_90d_esp_batch(lstm, pending, device="cpu", batch_size=512)
            for sid, res in rollouts.items():
                smeta = meta_by_id[sid]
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
                stations_90d_out[sid] = entry

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "issued_at": issued_at.isoformat(),
        "horizon_days": HORIZON_DAYS,
        "horizon_90d": HORIZON_90D,
        "weather_source_90d": weather_source,
        "ensemble_members": n_members,
        "checkpoint": EU_CKPT_PATH.name,
        "history_dates": history_dates,
        "forecast_dates": forecast_dates_14,
        "forecast_dates_90d": forecast_dates_90,
        "coverage": {
            "total": len(stations),
            "uk": sum(1 for s in stations_out.values() if s["country"] == "UK"),
            "de": sum(1 for s in stations_out.values() if s["country"] == "DE"),
            "seasonal_90d": len(stations_90d_out),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 1),
        "stations": stations_out,
        "stations_90d": stations_90d_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=9))
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) | "
        f"UK={payload['coverage']['uk']}, DE={payload['coverage']['de']}, "
        f"90d={payload['coverage']['seasonal_90d']} in {payload['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
