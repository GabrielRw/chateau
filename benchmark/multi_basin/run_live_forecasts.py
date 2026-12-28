"""Fetch live Hub'Eau + batched OpenMeteo data and run daily 14 day CPU forecasts.

Supports the full ~654 station CAMELS-FR network via spatial zero shot
Regional LSTM (when stations_all.json is present), plus all 4 models on the
30 preregistered benchmark stations:
  - regional_lstm (all ~654 stations)
  - hybrid_gr6j_residual (30 benchmark stations)
  - gr6j_cemaneige (30 benchmark stations)
  - gr6j_assimilated (30 benchmark stations)

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.run_live_forecasts
"""

from __future__ import annotations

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

from benchmark import gr6j_cemaneige as gr
from benchmark.multi_basin.run_benchmark import FUT_DYN_COLS, _build_dyn_frame
from model.hydro import (
    HybridResidualForecaster,
    RegionalLSTMForecaster,
    build_tabular_samples,
    extract_static_vector,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
STATIONS_PATH = BENCHMARK_DIR / "stations_30.json"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
DEFAULT_OUTPUT_PATH = RESULTS_DIR / "live_forecasts_latest.json"

HUBEAU_URL = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
VIGIEAU_URL = "https://api.vigieau.beta.gouv.fr/api/zones"
VIGIEAU_SEVERITY: dict[str, tuple[int, str]] = {
    "vigilance": (1, "Vigilance"),
    "alerte": (2, "Alerte"),
    "alerte_renforcee": (3, "Alerte Renforcée"),
    "crise": (4, "Crise"),
}

LIVE_MODELS: tuple[str, ...] = (
    "regional_lstm",
    "hybrid_gr6j_residual",
    "gr6j_cemaneige",
    "gr6j_assimilated",
)
HORIZON_DAYS = 14
HISTORY_WEATHER_DAYS = 380
HISTORY_FLOW_DAYS = 210
DISPLAY_HISTORY_DAYS = 30
MAX_OBS_LAG_DAYS = 10
OPENMETEO_BATCH_SIZE = 35
OPENMETEO_BATCH_DELAY_S = 0.35


def _get_json_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: int = 45,
    retries: int = 5,
    backoff: float = 2.0,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                if attempt < retries:
                    time.sleep(4.0 * attempt * attempt)
                    continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff * attempt)
    assert last_exc is not None
    raise last_exc


def fetch_hubeau_flow(station_id: str, start_date: date, *, end_date: date | None = None) -> pd.Series:
    """Fetch daily mean river flow (QmnJ) from Hub'Eau in m3/s indexed by normalized date."""
    params: dict[str, Any] = {
        "code_entite": station_id,
        "grandeur_hydro_elab": "QmnJ",
        "date_debut_obs_elab": start_date.isoformat(),
        "size": 20000,
    }
    if end_date is not None:
        params["date_fin_obs_elab"] = end_date.isoformat()

    rows: list[dict[str, Any]] = []
    url: str | None = HUBEAU_URL
    while url:
        page = _get_json_with_retry(url, params)
        rows.extend(page.get("data", []))
        url = page.get("next")
        params = {}

    if not rows:
        return pd.Series(dtype=np.float64)

    df = pd.DataFrame(rows)
    if "date_obs_elab" not in df.columns or "resultat_obs_elab" not in df.columns:
        return pd.Series(dtype=np.float64)
    idx = pd.to_datetime(df["date_obs_elab"], errors="coerce").dt.normalize()
    vals = pd.to_numeric(df["resultat_obs_elab"], errors="coerce") / 1000.0  # L/s -> m3/s
    ser = pd.Series(vals.to_numpy(dtype=np.float64), index=idx)
    ser = ser[~ser.index.isna()]
    ser = ser.groupby(level=0).mean().sort_index()
    ser = ser.where(ser >= 0.0, np.nan)
    return ser


def _parse_openmeteo_daily(payload: dict[str, Any]) -> pd.DataFrame:
    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    if not times:
        return pd.DataFrame(columns=["precip_mm", "temp_c"])
    idx = pd.to_datetime(times).normalize()
    return pd.DataFrame(
        {
            "precip_mm": pd.to_numeric(daily.get("precipitation_sum", []), errors="coerce"),
            "temp_c": pd.to_numeric(daily.get("temperature_2m_mean", []), errors="coerce"),
        },
        index=idx,
    )


def _merge_arch_and_fcst(arch_df: pd.DataFrame, fcst_df: pd.DataFrame) -> pd.DataFrame:
    if arch_df.empty and fcst_df.empty:
        return pd.DataFrame(columns=["precip_mm", "temp_c"])
    combined = pd.concat([arch_df, fcst_df]).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def fetch_openmeteo_weather(
    lat: float,
    lon: float,
    issued_at: date,
    *,
    history_days: int = HISTORY_WEATHER_DAYS,
    forecast_days: int = 16,
) -> pd.DataFrame:
    """Fetch combined OpenMeteo Archive (history) + Forecast (recent past + next 14+ days) for one point."""
    archive_start = issued_at - timedelta(days=history_days)
    archive_end = issued_at - timedelta(days=6)
    arch_payload = _get_json_with_retry(
        OPENMETEO_ARCHIVE_URL,
        {
            "latitude": round(float(lat), 5),
            "longitude": round(float(lon), 5),
            "start_date": archive_start.isoformat(),
            "end_date": archive_end.isoformat(),
            "daily": "precipitation_sum,temperature_2m_mean",
            "timezone": "UTC",
        },
    )
    fcst_payload = _get_json_with_retry(
        OPENMETEO_FORECAST_URL,
        {
            "latitude": round(float(lat), 5),
            "longitude": round(float(lon), 5),
            "daily": "precipitation_sum,temperature_2m_mean",
            "past_days": 10,
            "forecast_days": forecast_days,
            "timezone": "UTC",
        },
    )
    return _merge_arch_and_fcst(
        _parse_openmeteo_daily(arch_payload),
        _parse_openmeteo_daily(fcst_payload),
    )


def _normalize_batch_payload(payload: Any, expected_len: int) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload[:expected_len]
    if isinstance(payload, dict) and expected_len == 1:
        return [payload]
    if isinstance(payload, dict) and "daily" in payload:
        return [payload]
    return []


def fetch_openmeteo_weather_batch(
    stations_batch: list[dict[str, Any]],
    issued_at: date,
    *,
    history_days: int = HISTORY_WEATHER_DAYS,
    forecast_days: int = 16,
) -> dict[str, pd.DataFrame]:
    """Fetch combined OpenMeteo Archive + Forecast for a batch of stations in 2 HTTP calls."""
    if not stations_batch:
        return {}
    lats = ",".join(f"{float(s['lat']):.4f}" for s in stations_batch)
    lons = ",".join(f"{float(s['lon']):.4f}" for s in stations_batch)
    archive_start = issued_at - timedelta(days=history_days)
    archive_end = issued_at - timedelta(days=6)

    arch_items: list[dict[str, Any]] = []
    fcst_items: list[dict[str, Any]] = []
    try:
        arch_raw = _get_json_with_retry(
            OPENMETEO_ARCHIVE_URL,
            {
                "latitude": lats,
                "longitude": lons,
                "start_date": archive_start.isoformat(),
                "end_date": archive_end.isoformat(),
                "daily": "precipitation_sum,temperature_2m_mean",
                "timezone": "UTC",
            },
            timeout=60,
        )
        arch_items = _normalize_batch_payload(arch_raw, len(stations_batch))
    except Exception as exc:
        print(f"  OpenMeteo archive batch error ({len(stations_batch)} st): {exc}", flush=True)

    try:
        fcst_raw = _get_json_with_retry(
            OPENMETEO_FORECAST_URL,
            {
                "latitude": lats,
                "longitude": lons,
                "daily": "precipitation_sum,temperature_2m_mean",
                "past_days": 10,
                "forecast_days": forecast_days,
                "timezone": "UTC",
            },
            timeout=60,
        )
        fcst_items = _normalize_batch_payload(fcst_raw, len(stations_batch))
    except Exception as exc:
        print(f"  OpenMeteo forecast batch error ({len(stations_batch)} st): {exc}", flush=True)

    out: dict[str, pd.DataFrame] = {}
    for i, st_meta in enumerate(stations_batch):
        sid = str(st_meta["station_id"])
        arch_df = _parse_openmeteo_daily(arch_items[i]) if i < len(arch_items) else pd.DataFrame(columns=["precip_mm", "temp_c"])
        fcst_df = _parse_openmeteo_daily(fcst_items[i]) if i < len(fcst_items) else pd.DataFrame(columns=["precip_mm", "temp_c"])
        out[sid] = _merge_arch_and_fcst(arch_df, fcst_df)
    return out


def _fetch_forecast_batches(
    stations: list[dict[str, Any]],
    *,
    batch_size: int = OPENMETEO_BATCH_SIZE,
    forecast_days: int = 16,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    n_batches = (len(stations) + batch_size - 1) // batch_size
    for b_idx in range(0, len(stations), batch_size):
        chunk = stations[b_idx : b_idx + batch_size]
        lats = ",".join(f"{float(s['lat']):.4f}" for s in chunk)
        lons = ",".join(f"{float(s['lon']):.4f}" for s in chunk)
        try:
            raw = _get_json_with_retry(
                OPENMETEO_FORECAST_URL,
                {
                    "latitude": lats,
                    "longitude": lons,
                    "daily": "precipitation_sum,temperature_2m_mean",
                    "past_days": 10,
                    "forecast_days": forecast_days,
                    "timezone": "UTC",
                },
                timeout=60,
            )
            items = _normalize_batch_payload(raw, len(chunk))
        except Exception as exc:
            print(f"  OpenMeteo forecast batch error ({len(chunk)} st): {exc}", flush=True)
            items = []
        for i, st_meta in enumerate(chunk):
            sid = str(st_meta["station_id"])
            out[sid] = (
                _parse_openmeteo_daily(items[i])
                if i < len(items)
                else pd.DataFrame(columns=["precip_mm", "temp_c"])
            )
        if b_idx + batch_size < len(stations):
            time.sleep(OPENMETEO_BATCH_DELAY_S)
        cur = (b_idx // batch_size) + 1
        if cur % 5 == 0 or cur == n_batches:
            print(f"  OpenMeteo forecast batch {cur}/{n_batches} done.", flush=True)
    return out


def _fetch_archive_points(
    points: list[tuple[float, float]],
    issued_at: date,
    *,
    history_days: int = HISTORY_WEATHER_DAYS,
    batch_size: int = 6,
    delay_s: float = 2.0,
) -> dict[tuple[float, float], pd.DataFrame]:
    archive_start = issued_at - timedelta(days=history_days)
    archive_end = issued_at - timedelta(days=6)
    out: dict[tuple[float, float], pd.DataFrame] = {}
    n_batches = (len(points) + batch_size - 1) // batch_size
    for b_idx in range(0, len(points), batch_size):
        chunk = points[b_idx : b_idx + batch_size]
        lats = ",".join(f"{lat:.4f}" for lat, _ in chunk)
        lons = ",".join(f"{lon:.4f}" for _, lon in chunk)
        try:
            raw = _get_json_with_retry(
                OPENMETEO_ARCHIVE_URL,
                {
                    "latitude": lats,
                    "longitude": lons,
                    "start_date": archive_start.isoformat(),
                    "end_date": archive_end.isoformat(),
                    "daily": "precipitation_sum,temperature_2m_mean",
                    "timezone": "UTC",
                },
                timeout=60,
                retries=5,
                backoff=3.0,
            )
            items = _normalize_batch_payload(raw, len(chunk))
        except Exception as exc:
            print(f"  OpenMeteo archive batch error ({len(chunk)} pts): {exc}", flush=True)
            items = []
        for i, pt in enumerate(chunk):
            out[pt] = (
                _parse_openmeteo_daily(items[i])
                if i < len(items)
                else pd.DataFrame(columns=["precip_mm", "temp_c"])
            )
        if b_idx + batch_size < len(points):
            time.sleep(delay_s)
        cur = (b_idx // batch_size) + 1
        if cur % 3 == 0 or cur == n_batches:
            print(f"  OpenMeteo archive batch {cur}/{n_batches} done.", flush=True)
    return out


def build_station_live_frame(
    flow_ser: pd.Series,
    weather_df: pd.DataFrame,
    issued_at: date,
    *,
    history_days: int = HISTORY_WEATHER_DAYS,
    horizon: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Assemble the daily DataFrame expected by GR6J, Regional LSTM, and Hybrid GR6J."""
    t0 = pd.Timestamp(issued_at)
    start_ts = t0 - pd.Timedelta(days=history_days)
    end_ts = t0 + pd.Timedelta(days=horizon)
    full_idx = pd.date_range(start_ts, end_ts, freq="D")

    df = pd.DataFrame(index=full_idx)
    df["flow_m3s"] = flow_ser.reindex(full_idx).to_numpy(dtype=np.float64)
    p = (
        pd.to_numeric(weather_df["precip_mm"].reindex(full_idx), errors="coerce").astype(np.float64)
        if not weather_df.empty
        else pd.Series(np.nan, index=full_idx, dtype=np.float64)
    )
    t = (
        pd.to_numeric(weather_df["temp_c"].reindex(full_idx), errors="coerce").astype(np.float64)
        if not weather_df.empty
        else pd.Series(np.nan, index=full_idx, dtype=np.float64)
    )
    p = p.interpolate(limit_direction="both").fillna(0.0)
    t = t.interpolate(limit_direction="both").fillna(10.0)

    df["precip_obs"] = np.where(full_idx <= t0, p.to_numpy(dtype=np.float64), np.nan)
    df["temp_obs"] = np.where(full_idx <= t0, t.to_numpy(dtype=np.float64), np.nan)
    df["precip_nwp"] = np.where(full_idx > t0, p.to_numpy(dtype=np.float64), np.nan)
    df["temp_nwp"] = np.where(full_idx > t0, t.to_numpy(dtype=np.float64), np.nan)
    return df


def _round_list(arr: np.ndarray, digits: int = 3) -> list[float | None]:
    out: list[float | None] = []
    for v in np.asarray(arr, dtype=np.float64).ravel():
        if math.isfinite(v):
            out.append(round(float(max(0.0, v)), digits))
        else:
            out.append(None)
    return out


def _latest_observed_flow(
    df: pd.DataFrame,
    issued_at: date,
    *,
    max_lag_days: int = MAX_OBS_LAG_DAYS,
) -> tuple[date | None, float | None, int | None]:
    t0 = pd.Timestamp(issued_at)
    hist = df.loc[:t0, "flow_m3s"].dropna()
    if hist.empty:
        return None, None, None
    last_ts = hist.index[-1]
    gap = int((t0 - last_ts).days)
    if gap > max_lag_days:
        return last_ts.date(), float(hist.iloc[-1]), gap
    return last_ts.date(), float(hist.iloc[-1]), gap


def _run_gr6j_live(
    df: pd.DataFrame,
    meta: dict[str, Any],
    pdict: dict[str, Any],
    issued_at: date,
    horizon: int,
    last_obs_date: date | None,
    last_obs_flow: float | None,
    gap_days: int | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Run GR6J open loop and lag aware assimilated forecasts, returning (open_loop, assimilated, sim_at_anchor)."""
    area = max(float(meta["area_km2"]), 1e-3)
    factor = 86.4 / area
    hypso = meta.get("hypso") or [float(meta.get("elev_median_m", 200.0))] * 101
    if len(hypso) != 101:
        hypso = [float(meta.get("elev_median_m", 200.0))] * 101
    hypso_arr = np.asarray(hypso, dtype=float)
    params = np.asarray(pdict["params"], dtype=float)
    mean_an_solid = np.asarray(pdict["mean_an_solid"], dtype=float)
    tau = float(pdict.get("tau_days", 3.0))

    p_all = df["precip_obs"].combine_first(df["precip_nwp"]).interpolate(limit_direction="both").fillna(0.0)
    t_all = df["temp_obs"].combine_first(df["temp_nwp"]).interpolate(limit_direction="both").fillna(10.0)
    forcing = gr.forcing(df.index, p_all.to_numpy(dtype=float), t_all.to_numpy(dtype=float), hypso_arr, float(meta["lat"]))
    forcing["mean_an_solid"] = mean_an_solid
    sim_all = pd.Series(gr.simulate(params, forcing) / factor, index=df.index)

    t0 = pd.Timestamp(issued_at)
    fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")
    open_p50 = np.clip(sim_all.reindex(fut_idx).to_numpy(dtype=np.float64), 0.0, None)
    sim_at_t0 = float(sim_all.get(t0, np.nan))

    assim_p50 = open_p50.copy()
    if last_obs_date is not None and last_obs_flow is not None and gap_days is not None and gap_days <= MAX_OBS_LAG_DAYS:
        anchor_ts = pd.Timestamp(last_obs_date)
        sim_anchor = float(sim_all.get(anchor_ts, np.nan))
        if math.isfinite(sim_anchor):
            leads = np.arange(1, horizon + 1, dtype=np.float64) + float(max(gap_days, 0))
            assim_p50 = np.maximum(open_p50 + (float(last_obs_flow) - sim_anchor) * np.exp(-leads / tau), 0.0)

    open_out = {"p10": open_p50[None, :], "p50": open_p50[None, :], "p90": open_p50[None, :]}
    assim_out = {"p10": assim_p50[None, :], "p50": assim_p50[None, :], "p90": assim_p50[None, :]}
    return open_out, assim_out, sim_at_t0


def _run_hybrid_live(
    hybrid: HybridResidualForecaster,
    df: pd.DataFrame,
    meta: dict[str, Any],
    gr6j_open: dict[str, np.ndarray],
    sim_at_t0: float,
    issued_at: date,
    last_obs_flow: float | None,
    gap_days: int | None,
    horizon: int,
) -> dict[str, np.ndarray]:
    dyn_df = _build_dyn_frame(df, meta, weather_mode="nwp")
    dyn_arr = dyn_df[FUT_DYN_COLS].to_numpy(dtype=np.float64)
    t0 = pd.Timestamp(issued_at)
    pos = int(df.index.get_loc(t0))

    base_t0 = float(sim_at_t0) if math.isfinite(sim_at_t0) else float(gr6j_open["p50"][0, 0])
    if last_obs_flow is not None and gap_days is not None and gap_days <= MAX_OBS_LAG_DAYS:
        obs_t0 = float(last_obs_flow)
    else:
        obs_t0 = base_t0

    q_m = max(float(meta["q_mean_train"]), 1e-4)
    past7_res = math.log(max(obs_t0, 0.0) / q_m + 0.01) - math.log(max(base_t0, 0.0) / q_m + 0.01)
    future_dyn = dyn_arr[pos + 1 : pos + 1 + horizon][None, :, :]
    static_vec = extract_static_vector(meta)

    samples = build_tabular_samples(
        gr6j_open["p50"],
        np.array([base_t0]),
        np.array([obs_t0]),
        np.array([past7_res]),
        future_dyn,
        np.array([0.0]),
        static_vec,
        q_m,
    )
    return hybrid.predict(samples, horizon=horizon, device="cpu")


def fetch_vigieau_status(lat: float, lon: float) -> dict[str, str] | None:
    """Query the official French VigiEau API for the highest active surface water decree."""
    payload = _get_json_with_retry(
        VIGIEAU_URL,
        {
            "lon": round(float(lon), 4),
            "lat": round(float(lat), 4),
            "typeEau": "SUP",
        },
        timeout=15,
        retries=2,
        backoff=1.0,
    )
    if not isinstance(payload, list) or not payload:
        return None
    best_rank = 0
    best_label = ""
    best_zone = ""
    for z in payload:
        if not isinstance(z, dict):
            continue
        raw_lvl = str(z.get("niveauGravite") or "").lower().strip()
        rank, label = VIGIEAU_SEVERITY.get(raw_lvl, (0, ""))
        if rank > best_rank:
            best_rank = rank
            best_label = label
            best_zone = str(z.get("nom") or "").strip()
    if best_rank == 0:
        return None
    return {"level": best_label, "zone": best_zone}


def _fetch_vigieau_safe(station_id: str, lat: float, lon: float) -> tuple[str, dict[str, str] | None]:
    try:
        return station_id, fetch_vigieau_status(lat, lon)
    except Exception:
        return station_id, None


def _fetch_flow_safe(station_id: str, start_date: date) -> tuple[str, pd.Series, str | None]:
    try:
        return station_id, fetch_hubeau_flow(station_id, start_date), None
    except Exception as exc:
        return station_id, pd.Series(dtype=np.float64), f"hubeau:{type(exc).__name__}"


def run_live_pipeline(
    *,
    issued_at: date | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_workers: int = 10,
    batch_size: int = OPENMETEO_BATCH_SIZE,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    # Avoid PyTorch oneDNN LSTM eval primitive failures on CPU (macOS ARM / Linux).
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    if issued_at is None:
        issued_at = datetime.now(timezone.utc).date()

    stations_30 = json.loads(STATIONS_PATH.read_text(encoding="utf-8"))
    bench_ids = {s["station_id"] for s in stations_30}
    bench30_map = {s["station_id"]: s for s in stations_30}
    if STATIONS_ALL_PATH.is_file():
        stations = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    else:
        stations = stations_30

    gr6j_params = json.loads((ARTIFACTS_DIR / "gr6j_params_30.json").read_text(encoding="utf-8"))
    lstm_200 = ARTIFACTS_DIR / "regional_lstm_200.pt"
    lstm_ckpt = lstm_200 if lstm_200.is_file() else (ARTIFACTS_DIR / "regional_lstm_30.pt")
    lstm = RegionalLSTMForecaster.load(lstm_ckpt)
    hybrid = HybridResidualForecaster.load(ARTIFACTS_DIR / "hybrid_gr6j_30.pt")

    print(
        f"Fetching Hub'Eau QmnJ for {len(stations)} stations (issued_at={issued_at.isoformat()})...",
        flush=True,
    )
    flow_start = issued_at - timedelta(days=HISTORY_FLOW_DAYS)
    flow_map: dict[str, pd.Series] = {}
    flow_errs: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sid, ser, err in pool.map(
            lambda s: _fetch_flow_safe(str(s["station_id"]), flow_start), stations
        ):
            flow_map[sid] = ser
            if err:
                flow_errs[sid] = err
    print(f"  Hub'Eau fetch done in {time.perf_counter() - t_start:.1f}s.", flush=True)

    print(
        f"Fetching exact OpenMeteo forecasts for {len(stations)} stations in batches of {batch_size}...",
        flush=True,
    )
    fcst_map = _fetch_forecast_batches(stations, batch_size=batch_size, forecast_days=16)

    # Exact archive points for the 30 benchmark stations; 0.75° grid (~85 cells) for the rest.
    bench_pts: list[tuple[float, float]] = []
    bench_pt_by_sid: dict[str, tuple[float, float]] = {}
    grid_pt_by_sid: dict[str, tuple[float, float]] = {}
    grid_pts_set: set[tuple[float, float]] = set()
    for s in stations:
        sid = str(s["station_id"])
        lat, lon = float(s["lat"]), float(s["lon"])
        if sid in bench_ids:
            pt = (round(lat, 4), round(lon, 4))
            bench_pt_by_sid[sid] = pt
            bench_pts.append(pt)
        else:
            gpt = (round(round(lat / 0.75) * 0.75, 4), round(round(lon / 0.75) * 0.75, 4))
            grid_pt_by_sid[sid] = gpt
            grid_pts_set.add(gpt)

    all_arch_pts = list(dict.fromkeys(bench_pts + sorted(grid_pts_set)))
    print(
        f"Fetching OpenMeteo 380d archive for {len(all_arch_pts)} points "
        f"({len(bench_pts)} exact benchmark + {len(grid_pts_set)} 0.75 deg grid cells)...",
        flush=True,
    )
    arch_pt_map = _fetch_archive_points(all_arch_pts, issued_at, batch_size=6, delay_s=2.0)

    weather_map: dict[str, pd.DataFrame] = {}
    for s in stations:
        sid = str(s["station_id"])
        pt = bench_pt_by_sid.get(sid) or grid_pt_by_sid[sid]
        arch_df = arch_pt_map.get(pt, pd.DataFrame(columns=["precip_mm", "temp_c"]))
        fcst_df = fcst_map.get(sid, pd.DataFrame(columns=["precip_mm", "temp_c"]))
        weather_map[sid] = _merge_arch_and_fcst(arch_df, fcst_df)

    print(
        f"Fetching official VigiEau decrees for {len(stations)} stations...",
        flush=True,
    )
    vigieau_map: dict[str, dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for sid, vig in pool.map(
            lambda s: _fetch_vigieau_safe(str(s["station_id"]), float(s["lat"]), float(s["lon"])),
            stations,
        ):
            if vig is not None:
                vigieau_map[sid] = vig
    print(f"  VigiEau fetch done ({len(vigieau_map)} active decrees).", flush=True)

    forecast_dates = [
        (issued_at + timedelta(days=h)).isoformat() for h in range(1, HORIZON_DAYS + 1)
    ]
    fut_idx = pd.to_datetime(forecast_dates)
    hist_start = pd.Timestamp(issued_at - timedelta(days=DISPLAY_HISTORY_DAYS - 1))
    hist_idx = pd.date_range(hist_start, pd.Timestamp(issued_at), freq="D")
    history_dates = [d.date().isoformat() for d in hist_idx]

    stations_out: dict[str, Any] = {}
    frames_by_id: dict[str, pd.DataFrame] = {}
    nwp_14d_by_id: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    ok_flow = 0
    ok_weather = 0
    for meta in stations:
        sid = str(meta["station_id"])
        flow_ser = flow_map.get(sid, pd.Series(dtype=np.float64))
        weather_df = weather_map.get(sid, pd.DataFrame(columns=["precip_mm", "temp_c"]))
        has_weather = not weather_df.empty
        if has_weather:
            ok_weather += 1

        df = build_station_live_frame(flow_ser, weather_df, issued_at)
        last_obs_date, last_obs_flow, gap_days = _latest_observed_flow(df, issued_at)
        if last_obs_date is not None and gap_days is not None and gap_days <= MAX_OBS_LAG_DAYS:
            ok_flow += 1

        forecasts_entry: dict[str, dict[str, list[float | None]]] = {}
        if has_weather:
            lstm_pred = lstm.predict(
                df, meta, [issued_at], horizon=HORIZON_DAYS, weather_mode="nwp", device="cpu"
            )
            forecasts_entry["regional_lstm"] = {
                k: _round_list(lstm_pred[k][0], 3) for k in ("p10", "p50", "p90")
            }
            frames_by_id[sid] = df
            nwp_14d_by_id[sid] = (
                lstm_pred["p10"][0],
                lstm_pred["p50"][0],
                lstm_pred["p90"][0],
            )
            if sid in bench_ids and sid in gr6j_params:
                bmeta = bench30_map[sid]
                gr6j_open, gr6j_assim, sim_at_t0 = _run_gr6j_live(
                    df, bmeta, gr6j_params[sid], issued_at, HORIZON_DAYS,
                    last_obs_date, last_obs_flow, gap_days,
                )
                hybrid_pred = _run_hybrid_live(
                    hybrid, df, bmeta, gr6j_open, sim_at_t0, issued_at,
                    last_obs_flow, gap_days, HORIZON_DAYS,
                )
                forecasts_entry["hybrid_gr6j_residual"] = {
                    k: _round_list(hybrid_pred[k][0], 3) for k in ("p10", "p50", "p90")
                }
                forecasts_entry["gr6j_cemaneige"] = {
                    "p10": _round_list(gr6j_open["p50"][0], 3),
                    "p50": _round_list(gr6j_open["p50"][0], 3),
                    "p90": _round_list(gr6j_open["p50"][0], 3),
                }
                forecasts_entry["gr6j_assimilated"] = {
                    "p10": _round_list(gr6j_assim["p50"][0], 3),
                    "p50": _round_list(gr6j_assim["p50"][0], 3),
                    "p90": _round_list(gr6j_assim["p50"][0], 3),
                }

        hist_flow = df["flow_m3s"].reindex(hist_idx).to_numpy(dtype=np.float64)
        fut_precip = df["precip_nwp"].reindex(fut_idx).to_numpy(dtype=np.float64)

        entry_out: dict[str, Any] = {
            "last_observed_date": last_obs_date.isoformat() if last_obs_date is not None else None,
            "last_observed_flow_m3s": round(float(last_obs_flow), 3) if last_obs_flow is not None else None,
            "flow_gap_days": gap_days,
            "history": {
                "flow_m3s": _round_list(hist_flow, 3),
            },
            "forecast_precip_mm": _round_list(fut_precip, 1),
            "forecasts": forecasts_entry,
        }
        if sid in vigieau_map:
            entry_out["vigieau"] = vigieau_map[sid]
        stations_out[sid] = entry_out

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_at": issued_at.isoformat(),
        "horizon_days": HORIZON_DAYS,
        "history_dates": history_dates,
        "forecast_dates": forecast_dates,
        "models": list(LIVE_MODELS),
        "sources": {
            "flow": "Hub'Eau Hydrometrie API v2 (QmnJ daily mean flow)",
            "weather": "OpenMeteo Archive + Forecast API (batched daily precipitation & mean temperature)",
            "vigieau": "VigiEau API (official prefectural surface water drought decrees)",
            "regional_lstm_checkpoint": lstm_ckpt.name,
        },
        "coverage": {
            "stations_total": len(stations),
            "stations_benchmark_30": len(bench_ids),
            "stations_with_recent_flow": ok_flow,
            "stations_with_weather": ok_weather,
            "stations_with_vigieau_decree": len(vigieau_map),
        },
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "stations": stations_out,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"Wrote {output_path} ({output_path.stat().st_size / 1024:.1f} KB) | "
        f"stations={len(stations)}, recent_flow={ok_flow}/{len(stations)}, "
        f"weather={ok_weather}/{len(stations)} in {payload['runtime_seconds']:.1f}s.",
        flush=True,
    )
    try:
        from benchmark.multi_basin.seasonal_90d import run_live_seasonal_90d

        run_live_seasonal_90d(
            lstm,
            stations,
            frames_by_id,
            nwp_14d_by_id,
            issued_at,
            device="cpu",
            checkpoint_name=lstm_ckpt.name,
        )
    except Exception as exc:
        print(f"  Warning: failed to generate 90 day ESP forecasts: {exc}", flush=True)
    try:
        from benchmark.multi_basin.live_verification import update_live_verification_ledger

        update_live_verification_ledger(payload)
    except Exception as exc:
        print(f"  Warning: failed to update live verification ledger: {exc}", flush=True)
    try:
        from benchmark.multi_basin.vigieau_zones import fetch_and_save_vigieau_zones

        fetch_and_save_vigieau_zones()
    except Exception as exc:
        print(f"  Warning: failed to refresh VigiEau zones GeoJSON: {exc}", flush=True)
    return payload


def main() -> None:
    run_live_pipeline()


if __name__ == "__main__":
    main()
