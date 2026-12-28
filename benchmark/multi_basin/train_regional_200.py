"""Download 2011 to 2021 data for 200 stratified CAMELS-FR basins, train Regional LSTM,
and evaluate honestly on the preregistered 30 held out test basins (2022 to 2025).

Caches downloaded CSVs under datasets/multi_basin_200/ (gitignored).
Saves compact checkpoint to benchmark/multi_basin/artifacts/regional_lstm_200.pt
and evaluation JSON to benchmark/multi_basin/results/regional_lstm_200_eval.json.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.train_regional_200
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch

from benchmark.multi_basin import dataset, metrics, protocol
from benchmark.multi_basin.run_live_forecasts import fetch_hubeau_flow
from model.hydro import RegionalLSTMForecaster
from model.hydro.features import STATIC_FEATURE_NAMES_V2

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
STATIONS_30_PATH = BENCHMARK_DIR / "stations_30.json"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
CACHE_200_DIR = REPO_ROOT / "datasets" / "multi_basin_200"
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DATA_START = date(2011, 1, 1)
DATA_END = date(2021, 12, 31)
TARGET_TOTAL = 200
GRID_DEG = 0.75


def select_200_stations(
    all_stations: list[dict[str, Any]],
    bench_ids: set[str],
    *,
    target_total: int = TARGET_TOTAL,
) -> list[dict[str, Any]]:
    """Select all 30 benchmark stations, all large mainstems (>= 5,000 km2), and stratified fill to 200."""
    selected: dict[str, dict[str, Any]] = {}
    for s in all_stations:
        if s["station_id"] in bench_ids:
            selected[s["station_id"]] = s

    # Include every large mainstem with valid thresholds (Loire, Garonne, Seine, Rhone, etc.).
    for s in sorted(all_stations, key=lambda x: -float(x.get("area_km2") or 0.0)):
        sid = s["station_id"]
        if sid in selected:
            continue
        if float(s.get("area_km2") or 0.0) >= 5000.0 and s.get("q25_train") is not None:
            selected[sid] = s

    # Stratified round robin fill across the 5 regimes, preferring stations with valid thresholds & diverse areas.
    regimes = sorted({s["regime"] for s in all_stations})
    pools: dict[str, list[dict[str, Any]]] = {}
    for reg in regimes:
        cands = [
            s
            for s in all_stations
            if s["regime"] == reg
            and s["station_id"] not in selected
            and s.get("q25_train") is not None
        ]
        # Spread across area quantiles cleanly by sorting and taking alternating ends/middle.
        cands.sort(key=lambda x: float(x.get("area_km2") or 0.0))
        pools[reg] = cands

    # Interleave across regimes and spread indices evenly.
    cursors = {reg: 0 for reg in regimes}
    while len(selected) < target_total:
        added_any = False
        for reg in regimes:
            if len(selected) >= target_total:
                break
            pool = pools[reg]
            cur = cursors[reg]
            if cur >= len(pool):
                continue
            # Pick spread indices across sorted area order so we span small, medium, and large basins.
            idx = (cur * 7) % len(pool)
            tries = 0
            while pool[idx]["station_id"] in selected and tries < len(pool):
                idx = (idx + 1) % len(pool)
                tries += 1
            if pool[idx]["station_id"] not in selected:
                selected[pool[idx]["station_id"]] = pool[idx]
                added_any = True
            cursors[reg] = cur + 1
        if not added_any:
            break

    return list(selected.values())


def _fetch_archive_grid_batch(
    points: list[tuple[float, float]],
    *,
    start_date: date = DATA_START,
    end_date: date = DATA_END,
    batch_size: int = 5,
    delay_s: float = 2.2,
) -> dict[tuple[float, float], pd.DataFrame]:
    out: dict[tuple[float, float], pd.DataFrame] = {}
    n_batches = (len(points) + batch_size - 1) // batch_size
    for b_idx in range(0, len(points), batch_size):
        chunk = points[b_idx : b_idx + batch_size]
        lats = ",".join(f"{lat:.4f}" for lat, _ in chunk)
        lons = ",".join(f"{lon:.4f}" for _, lon in chunk)
        payload = None
        for attempt in range(1, 6):
            try:
                resp = requests.get(
                    OPENMETEO_ARCHIVE_URL,
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "start_date": start_date.isoformat(),
                        "end_date": end_date.isoformat(),
                        "daily": "precipitation_sum,temperature_2m_mean",
                        "timezone": "UTC",
                    },
                    timeout=90,
                )
                if resp.status_code == 429:
                    wait = 4.0 * attempt * attempt
                    print(f"  429 on archive batch {(b_idx // batch_size) + 1}/{n_batches}, sleeping {wait:.0f}s...", flush=True)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:
                wait = 4.0 * attempt
                print(f"  retry {attempt} archive batch {(b_idx // batch_size) + 1}/{n_batches}: {exc}", flush=True)
                time.sleep(wait)

        if payload is None:
            print(f"  WARNING: failed archive batch {(b_idx // batch_size) + 1}/{n_batches}", flush=True)
            continue

        items = payload if isinstance(payload, list) else [payload]
        for pt, item in zip(chunk, items):
            daily = item.get("daily") or {}
            times = daily.get("time") or []
            if not times:
                continue
            idx = pd.to_datetime(times).normalize()
            out[pt] = pd.DataFrame(
                {
                    "precip_obs": pd.to_numeric(daily.get("precipitation_sum", []), errors="coerce"),
                    "temp_obs": pd.to_numeric(daily.get("temperature_2m_mean", []), errors="coerce"),
                },
                index=idx,
            )
        cur = (b_idx // batch_size) + 1
        if cur % 4 == 0 or cur == n_batches:
            print(f"  Archive grid batch {cur}/{n_batches} done ({len(out)}/{len(points)} pts).", flush=True)
        if b_idx + batch_size < len(points):
            time.sleep(delay_s)
    return out


def _fetch_flow_history_safe(station_id: str) -> tuple[str, pd.Series]:
    try:
        return station_id, fetch_hubeau_flow(station_id, DATA_START, end_date=DATA_END)
    except Exception:
        return station_id, pd.Series(dtype=np.float64)


def _load_or_download_frames(
    selected: list[dict[str, Any]],
    bench_ids: set[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    CACHE_200_DIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    metas: dict[str, dict[str, Any]] = {}
    to_fetch: list[dict[str, Any]] = []

    for s in selected:
        sid = s["station_id"]
        if sid in bench_ids:
            df = dataset.load_station_data(sid)
            frames[sid] = df.loc[DATA_START.isoformat() : DATA_END.isoformat()].copy()
            metas[sid] = s
            continue
        csv_path = CACHE_200_DIR / f"{sid}.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if not df.empty and df["flow_m3s"].notna().sum() >= 180:
                frames[sid] = df
                metas[sid] = s
            continue
        to_fetch.append(s)

    if to_fetch:
        print(f"Downloading 2011 to 2021 Hub'Eau flows for {len(to_fetch)} stations...", flush=True)
        flow_map: dict[str, pd.Series] = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            for sid, ser in pool.map(lambda s: _fetch_flow_history_safe(s["station_id"]), to_fetch):
                flow_map[sid] = ser

        grid_by_sid: dict[str, tuple[float, float]] = {}
        grid_pts: set[tuple[float, float]] = set()
        for s in to_fetch:
            lat, lon = float(s["lat"]), float(s["lon"])
            gpt = (round(round(lat / GRID_DEG) * GRID_DEG, 4), round(round(lon / GRID_DEG) * GRID_DEG, 4))
            grid_by_sid[s["station_id"]] = gpt
            grid_pts.add(gpt)

        print(
            f"Downloading 2011 to 2021 OpenMeteo archive for {len(grid_pts)} grid cells (batch_size=5)...",
            flush=True,
        )
        grid_weather = _fetch_archive_grid_batch(sorted(grid_pts), batch_size=5, delay_s=2.2)

        full_idx = pd.date_range(DATA_START, DATA_END, freq="D")
        saved = 0
        for s in to_fetch:
            sid = s["station_id"]
            wdf = grid_weather.get(grid_by_sid[sid])
            fser = flow_map.get(sid, pd.Series(dtype=np.float64))
            if wdf is None or wdf.empty:
                continue
            df = pd.DataFrame(index=full_idx)
            df.index.name = "date"
            df["flow_m3s"] = fser.reindex(full_idx).to_numpy(dtype=np.float64)
            df["precip_obs"] = pd.to_numeric(wdf["precip_obs"].reindex(full_idx), errors="coerce").astype(np.float64)
            df["temp_obs"] = pd.to_numeric(wdf["temp_obs"].reindex(full_idx), errors="coerce").astype(np.float64)
            df.to_csv(CACHE_200_DIR / f"{sid}.csv")
            if df["flow_m3s"].notna().sum() >= 180:
                frames[sid] = df
                metas[sid] = s
                saved += 1
        print(f"  Cached {saved}/{len(to_fetch)} usable non-benchmark stations.", flush=True)

    return frames, metas


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def _evaluate_on_bench30(
    model: RegionalLSTMForecaster,
    device: str,
) -> dict[str, Any]:
    manifest = dataset.load_manifest()
    metas = {m["station_id"]: m for m in manifest}
    frames = {m["station_id"]: dataset.load_station_data(m["station_id"]) for m in manifest}
    test_issues = protocol.test_issue_dates()
    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "high_kge",
    ]
    out: dict[str, Any] = {}
    for mode in ("nwp", "observed"):
        rows: list[dict[str, Any]] = []
        for sid, df in frames.items():
            meta = metas[sid]
            pred = model.predict(df, meta, test_issues, horizon=protocol.HORIZON, weather_mode=mode, device=device)
            y_true = _extract_obs_windows(df, test_issues, protocol.HORIZON)
            sc = metrics.evaluate_forecasts(
                y_true,
                pred["p10"],
                pred["p50"],
                pred["p90"],
                q20=float(meta["q20_train"]),
                q90=float(meta["q90_train"]),
            )
            rows.append(sc)
        out[mode] = {
            f"{k}_median": round(float(np.nanmedian([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])])), 4)
            for k in metric_keys
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    bench_ids = {s["station_id"] for s in bench30}
    all_stations = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))

    selected = select_200_stations(all_stations, bench_ids, target_total=TARGET_TOTAL)
    max_area = max(float(s["area_km2"]) for s in selected)
    print(
        f"Selected {len(selected)} training basins (max area={max_area:,.1f} km2).",
        flush=True,
    )

    frames, metas = _load_or_download_frames(selected, bench_ids)
    print(f"Training RegionalLSTMForecaster on {len(frames)} basins using device={device}...", flush=True)

    model = RegionalLSTMForecaster(
        hidden_size=128,
        num_layers=2,
        dropout=0.15,
        seq_len=180,
        horizon=protocol.HORIZON,
        static_feature_names=STATIC_FEATURE_NAMES_V2,
    )
    train_hist = model.fit(
        frames,
        metas,
        train_start=protocol.TRAIN_START,
        train_end=protocol.TRAIN_END,
        val_start=protocol.VAL_START,
        val_end=protocol.VAL_END,
        seq_len=180,
        horizon=protocol.HORIZON,
        stride_days=10,
        epochs=20,
        batch_size=512,
        lr=1.5e-3,
        bias_weight=0.15,
        device=device,
        seed=42,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = ARTIFACTS_DIR / "regional_lstm_200.pt"
    model.save(ckpt_path)
    print(
        f"Saved {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB) | {train_hist}",
        flush=True,
    )

    print("Evaluating regional_lstm_200 on the 30 held out test basins (2022 to 2025)...", flush=True)
    eval_scores = _evaluate_on_bench30(model, device=device)

    summary_30_path = RESULTS_DIR / "summary.json"
    baseline_30 = {}
    if summary_30_path.is_file():
        s30 = json.loads(summary_30_path.read_text(encoding="utf-8"))
        for mode in ("nwp", "observed"):
            baseline_30[mode] = s30["overall"][mode].get("regional_lstm", {})

    report = {
        "n_train_basins": len(frames),
        "max_train_area_km2": round(max(float(m["area_km2"]) for m in metas.values()), 1),
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "training": train_hist,
        "eval_30_basins": eval_scores,
        "baseline_regional_lstm_30": baseline_30,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_out = RESULTS_DIR / "regional_lstm_200_eval.json"
    eval_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
