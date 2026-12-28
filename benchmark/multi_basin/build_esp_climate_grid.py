"""Build a compact 11 year (2011 to 2021) French ESP climate grid from local caches.

Reads cached daily precipitation and mean temperature CSVs from
datasets/multi_basin/ (30 benchmark stations) and datasets/multi_basin_200/
(170 additional training stations) with zero external API calls.

Snaps stations to a 0.75 deg grid, keeps unique cells, rounds precip_mm and
temp_c to 0.1 for high compression, and saves float16 arrays to:
  benchmark/multi_basin/artifacts/esp_climate_grid_11yr.npz

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.build_esp_climate_grid
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
CACHE_30_DIR = REPO_ROOT / "datasets" / "multi_basin"
CACHE_200_DIR = REPO_ROOT / "datasets" / "multi_basin_200"
OUT_PATH = BENCHMARK_DIR / "artifacts" / "esp_climate_grid_11yr.npz"

GRID_DEG = 0.75
START_DATE = "2011-01-01"
END_DATE = "2021-12-31"


def _snap(lat: float, lon: float, deg: float = GRID_DEG) -> tuple[float, float]:
    return (round(round(lat / deg) * deg, 4), round(round(lon / deg) * deg, 4))


def _load_station_weather(sid: str) -> pd.DataFrame | None:
    for d in (CACHE_200_DIR, CACHE_30_DIR):
        p = d / f"{sid}.csv"
        if p.is_file():
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            if "precip_obs" in df.columns and "temp_obs" in df.columns:
                return df[["precip_obs", "temp_obs"]]
    return None


def main() -> None:
    all_stations = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    meta_by_id = {s["station_id"]: s for s in all_stations}
    full_idx = pd.date_range(START_DATE, END_DATE, freq="D")

    cell_p: dict[tuple[float, float], list[np.ndarray]] = {}
    cell_t: dict[tuple[float, float], list[np.ndarray]] = {}

    candidate_ids = sorted(
        {p.stem for p in CACHE_30_DIR.glob("*.csv")}
        | {p.stem for p in CACHE_200_DIR.glob("*.csv")}
    )
    used = 0
    for sid in candidate_ids:
        meta = meta_by_id.get(sid)
        if not meta:
            continue
        wdf = _load_station_weather(sid)
        if wdf is None or wdf.empty:
            continue
        sub = wdf.reindex(full_idx)
        p_arr = pd.to_numeric(sub["precip_obs"], errors="coerce").to_numpy(dtype=np.float64)
        t_arr = pd.to_numeric(sub["temp_obs"], errors="coerce").to_numpy(dtype=np.float64)
        if np.isnan(p_arr).mean() > 0.05 or np.isnan(t_arr).mean() > 0.05:
            continue
        cell = _snap(float(meta["lat"]), float(meta["lon"]))
        cell_p.setdefault(cell, []).append(p_arr)
        cell_t.setdefault(cell, []).append(t_arr)
        used += 1

    cells = sorted(cell_p.keys())
    if not cells:
        raise RuntimeError("No cached 2011 to 2021 climate CSVs found.")

    n_cells = len(cells)
    n_days = len(full_idx)
    lats = np.array([c[0] for c in cells], dtype=np.float32)
    lons = np.array([c[1] for c in cells], dtype=np.float32)
    dates_i32 = np.array([int(d.strftime("%Y%m%d")) for d in full_idx], dtype=np.int32)

    precip = np.empty((n_cells, n_days), dtype=np.float16)
    temp = np.empty((n_cells, n_days), dtype=np.float16)

    for i, c in enumerate(cells):
        p_mean = np.nanmean(np.stack(cell_p[c], axis=0), axis=0)
        t_mean = np.nanmean(np.stack(cell_t[c], axis=0), axis=0)
        p_mean = np.where(np.isfinite(p_mean), np.maximum(p_mean, 0.0), 0.0)
        t_mean = pd.Series(t_mean).interpolate(limit_direction="both").fillna(10.0).to_numpy(dtype=np.float64)
        precip[i] = np.round(p_mean, 1).astype(np.float16)
        temp[i] = np.round(t_mean, 1).astype(np.float16)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        lats=lats,
        lons=lons,
        dates=dates_i32,
        precip_mm=precip,
        temp_c=temp,
    )
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(
        f"Saved {OUT_PATH} ({size_kb:.1f} KB) | cells={n_cells} (from {used} stations), "
        f"days={n_days} ({START_DATE} to {END_DATE})",
        flush=True,
    )


if __name__ == "__main__":
    main()
