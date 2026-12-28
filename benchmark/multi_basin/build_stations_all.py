"""Build the full ~654 station CAMELS-FR live catalog with 2012 to 2019 Hub'Eau thresholds.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.build_stations_all
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmark.multi_basin import dataset
from benchmark.multi_basin.run_live_forecasts import fetch_hubeau_flow

BENCHMARK_DIR = Path(__file__).resolve().parent
STATIONS_30_PATH = BENCHMARK_DIR / "stations_30.json"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"

TRAIN_START = date(2012, 1, 1)
TRAIN_END = date(2019, 12, 31)
MIN_VALID_DAYS = 180
MIN_MONTH_DAYS = 60


def _fetch_thresholds(station_id: str) -> tuple[str, dict[str, Any], int]:
    try:
        ser = fetch_hubeau_flow(station_id, TRAIN_START, end_date=TRAIN_END)
        clean = ser.dropna()
        clean = clean[np.isfinite(clean.to_numpy(dtype=np.float64)) & (clean.to_numpy(dtype=np.float64) >= 0.0)]
        vals = clean.to_numpy(dtype=np.float64)
    except Exception:
        return station_id, {}, 0

    monthly_q: dict[str, list[float]] = {}
    if not clean.empty:
        months = clean.index.month
        for m in range(1, 13):
            m_vals = clean[months == m].to_numpy(dtype=np.float64)
            if m_vals.size >= MIN_MONTH_DAYS:
                monthly_q[str(m)] = [
                    round(float(np.quantile(m_vals, q)), 3)
                    for q in (0.05, 0.10, 0.15, 0.25)
                ]

    out: dict[str, Any] = {}
    if monthly_q:
        out["monthly_q"] = monthly_q
    if vals.size >= MIN_VALID_DAYS:
        out.update(
            {
                "q_mean_train": _round_opt(float(np.mean(vals)), 4),
                "q05_train": _round_opt(float(np.quantile(vals, 0.05)), 4),
                "q10_train": _round_opt(float(np.quantile(vals, 0.10)), 4),
                "q15_train": _round_opt(float(np.quantile(vals, 0.15)), 4),
                "q20_train": _round_opt(float(np.quantile(vals, 0.20)), 4),
                "q25_train": _round_opt(float(np.quantile(vals, 0.25)), 4),
                "q90_train": _round_opt(float(np.quantile(vals, 0.90)), 4),
            }
        )
    return station_id, out, int(vals.size)


def _assign_regime(row: dict[str, Any]) -> str:
    snow = float(row.get("snow_frac") or 0.0)
    elev = float(row.get("elev_median_m") or 0.0)
    karst = float(row.get("karst_frac") or 0.0)
    lat = float(row.get("lat") or 0.0)
    lon = float(row.get("lon") or 0.0)
    area = float(row.get("area_km2") or 0.0)
    if snow >= 0.15 or elev >= 1000.0:
        return "alpine_snow"
    if karst >= 0.4:
        return "karst_groundwater"
    if lat <= 44.5 and lon >= 2.0 and snow < 0.08:
        return "mediterranean_dry"
    if area >= 1500.0:
        return "large_mainstem"
    return "oceanic_pluvial"


def _compress_hypso(raw: Any) -> list[float]:
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) == 0:
        return []
    arr = [float(v) for v in raw if v is not None and math.isfinite(float(v))]
    if not arr:
        return []
    if len(arr) >= 11:
        sub = arr[::10]
        if len(sub) > 11:
            sub = sub[:11]
        return [round(v, 1) for v in sub]
    return [round(v, 1) for v in arr]


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def main() -> None:
    t0 = time.perf_counter()
    catalog = dataset.load_catalog()
    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    bench30_map = {s["station_id"]: s for s in bench30}

    valid_rows: list[dict[str, Any]] = []
    for _, row in catalog.iterrows():
        lat = float(row["lat"]) if pd.notna(row["lat"]) else float("nan")
        lon = float(row["lon"]) if pd.notna(row["lon"]) else float("nan")
        area = float(row["area_km2"]) if pd.notna(row["area_km2"]) else float("nan")
        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(area) and area > 0.0):
            continue
        valid_rows.append(row.to_dict())

    all_ids = [str(r["station_id"]) for r in valid_rows]
    print(
        f"Loaded {len(valid_rows)} valid CAMELS-FR stations "
        f"({len(bench30_map)} benchmark, {len(all_ids) - len(bench30_map)} additional). "
        "Fetching 2012 to 2019 Hub'Eau QmnJ annual + monthly thresholds...",
        flush=True,
    )

    thresh_map: dict[str, dict[str, Any]] = {}
    with_thresholds = 0
    with_monthly = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, (sid, th, n_days) in enumerate(pool.map(_fetch_thresholds, all_ids), 1):
            thresh_map[sid] = th
            if th.get("q25_train") is not None:
                with_thresholds += 1
            if th.get("monthly_q"):
                with_monthly += 1
            if i % 100 == 0 or i == len(all_ids):
                print(
                    f"  {i}/{len(all_ids)} stations processed "
                    f"(annual={with_thresholds}, monthly={with_monthly})",
                    flush=True,
                )

    out_stations: list[dict[str, Any]] = []
    for r in valid_rows:
        sid = str(r["station_id"])
        lat = float(r["lat"])
        lon = float(r["lon"])
        area = float(r["area_km2"])
        elev_med = float(r["elev_median_m"]) if pd.notna(r.get("elev_median_m")) else 200.0
        elev_rng = float(r["elev_range_m"]) if pd.notna(r.get("elev_range_m")) else 0.0
        slope = float(r["slope_mean"]) if pd.notna(r.get("slope_mean")) else 0.0
        aridity = float(r["aridity"]) if pd.notna(r.get("aridity")) else 1.0
        forest = float(r["forest_frac"]) if pd.notna(r.get("forest_frac")) else 0.0
        karst = float(r["karst_frac"]) if pd.notna(r.get("karst_frac")) else 0.0
        urban = float(r["urban_frac"]) if pd.notna(r.get("urban_frac")) else 0.0
        snow = float(r["snow_frac"]) if pd.notna(r.get("snow_frac")) else 0.0
        bfi = float(r["bfi"]) if pd.notna(r.get("bfi")) else 0.5
        dam = float(r["dam_influence"]) if pd.notna(r.get("dam_influence")) else 0.0

        base_entry: dict[str, Any] = {
            "station_id": sid,
            "name": str(r.get("name") or sid),
            "river": str(r.get("river") or ""),
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "area_km2": round(area, 2),
            "elev_median_m": round(elev_med, 1),
            "elev_range_m": round(elev_rng, 1),
            "slope_mean": round(slope, 2),
            "aridity": round(aridity, 4),
            "forest_frac": round(forest, 4),
            "karst_frac": round(karst, 4),
            "urban_frac": round(urban, 4),
            "snow_frac": round(snow, 4),
            "bfi": round(bfi, 4),
            "dam_influence": round(dam, 3),
            "hypso": _compress_hypso(r.get("hypso")),
        }

        if sid in bench30_map:
            b = bench30_map[sid]
            th = thresh_map.get(sid) or {}
            monthly_q = th.get("monthly_q")
            if monthly_q:
                b["monthly_q"] = monthly_q
            base_entry.update(
                {
                    "is_benchmark_30": True,
                    "regime": str(b["regime"]),
                    "q_mean_train": _round_opt(float(b["q_mean_train"]), 4),
                    "q05_train": _round_opt(float(b["q05_train"]), 4),
                    "q10_train": _round_opt(float(b["q10_train"]), 4),
                    "q15_train": _round_opt(float(b["q15_train"]), 4),
                    "q20_train": _round_opt(float(b["q20_train"]), 4),
                    "q25_train": _round_opt(float(b["q25_train"]), 4),
                    "q90_train": _round_opt(float(b["q90_train"]), 4),
                }
            )
            if monthly_q:
                base_entry["monthly_q"] = monthly_q
        else:
            th = thresh_map.get(sid) or {}
            hyd_q = float(r["hyd_q_mean"]) if pd.notna(r.get("hyd_q_mean")) else float("nan")
            fallback_mean = (
                (hyd_q * area / 86.4) if (math.isfinite(hyd_q) and hyd_q > 0.0) else 1.0
            )
            base_entry.update(
                {
                    "is_benchmark_30": False,
                    "regime": _assign_regime(base_entry),
                    "q_mean_train": th.get("q_mean_train") or _round_opt(fallback_mean, 4),
                    "q05_train": th.get("q05_train"),
                    "q10_train": th.get("q10_train"),
                    "q15_train": th.get("q15_train"),
                    "q20_train": th.get("q20_train"),
                    "q25_train": th.get("q25_train"),
                    "q90_train": th.get("q90_train"),
                }
            )
            if th.get("monthly_q"):
                base_entry["monthly_q"] = th["monthly_q"]
        out_stations.append(base_entry)

    out_stations.sort(key=lambda s: (not s["is_benchmark_30"], s["station_id"]))
    STATIONS_30_PATH.write_text(json.dumps(bench30, indent=2) + "\n", encoding="utf-8")
    STATIONS_ALL_PATH.write_text(
        json.dumps(out_stations, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    size_kb = STATIONS_ALL_PATH.stat().st_size / 1024.0
    total_th = sum(1 for s in out_stations if s.get("q25_train") is not None)
    print(
        f"Wrote {STATIONS_ALL_PATH} ({size_kb:.1f} KB) | "
        f"stations={len(out_stations)}, with_thresholds={total_th}/{len(out_stations)} "
        f"in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
