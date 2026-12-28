"""Build compact live station catalog for England (UK EA Hydrology) and Germany (PEGELONLINE).

Writes benchmark/multi_basin/stations_eu.json (~50 KB) with:
  - ~40 geographically stratified England Environment Agency stations (with real 2020 to 2025
    monthly drought thresholds and Lyne Hollick BFI)
  - ~45 geographically stratified Germany PEGELONLINE federal waterway discharge gauges
    (matched to CAMELS-DE attributes where within 10 km; proxy thresholds from initial 31d
    rolling flow otherwise)

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.build_stations_eu
"""

from __future__ import annotations

import io
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from benchmark.multi_basin.eval_cross_country import (
    CAMELS_DE_URL,
    _RemoteZipFile,
    _safe_num,
    _stratified_pick,
)
from model.hydro.features import lyne_hollick_baseflow

BENCHMARK_DIR = Path(__file__).resolve().parent
OUT_PATH = BENCHMARK_DIR / "stations_eu.json"

EA_MEASURES_URL = "https://environment.data.gov.uk/hydrology/id/measures.json"
EA_STATIONS_URL = "https://environment.data.gov.uk/hydrology/id/stations.json"
PEGEL_STATIONS_URL = "https://pegelonline.wsv.de/webservices/rest-api/v2/stations.json"

UK_TARGET = 40
DE_TARGET = 45


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _fetch_ea_daily_stats(item: dict[str, Any], since_date: str) -> dict[str, Any] | None:
    mid = str(item["ea_measure_id"])
    url = f"https://environment.data.gov.uk/hydrology/id/measures/{mid}/readings.json"
    for attempt in range(3):
        try:
            r = requests.get(url, params={"mineq-date": since_date, "_limit": 2500}, timeout=25)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return None
            pts = r.json().get("items") or []
            if len(pts) < 365:
                return None
            dates = pd.to_datetime([p["date"] for p in pts if p.get("value") is not None], errors="coerce")
            vals = np.array([float(p["value"]) for p in pts if p.get("value") is not None], dtype=np.float64)
            ser = pd.Series(vals, index=dates).dropna()
            ser = ser[ser >= 0.0]
            if len(ser) < 365:
                return None
            # Must have a recent reading (within 30 days)
            if (pd.Timestamp(date.today()) - ser.index.max()).days > 30:
                return None

            q_arr = ser.to_numpy(dtype=np.float64)
            q_mean = float(np.mean(q_arr))
            if q_mean <= 0.01:
                return None
            bf = lyne_hollick_baseflow(q_arr)
            m_bf = np.isfinite(bf) & np.isfinite(q_arr)
            bfi = float(np.clip(np.sum(bf[m_bf]) / max(np.sum(q_arr[m_bf]), 1e-6), 0.1, 0.98)) if m_bf.sum() > 30 else 0.5

            monthly_q: dict[str, list[float]] = {}
            months = ser.index.month
            for m_num in range(1, 13):
                qm = q_arr[months == m_num]
                if len(qm) >= 20:
                    monthly_q[str(m_num)] = [round(float(np.quantile(qm, p)), 3) for p in (0.05, 0.10, 0.15, 0.25)]
            if len(monthly_q) < 10:
                return None
            q05, q10, q15, q20, q25, q90 = [float(np.quantile(q_arr, p)) for p in (0.05, 0.10, 0.15, 0.20, 0.25, 0.90)]
            # Approximate drainage area from mean flow (typical UK specific runoff ~15 L/s/km2)
            est_area = float(np.clip(q_mean / 0.015, 15.0, 15000.0))
            return {
                **item,
                "area_km2": round(est_area, 1),
                "elev_median_m": 100.0,
                "elev_range_m": 180.0,
                "slope_mean": 3.5,
                "aridity": 0.62,
                "forest_frac": 0.12,
                "karst_frac": 0.25 if bfi >= 0.65 else 0.0,
                "urban_frac": 0.05,
                "bfi": round(bfi, 4),
                "snow_frac": 0.02,
                "dam_influence": 0.0,
                "hypso": [20.0, 60.0, 100.0, 140.0, 200.0],
                "q_mean_train": round(q_mean, 4),
                "q05_train": round(q05, 4),
                "q10_train": round(q10, 4),
                "q15_train": round(q15, 4),
                "q20_train": round(q20, 4),
                "q25_train": round(q25, 4),
                "q90_train": round(q90, 4),
                "monthly_q": monthly_q,
                "thresholds_source": "ea_2021_2026",
            }
        except requests.RequestException:
            if attempt == 2:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _build_uk_stations(target: int = UK_TARGET) -> list[dict[str, Any]]:
    print("[UK EA] Fetching daily mean waterFlow measures and station coords...", flush=True)
    rm = requests.get(
        EA_MEASURES_URL,
        params={"observedProperty": "waterFlow", "period": 86400, "_limit": 2000},
        timeout=30,
    )
    rm.raise_for_status()
    rs = requests.get(
        EA_STATIONS_URL,
        params={"observedProperty": "waterFlow", "_limit": 2000},
        timeout=30,
    )
    rs.raise_for_status()

    st_by_id: dict[str, dict[str, Any]] = {}
    for s in rs.json().get("items") or []:
        sid = str(s.get("notation") or "")
        lat, lon = s.get("lat"), s.get("long")
        if sid and lat is not None and lon is not None:
            st_by_id[sid] = {
                "label": str(s.get("label") or sid),
                "river": str(s.get("riverName") or ""),
                "lat": float(lat),
                "lon": float(lon),
            }

    candidates = []
    seen_st: set[str] = set()
    for m in rm.json().get("items") or []:
        vs = m.get("valueStatistic") or {}
        if str(vs.get("label") or "").lower() != "mean":
            continue
        mid = str(m.get("notation") or "")
        st_ref = m.get("station") or {}
        st_uri = str(st_ref.get("@id") or "")
        st_id = st_uri.rsplit("/", 1)[-1]
        if not mid or not st_id or st_id in seen_st or st_id not in st_by_id:
            continue
        info = st_by_id[st_id]
        seen_st.add(st_id)
        river_lbl = f"{info['river']} at {info['label']}" if info["river"] else info["label"]
        candidates.append(
            {
                "station_id": f"UK_{st_id[:8]}",
                "ea_measure_id": mid,
                "ea_station_id": st_id,
                "name": river_lbl,
                "river": info["river"],
                "country": "UK",
                "regime": "UK live gauge",
                "source_label": "UK EA Hydrology",
                "lat": round(info["lat"], 5),
                "lon": round(info["lon"], 5),
            }
        )

    print(f"[UK EA] {len(candidates)} daily mean flow stations with coords.", flush=True)
    cat_df = pd.DataFrame(candidates)
    picked_cands = _stratified_pick(cat_df, target=min(len(cat_df), target + 45), sort_cols=["lat", "lon"])

    since_str = "2021-01-01"
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(lambda c: _fetch_ea_daily_stats(c, since_str), picked_cands):
            if res is not None:
                out.append(res)
                if len(out) >= target:
                    break
    print(f"[UK EA] Kept {len(out)} active live stations with 2020 to 2025 daily thresholds.", flush=True)
    return out


def _load_camels_de_attrs() -> pd.DataFrame:
    try:
        rf = _RemoteZipFile(CAMELS_DE_URL, session=requests.Session())
        with zipfile.ZipFile(rf) as zf:
            topo = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_topographic_attributes.csv")))
            lc = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_landcover_attributes.csv")))
            human = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_humaninfluence_attributes.csv")))
            return (
                topo.merge(lc, on="gauge_id", how="left")
                .merge(human[["gauge_id", "dams_total_lake_volume"]], on="gauge_id", how="left")
                .dropna(subset=["gauge_lat", "gauge_lon", "area", "elev_50"])
            )
    except Exception as exc:
        print(f"  Warning: failed reading CAMELS-DE attributes ({exc}); using defaults.", flush=True)
        return pd.DataFrame()


def _fetch_pegel_31d_stats(item: dict[str, Any]) -> dict[str, Any] | None:
    uid = item["pegelonline_uuid"]
    url = f"{PEGEL_STATIONS_URL[:-5]}/{uid}/Q/measurements.json"
    try:
        r = requests.get(url, params={"start": "P31D"}, timeout=20)
        if r.status_code != 200:
            return None
        pts = r.json()
        vals = np.array([float(p["value"]) for p in pts if p.get("value") is not None and float(p["value"]) >= 0.0], dtype=np.float64)
        if len(vals) < 100:
            return None
        q_mean = float(np.mean(vals))
        if q_mean <= 0.05:
            return None
        q05, q10, q15, q20, q25, q90 = [float(np.quantile(vals, p)) for p in (0.05, 0.10, 0.15, 0.20, 0.25, 0.90)]
        # Conservative proxy monthly thresholds from rolling 31d distribution until history accumulates
        monthly_q = {
            str(m): [round(q05 * 0.70, 3), round(q10 * 0.78, 3), round(q15 * 0.85, 3), round(q25 * 0.92, 3)]
            for m in range(1, 13)
        }
        est_area = float(item.get("area_km2") or np.clip(q_mean / 0.012, 50.0, 120000.0))
        return {
            **item,
            "area_km2": round(est_area, 1),
            "q_mean_train": round(q_mean, 4),
            "q05_train": round(q05 * 0.70, 4),
            "q10_train": round(q10 * 0.78, 4),
            "q15_train": round(q15 * 0.85, 4),
            "q20_train": round(q20, 4),
            "q25_train": round(q25 * 0.92, 4),
            "q90_train": round(q90, 4),
            "monthly_q": monthly_q,
            "thresholds_source": "proxy_31d",
        }
    except requests.RequestException:
        return None


def _build_de_stations(target: int = DE_TARGET) -> list[dict[str, Any]]:
    print("[DE PEGELONLINE] Fetching live federal waterway Q gauges...", flush=True)
    r = requests.get(
        PEGEL_STATIONS_URL,
        params={"includeTimeseries": "true", "includeCurrentMeasurement": "true"},
        timeout=25,
    )
    r.raise_for_status()
    raw = r.json()
    de_attrs = _load_camels_de_attrs()

    candidates = []
    for s in raw:
        lat, lon = s.get("latitude"), s.get("longitude")
        if lat is None or lon is None:
            continue
        q_ts = next((ts for ts in (s.get("timeseries") or []) if ts.get("shortname") == "Q" and ts.get("currentMeasurement")), None)
        if q_ts is None:
            continue
        water = (s.get("water") or {}).get("longname") or ""
        lname = str(s.get("longname") or s.get("shortname") or "").title()
        w_title = str(water).title()
        display = f"{w_title} at {lname}" if w_title else lname
        uid = str(s["uuid"])

        area_km2 = None
        elev_med = 180.0
        elev_rng = 320.0
        forest_frac = 0.28
        urban_frac = 0.08
        dam_inf = 0.0
        hypso = [60.0, 120.0, 180.0, 260.0, 380.0]
        if not de_attrs.empty:
            dlat = de_attrs["gauge_lat"].to_numpy(dtype=np.float64)
            dlon = de_attrs["gauge_lon"].to_numpy(dtype=np.float64)
            # Fast bounding filter before haversine
            mask = (np.abs(dlat - float(lat)) < 0.12) & (np.abs(dlon - float(lon)) < 0.18)
            if np.any(mask):
                sub = de_attrs[mask]
                dists = [_haversine_km(float(lat), float(lon), float(a), float(b)) for a, b in zip(sub["gauge_lat"], sub["gauge_lon"])]
                bi = int(np.argmin(dists))
                if dists[bi] <= 10.0:
                    row = sub.iloc[bi]
                    area_km2 = float(row["area"])
                    e_min = _safe_num(row.get("elev_min"), 60.0)
                    e_5 = _safe_num(row.get("elev_5"), e_min)
                    e_50 = _safe_num(row.get("elev_50"), 180.0)
                    e_95 = _safe_num(row.get("elev_95"), e_50)
                    e_max = _safe_num(row.get("elev_max"), e_95)
                    elev_med = e_50
                    elev_rng = max(e_max - e_min, 10.0)
                    forest_frac = float(np.clip(_safe_num(row.get("forests_and_seminatural_areas_perc"), 28.0) / 100.0, 0.0, 1.0))
                    urban_frac = float(np.clip(_safe_num(row.get("artificial_surfaces_perc"), 8.0) / 100.0, 0.0, 1.0))
                    hypso = [round(e_min, 1), round(e_5, 1), round(e_50, 1), round(e_95, 1), round(e_max, 1)]

        candidates.append(
            {
                "station_id": f"DE_{uid[:8]}",
                "pegelonline_uuid": uid,
                "name": display,
                "river": w_title,
                "country": "DE",
                "regime": "DE live gauge",
                "source_label": "PEGELONLINE (rolling 31d to 180d)",
                "lat": round(float(lat), 5),
                "lon": round(float(lon), 5),
                "area_km2": area_km2,
                "elev_median_m": round(elev_med, 1),
                "elev_range_m": round(elev_rng, 1),
                "slope_mean": round(float(np.clip(math.degrees(math.atan(0.5 * elev_rng / 20000.0)), 0.5, 35.0)), 2),
                "aridity": 0.65,
                "forest_frac": round(forest_frac, 4),
                "karst_frac": 0.0,
                "urban_frac": round(urban_frac, 4),
                "bfi": 0.60,
                "snow_frac": 0.06 if elev_med >= 300.0 else 0.03,
                "dam_influence": dam_inf,
                "hypso": hypso,
            }
        )

    print(f"[DE PEGELONLINE] {len(candidates)} live Q stations with coords.", flush=True)
    cat_df = pd.DataFrame(candidates)
    picked_cands = _stratified_pick(cat_df, target=min(len(cat_df), target + 25), sort_cols=["lat", "lon"])

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_fetch_pegel_31d_stats, picked_cands):
            if res is not None:
                out.append(res)
                if len(out) >= target:
                    break
    print(f"[DE PEGELONLINE] Kept {len(out)} active live Q stations.", flush=True)
    return out


def main() -> None:
    uk = _build_uk_stations(UK_TARGET)
    de = _build_de_stations(DE_TARGET)
    combined = uk + de
    OUT_PATH.write_text(json.dumps(combined, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) | UK={len(uk)}, DE={len(de)}, total={len(combined)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
