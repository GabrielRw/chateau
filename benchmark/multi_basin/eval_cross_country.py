"""Zero shot cross country evaluation of France trained regional_lstm_200.pt on UK and Germany.

Evaluates the exact France trained checkpoint (zero retraining, zero per station calibration) on:
  - United Kingdom (25 stratified NRFA catchments, OpenMeteo Archive weather, 2022 to 2025)
  - Germany (25 stratified CAMELS-DE catchments via Zenodo HTTP Range requests, 2017 to 2020)

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_cross_country
"""

from __future__ import annotations

import io
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from scipy.stats import norm

from benchmark.multi_basin import metrics, protocol
from benchmark.multi_basin.train_regional_200 import _extract_obs_windows
from model.hydro import RegionalLSTMForecaster
from model.hydro.features import lyne_hollick_baseflow
from model.pet import oudin_pet

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
CACHE_DIR = REPO_ROOT / "datasets" / "cross_country"
OUT_PATH = RESULTS_DIR / "cross_country_eval.json"

CAMELS_DE_URL = "https://zenodo.org/records/13837553/files/camels_de.zip"
NRFA_INFO_URL = "https://nrfaapps.ceh.ac.uk/nrfa/ws/station-info"
NRFA_TS_URL = "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

DE_BASELINE = ("2006-01-01", "2015-12-31")
DE_TEST = ("2017-01-01", "2020-12-15")
UK_BASELINE = ("2012-01-01", "2019-12-31")
UK_TEST = ("2022-06-01", "2025-09-15")

TARGET_PER_COUNTRY = 25
MIN_TEST_COVERAGE = 0.85
MIN_BASE_COVERAGE = 0.80
LOG_SHIFT = 0.01
Z_90 = 1.2815515655446004


class _RemoteZipFile(io.RawIOBase):
    """Seekable HTTP Range wrapper so zipfile reads only the requested entries."""

    def __init__(self, url: str, session: requests.Session | None = None, timeout: int = 30) -> None:
        self.url = url
        self.session = session or requests.Session()
        self.timeout = timeout
        r = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout)
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"Server did not return Content-Range for {url}: {r.headers}")
        self.size = int(cr.split("/")[1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size - 1 if n == -1 else min(self.pos + n - 1, self.size - 1)
        if self.pos > end:
            return b""
        for attempt in range(4):
            try:
                r = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                if r.status_code in (200, 206):
                    data = r.content
                    self.pos += len(data)
                    return data
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                r.raise_for_status()
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed reading byte range {self.pos}-{end} from {self.url}")


def _non_overlapping_issues(start: str, end: str, horizon: int = 14) -> list[pd.Timestamp]:
    out: list[pd.Timestamp] = []
    cur = pd.Timestamp(start)
    stop = pd.Timestamp(end)
    while cur + pd.Timedelta(days=horizon) <= stop + pd.Timedelta(days=14):
        if cur > stop:
            break
        out.append(cur)
        cur += pd.Timedelta(days=horizon)
    return out


def _kge_sqrt(obs: np.ndarray, sim: np.ndarray) -> float:
    o = np.asarray(obs, dtype=np.float64).ravel()
    s = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(o) & np.isfinite(s)
    if mask.sum() < 10:
        return float("nan")
    return float(metrics.kge(np.sqrt(np.maximum(o[mask], 0.0)), np.sqrt(np.maximum(s[mask], 0.0))))


def _split_normal_cdf_below(thresh: float, p10: float, p50: float, p90: float) -> float:
    lt = math.log(max(thresh, 0.0) + LOG_SHIFT)
    l10 = math.log(max(p10, 0.0) + LOG_SHIFT)
    l50 = math.log(max(p50, 0.0) + LOG_SHIFT)
    l90 = math.log(max(p90, 0.0) + LOG_SHIFT)
    if lt <= l50:
        sig = max((l50 - l10) / Z_90, 1e-6)
        return float(norm.cdf((lt - l50) / sig))
    sig = max((l90 - l50) / Z_90, 1e-6)
    return float(norm.cdf((lt - l50) / sig))


def _compute_baseline_hydro_stats(
    df: pd.DataFrame,
    base_start: str,
    base_end: str,
    lat: float,
) -> dict[str, Any] | None:
    sub = df.loc[base_start:base_end]
    q = sub["flow_m3s"].to_numpy(dtype=np.float64)
    p = sub["precip_obs"].to_numpy(dtype=np.float64)
    t = sub["temp_obs"].to_numpy(dtype=np.float64)
    q_fin = q[np.isfinite(q) & (q >= 0.0)]
    if len(q_fin) < 365 * 2:
        return None
    q_mean = float(np.mean(q_fin))
    q20 = float(np.quantile(q_fin, 0.20))
    if q_mean <= 0.0:
        return None

    # Lyne Hollick BFI
    bf = lyne_hollick_baseflow(q)
    mask_bf = np.isfinite(bf) & np.isfinite(q) & (q >= 0.0)
    bfi = float(np.sum(bf[mask_bf]) / max(np.sum(q[mask_bf]), 1e-6)) if mask_bf.sum() > 30 else 0.5
    bfi = float(np.clip(bfi, 0.0, 1.0))

    # Aridity & snow fraction
    valid_w = np.isfinite(p) & np.isfinite(t)
    if valid_w.sum() > 365:
        p_sum = float(np.sum(np.maximum(p[valid_w], 0.0)))
        pet = oudin_pet(sub.index[valid_w], t[valid_w], lat)
        aridity = float(np.sum(pet) / max(p_sum, 1e-3))
        snow_p = float(np.sum(np.maximum(p[valid_w], 0.0)[t[valid_w] <= 0.0]))
        snow_frac = float(snow_p / max(p_sum, 1e-3))
    else:
        aridity = 0.65
        snow_frac = 0.02

    # Monthly drought thresholds (Q05, Q10, Q15, Q25) for each calendar month 1..12
    monthly_q: dict[str, list[float]] = {}
    months = sub.index.month
    for m_num in range(1, 13):
        qm = q[(months == m_num) & np.isfinite(q) & (q >= 0.0)]
        if len(qm) >= 30:
            monthly_q[str(m_num)] = [
                round(float(np.quantile(qm, prob)), 4) for prob in (0.05, 0.10, 0.15, 0.25)
            ]

    return {
        "q_mean_train": round(q_mean, 4),
        "q20_train": round(q20, 4),
        "bfi": round(bfi, 4),
        "aridity": round(float(np.clip(aridity, 0.1, 3.0)), 4),
        "snow_frac": round(float(np.clip(snow_frac, 0.0, 0.95)), 4),
        "monthly_q": monthly_q,
    }


def _safe_num(val: object, default: float = 0.0) -> float:
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _stratified_pick(df: pd.DataFrame, target: int, sort_cols: list[str]) -> list[dict[str, Any]]:
    """Deterministic geographically & topographically stratified selection."""
    if len(df) <= target:
        return df.to_dict(orient="records")
    # Bucket by latitude tercile x elevation tercile x area tercile, round robin pick
    work = df.copy()
    for col in sort_cols:
        work[f"_{col}_q"] = pd.qcut(work[col].rank(method="first"), q=3, labels=False)
    groups: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for _, row in work.iterrows():
        key = tuple(int(row[f"_{c}_q"]) for c in sort_cols)
        groups.setdefault(key, []).append(row.to_dict())
    picked: list[dict[str, Any]] = []
    keys = sorted(groups.keys())
    idx = 0
    while len(picked) < target and any(groups[k] for k in keys):
        k = keys[idx % len(keys)]
        if groups[k]:
            picked.append(groups[k].pop(0))
        idx += 1
    return picked


def _load_germany(target: int = TARGET_PER_COUNTRY) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    de_cache = CACHE_DIR / "de"
    de_cache.mkdir(parents=True, exist_ok=True)
    meta_cache = de_cache / "selected_meta.json"

    if meta_cache.is_file():
        metas_list = json.loads(meta_cache.read_text(encoding="utf-8"))
        frames: dict[str, pd.DataFrame] = {}
        metas: dict[str, dict[str, Any]] = {}
        for m in metas_list:
            p = de_cache / f"{m['station_id']}.csv"
            if p.is_file():
                frames[m["station_id"]] = pd.read_csv(p, index_col=0, parse_dates=True)
                metas[m["station_id"]] = m
        if len(frames) >= target:
            print(f"[DE] Loaded {len(frames)} cached stations from {de_cache}", flush=True)
            return frames, metas

    print("[DE] Reading CAMELS-DE attribute tables via HTTP Range...", flush=True)
    session = requests.Session()
    rf = _RemoteZipFile(CAMELS_DE_URL, session=session)
    with zipfile.ZipFile(rf) as zf:
        topo = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_topographic_attributes.csv")))
        lc = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_landcover_attributes.csv")))
        human = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_humaninfluence_attributes.csv")))
        hydrog = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_hydrogeology_attributes.csv")))

        merged = (
            topo.merge(lc, on="gauge_id", how="left")
            .merge(human[["gauge_id", "dams_num", "dams_total_lake_volume"]], on="gauge_id", how="left")
            .merge(hydrog[["gauge_id", "aquifer_perc"]], on="gauge_id", how="left")
        )
        merged = merged.dropna(subset=["gauge_id", "gauge_lat", "gauge_lon", "area", "elev_50", "elev_min", "elev_max"])
        merged = merged[(merged["area"] >= 20.0) & (merged["area"] <= 30000.0)].copy()

        # Oversample 45 stratified candidates so after completeness filtering we keep 25
        candidates = _stratified_pick(merged, target=45, sort_cols=["gauge_lat", "elev_50", "area"])
        available_names = set(zf.namelist())
        frames = {}
        metas = {}
        kept_list: list[dict[str, Any]] = []
        base_idx = pd.date_range(DE_BASELINE[0], DE_BASELINE[1], freq="D")
        test_idx = pd.date_range(DE_TEST[0], "2020-12-31", freq="D")

        for row in candidates:
            if len(frames) >= target:
                break
            gid = str(row["gauge_id"])
            entry = f"timeseries/CAMELS_DE_hydromet_timeseries_{gid}.csv"
            if entry not in available_names:
                continue
            raw_csv = zf.read(entry)
            ts = pd.read_csv(io.BytesIO(raw_csv), usecols=["date", "discharge_vol_obs", "precipitation_mean", "temperature_mean"])
            ts["date"] = pd.to_datetime(ts["date"])
            ts = ts.set_index("date").sort_index()
            df = pd.DataFrame(index=pd.date_range("2005-01-01", "2020-12-31", freq="D"))
            df.index.name = "date"
            df["flow_m3s"] = pd.to_numeric(ts["discharge_vol_obs"], errors="coerce").reindex(df.index)
            df["precip_obs"] = pd.to_numeric(ts["precipitation_mean"], errors="coerce").reindex(df.index)
            df["temp_obs"] = pd.to_numeric(ts["temperature_mean"], errors="coerce").reindex(df.index)

            if float(df["flow_m3s"].reindex(base_idx).notna().mean()) < MIN_BASE_COVERAGE:
                continue
            if float(df["flow_m3s"].reindex(test_idx).notna().mean()) < MIN_TEST_COVERAGE:
                continue
            if float(df["precip_obs"].reindex(test_idx).notna().mean()) < 0.95:
                continue
            if float(df["temp_obs"].reindex(test_idx).notna().mean()) < 0.95:
                continue

            lat = float(row["gauge_lat"])
            lon = float(row["gauge_lon"])
            area = float(row["area"])
            hstats = _compute_baseline_hydro_stats(df, DE_BASELINE[0], DE_BASELINE[1], lat)
            if hstats is None or len(hstats["monthly_q"]) < 12:
                continue

            e_min = _safe_num(row.get("elev_min"), 0.0)
            e_5 = _safe_num(row.get("elev_5"), e_min)
            e_50 = _safe_num(row.get("elev_50"), e_min)
            e_95 = _safe_num(row.get("elev_95"), e_50)
            e_max = _safe_num(row.get("elev_max"), e_95)
            elev_range = max(e_max - e_min, 10.0)
            # Approximate mean catchment slope in degrees from elevation range / sqrt(area)
            slope_deg = math.degrees(math.atan(0.5 * elev_range / max(math.sqrt(area) * 1000.0, 500.0)))
            dams_vol_m3 = _safe_num(row.get("dams_total_lake_volume"), 0.0) * 1e6
            annual_flow_m3 = max(hstats["q_mean_train"] * 86400.0 * 365.25, 1.0)
            dam_influence = float(np.clip(dams_vol_m3 / annual_flow_m3, 0.0, 10.0))

            meta: dict[str, Any] = {
                "station_id": gid,
                "name": f"{row.get('water_body_name', '')} at {row.get('gauge_name', gid)}".strip(),
                "state": str(row.get("federal_state", "")),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "area_km2": round(area, 2),
                "elev_median_m": round(e_50, 1),
                "elev_range_m": round(elev_range, 1),
                "slope_mean": round(float(np.clip(slope_deg, 0.5, 45.0)), 2),
                "forest_frac": round(float(np.clip(_safe_num(row.get("forests_and_seminatural_areas_perc")) / 100.0, 0.0, 1.0)), 4),
                "urban_frac": round(float(np.clip(_safe_num(row.get("artificial_surfaces_perc")) / 100.0, 0.0, 1.0)), 4),
                # Approximate permeable aquifer proxy; CAMELS-DE does not separate karst cleanly
                "karst_frac": 0.0,
                "dam_influence": round(dam_influence, 3),
                "hypso": [round(e_min, 1), round(e_5, 1), round(e_50, 1), round(e_95, 1), round(e_max, 1)],
                **hstats,
            }
            df.to_csv(de_cache / f"{gid}.csv")
            frames[gid] = df
            metas[gid] = meta
            kept_list.append(meta)
            print(f"  [DE {len(frames):2d}/{target}] {gid} {meta['name'][:36]:36s} area={area:7.0f} km² snow={meta['snow_frac']:.2f}", flush=True)

        meta_cache.write_text(json.dumps(kept_list, indent=2), encoding="utf-8")
    return frames, metas


def _fetch_nasa_power_point(
    lat: float,
    lon: float,
    start_yyyymmdd: str,
    end_yyyymmdd: str,
) -> pd.DataFrame:
    params = {
        "parameters": "PRECTOTCORR,T2M",
        "community": "RE",
        "longitude": round(float(lon), 4),
        "latitude": round(float(lat), 4),
        "start": start_yyyymmdd,
        "end": end_yyyymmdd,
        "format": "JSON",
    }
    for attempt in range(4):
        try:
            r = requests.get(NASA_POWER_URL, params=params, timeout=30)
            if r.status_code == 200:
                pdict = (r.json().get("properties") or {}).get("parameter") or {}
                pr = pdict.get("PRECTOTCORR") or {}
                tm = pdict.get("T2M") or {}
                keys = sorted(set(pr.keys()) | set(tm.keys()))
                idx = pd.to_datetime(keys, format="%Y%m%d")
                p_vals = np.array([float(pr.get(k, -999.0)) for k in keys], dtype=np.float64)
                t_vals = np.array([float(tm.get(k, -999.0)) for k in keys], dtype=np.float64)
                p_vals = np.where(p_vals <= -900.0, np.nan, np.maximum(p_vals, 0.0))
                t_vals = np.where(t_vals <= -900.0, np.nan, t_vals)
                return pd.DataFrame({"precip_obs": p_vals, "temp_obs": t_vals}, index=idx)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"NASA POWER failed after 4 retries for ({lat}, {lon})")


def _fetch_official_camels_de_baselines(
    de_sids: list[str],
    metas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact 2017 to 2020 metrics for official CAMELS-DE LSTM and HBV simulations."""
    rf = _RemoteZipFile(CAMELS_DE_URL, session=requests.Session())
    out: dict[str, Any] = {}
    with zipfile.ZipFile(rf) as zf:
        names = set(zf.namelist())
        rows_by_model: dict[str, list[dict[str, float]]] = {"camels_de_lstm": [], "camels_de_hbv": []}
        for sid in de_sids:
            entry = f"timeseries_simulated/CAMELS_DE_discharge_sim_{sid}.csv"
            if entry not in names:
                continue
            df = pd.read_csv(io.BytesIO(zf.read(entry)), parse_dates=["date"]).set_index("date")
            df = df.loc["2017-01-01":"2020-12-31"]
            obs = pd.to_numeric(df["discharge_vol_obs"], errors="coerce").to_numpy(dtype=np.float64)
            q20 = float(metas[sid]["q20_train"])
            for key, col in (
                ("camels_de_lstm", "discharge_vol_sim_lstm"),
                ("camels_de_hbv", "discharge_vol_sim_hbv"),
            ):
                sim = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
                m = np.isfinite(obs) & np.isfinite(sim)
                if m.sum() < 30:
                    continue
                lo = m & (obs <= q20)
                rows_by_model[key].append(
                    {
                        "kge": float(metrics.kge(obs[m], sim[m])),
                        "kge_sqrt": _kge_sqrt(obs[m], sim[m]),
                        "nse": float(metrics.nse(obs[m], sim[m])),
                        "log_nse": float(metrics.log_nse(obs[m], sim[m])),
                        "low_kge": float(metrics.kge(obs[lo], sim[lo])) if lo.sum() >= 10 else float("nan"),
                        "bias_ratio": float(np.sum(sim[m]) / max(np.sum(obs[m]), 1e-6)),
                    }
                )
        for key, rows in rows_by_model.items():
            out[key] = {
                mk: round(float(np.median([r[mk] for r in rows if math.isfinite(r[mk])])), 4)
                for mk in ("kge", "kge_sqrt", "nse", "log_nse", "low_kge", "bias_ratio")
            }
            out[key]["n_stations"] = len(rows)
            out[key]["mode"] = "open_loop_simulation"
    return out


def _fetch_nrfa_series(station_id: str, data_type: str, full_idx: pd.DatetimeIndex) -> pd.Series | None:
    for attempt in range(3):
        try:
            rf = requests.get(
                NRFA_TS_URL,
                params={"format": "nrfa-csv", "data-type": data_type, "station": station_id},
                timeout=25,
            )
            if rf.status_code == 429 or rf.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if rf.status_code != 200:
                return None
            data_lines = [ln for ln in rf.text.splitlines() if ln and ln[0].isdigit()]
            if not data_lines:
                return None
            rows_pair = [ln.split(",")[:2] for ln in data_lines if "," in ln]
            parsed = pd.DataFrame(rows_pair, columns=["date", "val"])
            parsed["date"] = pd.to_datetime(parsed["date"], errors="coerce")
            parsed = parsed.dropna(subset=["date"]).set_index("date").sort_index()
            return pd.to_numeric(parsed["val"], errors="coerce").reindex(full_idx)
        except requests.RequestException:
            if attempt == 2:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _parse_uk_station_row(d: dict[str, Any]) -> dict[str, Any] | None:
    gs = str(d.get("gdf-start-date") or "9999")
    ge = str(d.get("gdf-end-date") or "0000")
    ll = d.get("lat-long") or {}
    lat = ll.get("latitude")
    lon = ll.get("longitude")
    area = d.get("catchment-area")
    e50 = d.get("50-percentile-altitude")
    emin = d.get("minimum-altitude")
    emax = d.get("maximum-altitude")
    if gs > "2012-01-01" or ge < "2025-09-30":
        return None
    if None in (lat, lon, area, e50, emin, emax):
        return None
    if not (20.0 <= float(area) <= 15000.0):
        return None
    e10 = _safe_num(d.get("10-percentile-altitude"), 0.5 * (float(emin) + float(e50)))
    e90 = _safe_num(d.get("90-percentile-altitude"), 0.5 * (float(e50) + float(emax)))
    wood_dec = _safe_num(d.get("lcm2015-deciduous-woodland"), float("nan"))
    wood_ev = _safe_num(d.get("lcm2015-evergreen-woodland"), float("nan"))
    if math.isfinite(wood_dec) or math.isfinite(wood_ev):
        forest_frac = (wood_dec if math.isfinite(wood_dec) else 0.0) + (wood_ev if math.isfinite(wood_ev) else 0.0)
    else:
        forest_frac = _safe_num(d.get("lcm2007-woodland"), 0.12)
    urban_frac = _safe_num(d.get("lcm2015-built-up-areas"), _safe_num(d.get("urbext-2000"), 0.02))
    karst_frac = _safe_num(d.get("high-perm-bedrock"), 0.0)
    return {
        "station_id": str(d["id"]),
        "name": str(d.get("name") or d["id"]),
        "river": str(d.get("river") or ""),
        "lat": float(lat),
        "lon": float(lon),
        "area_km2": float(area),
        "elev_min": float(emin),
        "elev_10": float(e10),
        "elev_50": float(e50),
        "elev_90": float(e90),
        "elev_max": float(emax),
        "dpsbar": _safe_num(d.get("dpsbar"), 50.0),
        "forest_frac": float(np.clip(forest_frac, 0.0, 1.0)),
        "urban_frac": float(np.clip(urban_frac, 0.0, 1.0)),
        "karst_frac": float(np.clip(karst_frac, 0.0, 1.0)),
    }


def _load_uk(target: int = TARGET_PER_COUNTRY) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    uk_cache = CACHE_DIR / "uk_cdr"
    uk_cache.mkdir(parents=True, exist_ok=True)
    meta_cache = uk_cache / "selected_meta.json"

    if meta_cache.is_file():
        metas_list = json.loads(meta_cache.read_text(encoding="utf-8"))
        frames: dict[str, pd.DataFrame] = {}
        metas: dict[str, dict[str, Any]] = {}
        for m in metas_list:
            p = uk_cache / f"{m['station_id']}.csv"
            if p.is_file():
                frames[m["station_id"]] = pd.read_csv(p, index_col=0, parse_dates=True)
                metas[m["station_id"]] = m
        if len(frames) >= target:
            print(f"[UK] Loaded {len(frames)} cached CDR stations from {uk_cache}", flush=True)
            return frames, metas

    print("[UK] Fetching NRFA station catalog...", flush=True)
    r = requests.get(
        NRFA_INFO_URL,
        params={"station": "*", "format": "json-object", "fields": "all"},
        timeout=30,
    )
    r.raise_for_status()
    rows = [parsed for d in (r.json().get("data") or []) if (parsed := _parse_uk_station_row(d)) is not None]
    cat_df = pd.DataFrame(rows)
    print(f"[UK] {len(cat_df)} NRFA stations cover 2012 to 2025-09-30 cleanly.", flush=True)
    candidates = _stratified_pick(cat_df, target=40, sort_cols=["lat", "elev_50", "area_km2"])

    full_idx = pd.date_range("2011-06-01", "2025-09-30", freq="D")
    base_idx = pd.date_range(UK_BASELINE[0], UK_BASELINE[1], freq="D")
    test_idx = pd.date_range(UK_TEST[0], "2025-09-30", freq="D")

    valid_cands: list[tuple[dict[str, Any], pd.Series, pd.Series | None]] = []
    for c in candidates:
        if len(valid_cands) >= target + 5:
            break
        sid = c["station_id"]
        fser = _fetch_nrfa_series(sid, "gdf", full_idx)
        if fser is None:
            continue
        if float(fser.reindex(base_idx).notna().mean()) < MIN_BASE_COVERAGE:
            continue
        if float(fser.reindex(test_idx).notna().mean()) < MIN_TEST_COVERAGE:
            continue
        cdr_ser = _fetch_nrfa_series(sid, "cdr", full_idx)
        valid_cands.append((c, fser, cdr_ser))

    valid_cands = valid_cands[:target]
    print(f"[UK] Fetching NASA POWER daily temperature (and rain fallback) for {len(valid_cands)} stations...", flush=True)
    weather_by_sid: dict[str, pd.DataFrame] = {}
    for idx_c, (c, _, _) in enumerate(valid_cands, 1):
        weather_by_sid[c["station_id"]] = _fetch_nasa_power_point(
            c["lat"], c["lon"], "20110601", "20250930"
        )
        if idx_c % 5 == 0 or idx_c == len(valid_cands):
            print(f"  [UK weather {idx_c:2d}/{len(valid_cands)}]", flush=True)
        if idx_c < len(valid_cands):
            time.sleep(0.25)

    frames = {}
    metas = {}
    kept_list: list[dict[str, Any]] = []
    for c, fser, cdr_ser in valid_cands:
        sid = c["station_id"]
        wdf = weather_by_sid.get(sid)
        if wdf is None:
            continue
        p_fallback = wdf["precip_obs"].reindex(full_idx).to_numpy(dtype=np.float64)
        if cdr_ser is not None:
            p_cdr = cdr_ser.to_numpy(dtype=np.float64)
            precip = np.where(np.isfinite(p_cdr), np.maximum(p_cdr, 0.0), p_fallback)
        else:
            precip = p_fallback
        df = pd.DataFrame(index=full_idx)
        df.index.name = "date"
        df["flow_m3s"] = fser.to_numpy(dtype=np.float64)
        df["precip_obs"] = precip
        df["temp_obs"] = wdf["temp_obs"].reindex(full_idx).to_numpy(dtype=np.float64)

        hstats = _compute_baseline_hydro_stats(df, UK_BASELINE[0], UK_BASELINE[1], c["lat"])
        if hstats is None or len(hstats["monthly_q"]) < 12:
            continue

        e_min, e_10, e_50, e_90, e_max = c["elev_min"], c["elev_10"], c["elev_50"], c["elev_90"], c["elev_max"]
        elev_range = max(e_max - e_min, 10.0)
        slope_deg = math.degrees(math.atan(max(c["dpsbar"], 0.0) / 1000.0))
        meta: dict[str, Any] = {
            "station_id": sid,
            "name": c["name"],
            "river": c["river"],
            "lat": round(c["lat"], 5),
            "lon": round(c["lon"], 5),
            "area_km2": round(c["area_km2"], 2),
            "elev_median_m": round(e_50, 1),
            "elev_range_m": round(elev_range, 1),
            "slope_mean": round(float(np.clip(slope_deg, 0.5, 45.0)), 2),
            "forest_frac": round(c["forest_frac"], 4),
            "urban_frac": round(c["urban_frac"], 4),
            "karst_frac": round(c["karst_frac"], 4),
            "dam_influence": 0.0,
            "hypso": [round(e_min, 1), round(e_10, 1), round(e_50, 1), round(e_90, 1), round(e_max, 1)],
            **hstats,
        }
        df.to_csv(uk_cache / f"{sid}.csv")
        frames[sid] = df
        metas[sid] = meta
        kept_list.append(meta)
        print(
            f"  [UK {len(frames):2d}/{target}] {sid:6s} {meta['name'][:32]:32s} "
            f"area={c['area_km2']:6.0f} km² perm={meta['karst_frac']:.2f} for={meta['forest_frac']:.2f}",
            flush=True,
        )

    meta_cache.write_text(json.dumps(kept_list, indent=2), encoding="utf-8")
    return frames, metas


def _evaluate_country(
    label: str,
    model: RegionalLSTMForecaster,
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    issue_dates: list[pd.Timestamp],
    baseline_window: str,
    test_window: str,
    data_source: str,
    device: str,
) -> dict[str, Any]:
    per_station: list[dict[str, Any]] = []
    preds_by_sid: dict[str, dict[str, np.ndarray]] = {}

    for sid, df in frames.items():
        meta = metas[sid]
        pred = model.predict(df, meta, issue_dates, horizon=protocol.HORIZON, weather_mode="observed", device=device)
        y_true = _extract_obs_windows(df, issue_dates, protocol.HORIZON)
        p10, p50, p90 = pred["p10"], pred["p50"], pred["p90"]
        preds_by_sid[sid] = {"y_true": y_true, "p10": p10, "p50": p50, "p90": p90}

        mask = np.isfinite(y_true) & np.isfinite(p50)
        yt_f, p50_f = y_true[mask], p50[mask]
        q20 = float(meta["q20_train"])
        q_high = float(np.quantile(yt_f, 0.80)) if yt_f.size > 10 else float("nan")
        lo_mask = mask & (y_true <= q20)
        hi_mask = mask & (y_true >= q_high) if math.isfinite(q_high) else np.zeros_like(mask)
        bias_ratio = float(np.sum(p50_f) / max(np.sum(yt_f), 1e-6)) if yt_f.size else float("nan")

        pk_errs = [
            metrics.peak_timing_error(y_true[i], p50[i])
            for i in range(y_true.shape[0])
        ]
        pk_fin = [e for e in pk_errs if math.isfinite(e)]
        pk_mae = float(np.mean(pk_fin)) if pk_fin else float("nan")

        st_row = {
            "station_id": sid,
            "name": meta["name"],
            "area_km2": meta["area_km2"],
            "elev_median_m": meta["elev_median_m"],
            "bfi": meta["bfi"],
            "snow_frac": meta["snow_frac"],
            "bias_ratio": round(bias_ratio, 4) if math.isfinite(bias_ratio) else None,
            "kge": round(float(metrics.kge(yt_f, p50_f)), 4),
            "kge_sqrt": round(_kge_sqrt(yt_f, p50_f), 4),
            "nse": round(float(metrics.nse(yt_f, p50_f)), 4),
            "log_nse": round(float(metrics.log_nse(yt_f, p50_f)), 4),
            "mae": round(float(metrics.mae(yt_f, p50_f)), 4),
            "crps": round(float(metrics.quantile_crps(y_true, p10, p50, p90)), 4),
            "coverage_80": round(float(metrics.coverage_80(y_true, p10, p90)), 4),
            "peak_timing_mae_days": round(pk_mae, 4) if math.isfinite(pk_mae) else None,
            "low_kge": round(float(metrics.kge(y_true[lo_mask], p50[lo_mask])), 4) if lo_mask.sum() >= 10 else None,
            "high_kge": round(float(metrics.kge(y_true[hi_mask], p50[hi_mask])), 4) if hi_mask.sum() >= 10 else None,
        }
        per_station.append(st_row)

    def _med(key: str) -> float | None:
        vals = [float(r[key]) for r in per_station if r.get(key) is not None and math.isfinite(float(r[key]))]
        return round(float(np.median(vals)), 4) if vals else None

    overall = {
        k: _med(k)
        for k in (
            "kge",
            "kge_sqrt",
            "nse",
            "log_nse",
            "mae",
            "crps",
            "coverage_80",
            "peak_timing_mae_days",
            "low_kge",
            "high_kge",
            "bias_ratio",
        )
    }

    # Drought probability reliability / BSS and hit rates (Crise Q05 & Alerte Renforcee Q10)
    drought: dict[str, Any] = {}
    for level_name, q_idx in (("crise_q05", 0), ("alerte_renforcee_q10", 1)):
        lead_out: dict[str, Any] = {}
        for lead_label, h_idx in (("+1d", 0), ("+7d", 6), ("+14d", 13)):
            probs_l: list[float] = []
            evts_l: list[float] = []
            tp = fp = fn = tn = 0
            for sid, arrs in preds_by_sid.items():
                mq = metas[sid].get("monthly_q") or {}
                yt = arrs["y_true"]
                q10, q50, q90 = arrs["p10"], arrs["p50"], arrs["p90"]
                for i, issued in enumerate(issue_dates):
                    td = pd.Timestamp(issued) + pd.Timedelta(days=h_idx + 1)
                    mv = mq.get(str(td.month))
                    if not mv or len(mv) < 2:
                        continue
                    o = float(yt[i, h_idx])
                    p10_v, p50_v, p90_v = float(q10[i, h_idx]), float(q50[i, h_idx]), float(q90[i, h_idx])
                    if not all(math.isfinite(x) for x in (o, p10_v, p50_v, p90_v)):
                        continue
                    thresh = float(mv[q_idx])
                    probs_l.append(_split_normal_cdf_below(thresh, p10_v, p50_v, p90_v))
                    is_obs = o <= thresh
                    is_pred = p50_v <= thresh
                    evts_l.append(1.0 if is_obs else 0.0)
                    if is_obs and is_pred:
                        tp += 1
                    elif not is_obs and is_pred:
                        fp += 1
                    elif is_obs and not is_pred:
                        fn += 1
                    else:
                        tn += 1
            if not probs_l:
                continue
            pa = np.asarray(probs_l, dtype=np.float64)
            ea = np.asarray(evts_l, dtype=np.float64)
            bs = float(np.mean((pa - ea) ** 2))
            pbar = float(np.mean(ea))
            bs_clim = pbar * (1.0 - pbar)
            bss = 1.0 - bs / bs_clim if bs_clim > 1e-8 else float("nan")
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            csi = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
            lead_out[lead_label] = {
                "n_events": tp + fn,
                "n_samples": len(probs_l),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "csi": round(csi, 4),
                "brier_score": round(bs, 4),
                "bss": round(bss, 4) if math.isfinite(bss) else None,
            }
        drought[level_name] = lead_out

    worst_5 = sorted(per_station, key=lambda r: r["kge"])[:5]
    print(
        f"[{label}] n={len(per_station)} | KGE={overall['kge']} | KGE(sqrt)={overall['kge_sqrt']} | "
        f"NSE={overall['nse']} | logNSE={overall['log_nse']} | cov80={overall['coverage_80']} | "
        f"lowKGE={overall['low_kge']} | bias={overall['bias_ratio']}",
        flush=True,
    )
    print(f"[{label}] Crise Q05 BSS: " + str({k: v["bss"] for k, v in drought["crise_q05"].items()}), flush=True)
    print(f"[{label}] Crise Q05 CSI: " + str({k: v["csi"] for k, v in drought["crise_q05"].items()}), flush=True)

    return {
        "n_stations": len(per_station),
        "baseline_window": baseline_window,
        "test_window": test_window,
        "n_issue_dates": len(issue_dates),
        "data_source": data_source,
        "weather_mode": "observed",
        "overall_median": overall,
        "drought_metrics": drought,
        "worst_5_stations": worst_5,
        "per_station": per_station,
    }


def main() -> None:
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    print(f"Loaded regional_lstm_200.pt on {device}", flush=True)

    de_frames, de_metas = _load_germany(TARGET_PER_COUNTRY)
    de_issues = _non_overlapping_issues(DE_TEST[0], DE_TEST[1], protocol.HORIZON)
    de_res = _evaluate_country(
        "DE",
        model,
        de_frames,
        de_metas,
        de_issues,
        f"{DE_BASELINE[0]} to {DE_BASELINE[1]}",
        f"{DE_TEST[0]} to {DE_TEST[1]}",
        "CAMELS-DE v1 (Zenodo 13837553, observed basin weather)",
        device,
    )

    de_res["official_camels_de_baselines"] = _fetch_official_camels_de_baselines(
        sorted(de_frames.keys()), de_metas
    )

    uk_frames, uk_metas = _load_uk(TARGET_PER_COUNTRY)
    uk_issues = _non_overlapping_issues(UK_TEST[0], UK_TEST[1], protocol.HORIZON)
    uk_res = _evaluate_country(
        "UK",
        model,
        uk_frames,
        uk_metas,
        uk_issues,
        f"{UK_BASELINE[0]} to {UK_BASELINE[1]}",
        f"{UK_TEST[0]} to {UK_TEST[1]}",
        "UK NRFA daily gauged flow (gdf) + catchment rainfall (cdr) + NASA POWER temperature",
        device,
    )

    payload = {
        "checkpoint": "regional_lstm_200.pt",
        "training_country": "France (200 CAMELS-FR basins, zero retraining or calibration)",
        "device": device,
        "uk": uk_res,
        "de": de_res,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
