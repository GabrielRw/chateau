"""Select and download a stratified 30 basin CAMELS-FR dataset with observed and archived NWP weather.

Usage:
  .venv/bin/python -m benchmark.multi_basin.dataset --select-and-download
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
ATTR_ZIP = REPO_ROOT / "datasets" / "camels-fr" / "CAMELS_FR_attributes.zip"
OUT_DIR = REPO_ROOT / "datasets" / "multi_basin"
MANIFEST_PATH = Path(__file__).with_name("stations_30.json")

HUBEAU_URL = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

START_DATE = "2011-01-01"
END_DATE = "2025-12-15"
NWP_START = "2022-05-01"
TEST_START = "2022-06-01"
TEST_END = "2025-11-30"
HEADERS = {"User-Agent": "chateau-multi-basin-benchmark"}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _read_attr(z: zipfile.ZipFile, rel_path: str) -> pd.DataFrame:
    return pd.read_csv(z.open(rel_path), sep=";", na_values=["NA"], low_memory=False)


def load_catalog() -> pd.DataFrame:
    """Load and merge static CAMELS-FR attributes for all 654 gauging stations."""
    with zipfile.ZipFile(ATTR_ZIP) as z:
        gen = _read_attr(z, "CAMELS_FR_attributes/static_attributes/CAMELS_FR_station_general_attributes.csv")
        topo = _read_attr(z, "CAMELS_FR_attributes/static_attributes/CAMELS_FR_topography_general_attributes.csv")
        topo_q = _read_attr(z, "CAMELS_FR_attributes/static_attributes/CAMELS_FR_topography_quantiles_attributes.csv")
        hgl = _read_attr(z, "CAMELS_FR_attributes/static_attributes/CAMELS_FR_hydrogeology_attributes.csv")
        lc = _read_attr(z, "CAMELS_FR_attributes/static_attributes/CAMELS_FR_land_cover_attributes.csv")
        clim = _read_attr(z, "CAMELS_FR_attributes/time_series_statistics/CAMELS_FR_climatic_statistics.csv")
        hyd = _read_attr(z, "CAMELS_FR_attributes/time_series_statistics/CAMELS_FR_hydrological_signatures.csv")
        dams = _read_attr(z, "CAMELS_FR_attributes/static_attributes/CAMELS_FR_human_influences_dams.csv")

    hypso = (
        topo_q.sort_values(["sta_code_h3", "top_qnt_quant"])
        .groupby("sta_code_h3")["top_qnt_altitude"]
        .apply(lambda s: [float(v) for v in s.fillna(0.0)])
    )
    elev_range = (
        topo_q.groupby("sta_code_h3")["top_qnt_altitude"]
        .agg(lambda s: float(s.max() - s.min()))
    )
    elev_median = (
        topo_q.groupby("sta_code_h3")["top_qnt_altitude"]
        .median()
    )

    df = gen[["sta_code_h3", "sta_label", "sta_y_w84", "sta_x_w84", "sta_area_snap"]].copy()
    df = df.rename(columns={
        "sta_code_h3": "station_id",
        "sta_label": "name",
        "sta_y_w84": "lat",
        "sta_x_w84": "lon",
        "sta_area_snap": "area_km2",
    })
    df["river"] = df["name"].fillna("").str.split(" à ", n=1).str[0].str.strip()
    df = df.merge(topo[["sta_code_h3", "top_altitude_mean", "top_slo_mean"]].rename(columns={"sta_code_h3": "station_id"}), on="station_id", how="left")
    df = df.merge(hgl[["sta_code_h3", "hgl_krs_karstic"]].rename(columns={"sta_code_h3": "station_id"}), on="station_id", how="left")
    df = df.merge(lc[["sta_code_h3", "clc_2018_lvl1_1", "clc_2018_lvl1_3"]].rename(columns={"sta_code_h3": "station_id"}), on="station_id", how="left")
    df = df.merge(clim[["sta_code_h3", "cli_aridity_ou", "cli_psol_frac_safran", "cli_prec_mean"]].rename(columns={"sta_code_h3": "station_id"}), on="station_id", how="left")
    df = df.merge(hyd[["sta_code_h3", "hyd_bfi_ladson", "hyd_q_mean"]].rename(columns={"sta_code_h3": "station_id"}), on="station_id", how="left")
    df = df.merge(dams[["sta_code_h3", "dam_influence"]].rename(columns={"sta_code_h3": "station_id"}), on="station_id", how="left")

    df["hypso"] = df["station_id"].map(hypso)
    df["elev_median_m"] = df["station_id"].map(elev_median).fillna(df["top_altitude_mean"])
    df["elev_range_m"] = df["station_id"].map(elev_range).fillna(0.0)
    df["slope_mean"] = df["top_slo_mean"].fillna(0.0)
    df["karst_frac"] = (df["hgl_krs_karstic"].fillna(0.0) / 100.0).clip(0.0, 1.0)
    df["urban_frac"] = (df["clc_2018_lvl1_1"].fillna(0.0) / 100.0).clip(0.0, 1.0)
    df["forest_frac"] = (df["clc_2018_lvl1_3"].fillna(0.0) / 100.0).clip(0.0, 1.0)
    df["aridity"] = df["cli_aridity_ou"].fillna(1.0)
    df["snow_frac"] = df["cli_psol_frac_safran"].fillna(0.0)
    df["bfi"] = df["hyd_bfi_ladson"].fillna(0.5)
    df["dam_influence"] = df["dam_influence"].fillna(0.0)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    df["area_km2"] = df["area_km2"].astype(float)
    return df


def find_upstream_station(row: pd.Series, catalog: pd.DataFrame) -> str | None:
    """Find the closest upstream gauge on the same river name with 15% to 85% drainage area."""
    river = str(row["river"] or "").strip().lower()
    if not river:
        return None
    same = catalog[
        (catalog["station_id"] != row["station_id"])
        & (catalog["river"].fillna("").str.strip().str.lower() == river)
        & (catalog["area_km2"] >= 0.15 * row["area_km2"])
        & (catalog["area_km2"] <= 0.85 * row["area_km2"])
    ]
    if same.empty:
        return None
    best_id, best_dist = None, float("inf")
    for _, cand in same.iterrows():
        dist = _haversine_km(row["lat"], row["lon"], cand["lat"], cand["lon"])
        if dist < 120.0 and dist < best_dist:
            best_id, best_dist = str(cand["station_id"]), dist
    return best_id


def candidate_pools(catalog: pd.DataFrame) -> dict[str, list[str]]:
    """Build ordered candidate lists for 5 diverse French hydrological regimes."""
    used: set[str] = set()
    pools: dict[str, list[str]] = {}

    def _take(name: str, frame: pd.DataFrame) -> None:
        ids = [sid for sid in frame["station_id"].tolist() if sid not in used]
        pools[name] = ids
        used.update(ids[:20])

    # 1. Alpine and mountain snowmelt basins (highest snow fraction)
    _take("alpine_snow", catalog.sort_values(["snow_frac", "elev_median_m"], ascending=False).head(30))
    # 2. Karstic and groundwater dominated basins
    karst = catalog[(catalog["karst_frac"] >= 0.4) & (catalog["bfi"] >= 0.5)]
    _take("karst_groundwater", karst.sort_values(["karst_frac", "bfi"], ascending=False).head(30))
    # 3. Mediterranean dry / flashy basins (southern France, low aridity / high PET ratio)
    med = catalog[(catalog["lat"] <= 44.5) & (catalog["lon"] >= 2.0) & (catalog["snow_frac"] < 0.08)]
    _take("mediterranean_dry", med.sort_values("aridity", ascending=False).head(30))
    # 4. Large mainstem rivers (prefer stations with a matched upstream gauge)
    large = catalog.sort_values("area_km2", ascending=False).head(60).copy()
    large["has_up"] = large.apply(lambda r: find_upstream_station(r, catalog) is not None, axis=1)
    _take("large_mainstem", large.sort_values(["has_up", "area_km2"], ascending=False).head(30))
    # 5. Oceanic pluvial lowland basins (northern / western France)
    pluvial = catalog[(catalog["elev_median_m"] <= 450) & (catalog["snow_frac"] < 0.05) & (catalog["karst_frac"] < 0.3)]
    _take("oceanic_pluvial", pluvial.sort_values("lon", ascending=True).head(35))
    return pools


def _get_json(url: str, params: dict[str, Any], *, timeout: int = 60, retries: int = 3) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(2.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as err:
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_err}")


def fetch_hubeau_flow(station_id: str, start: str = START_DATE, end: str = END_DATE) -> pd.Series:
    """Fetch daily mean discharge (QmnJ) in m3/s from Hub'Eau."""
    params: dict[str, Any] = {
        "code_entite": station_id,
        "grandeur_hydro_elab": "QmnJ",
        "date_debut_obs_elab": start,
        "date_fin_obs_elab": end,
        "size": 10000,
    }
    url: str | None = HUBEAU_URL
    rows: list[tuple[str, float]] = []
    while url:
        payload = _get_json(url, params if url == HUBEAU_URL else {}, timeout=45)
        for item in payload.get("data") or ():
            val = item.get("resultat_obs_elab")
            dt = item.get("date_obs_elab")
            if dt is not None and val is not None:
                rows.append((str(dt)[:10], float(val) / 1000.0))
        url = payload.get("next")
        params = {}
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["date", "flow_m3s"]).drop_duplicates("date", keep="last")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["flow_m3s"].sort_index()


def fetch_openmeteo_daily(url: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    payload = _get_json(
        url,
        {
            "latitude": f"{lat:.5f}",
            "longitude": f"{lon:.5f}",
            "start_date": start,
            "end_date": end,
            "daily": "precipitation_sum,temperature_2m_mean",
            "timezone": "Europe/Paris",
        },
        timeout=60,
    )
    daily = payload["daily"]
    idx = pd.to_datetime(daily["time"])
    return pd.DataFrame(
        {
            "precip_mm": pd.Series(daily["precipitation_sum"], index=idx, dtype=float),
            "temp_c": pd.Series(daily["temperature_2m_mean"], index=idx, dtype=float),
        },
        index=idx,
    )


def _coverage(series: pd.Series, start: str, end: str) -> float:
    if series.empty:
        return 0.0
    idx = pd.date_range(start, end, freq="D")
    return float(series.reindex(idx).notna().mean())


def download_station(row: pd.Series, upstream_id: str | None) -> tuple[dict[str, Any], pd.DataFrame]:
    sid = str(row["station_id"])
    flow = fetch_hubeau_flow(sid)
    train_cov = _coverage(flow, "2012-01-01", "2019-12-31")
    test_cov = _coverage(flow, TEST_START, TEST_END)
    if train_cov < 0.85 or test_cov < 0.85:
        raise ValueError(f"{sid} insufficient flow coverage: train={train_cov:.2%}, test={test_cov:.2%}")

    obs_wx = fetch_openmeteo_daily(ARCHIVE_URL, float(row["lat"]), float(row["lon"]), START_DATE, END_DATE)
    nwp_wx = fetch_openmeteo_daily(HIST_FORECAST_URL, float(row["lat"]), float(row["lon"]), NWP_START, END_DATE)

    idx = pd.date_range(START_DATE, END_DATE, freq="D")
    frame = pd.DataFrame(index=idx)
    frame["flow_m3s"] = flow.reindex(idx)
    frame["precip_obs"] = obs_wx["precip_mm"].reindex(idx)
    frame["temp_obs"] = obs_wx["temp_c"].reindex(idx)
    frame["precip_nwp"] = nwp_wx["precip_mm"].reindex(idx)
    frame["temp_nwp"] = nwp_wx["temp_c"].reindex(idx)

    if upstream_id:
        try:
            up_flow = fetch_hubeau_flow(upstream_id)
            frame["upstream_flow_m3s"] = up_flow.reindex(idx)
        except Exception:
            frame["upstream_flow_m3s"] = np.nan
            upstream_id = None
    else:
        frame["upstream_flow_m3s"] = np.nan

    train_flow = frame.loc["2012-01-01":"2019-12-31", "flow_m3s"].dropna()
    test_flow = frame.loc[TEST_START:TEST_END, "flow_m3s"].dropna()
    nwp_cov = _coverage(frame["precip_nwp"], TEST_START, TEST_END)

    meta = {
        "station_id": sid,
        "name": str(row["name"]),
        "river": str(row["river"]),
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
        "area_km2": float(row["area_km2"]),
        "elev_median_m": float(row["elev_median_m"]),
        "elev_range_m": float(row["elev_range_m"]),
        "slope_mean": float(row["slope_mean"]),
        "aridity": float(row["aridity"]),
        "forest_frac": float(row["forest_frac"]),
        "karst_frac": float(row["karst_frac"]),
        "urban_frac": float(row["urban_frac"]),
        "snow_frac": float(row["snow_frac"]),
        "bfi": float(row["bfi"]),
        "dam_influence": float(row["dam_influence"]),
        "hypso": list(row["hypso"]) if isinstance(row["hypso"], list) else [],
        "upstream_station_id": upstream_id,
        "q_mean_train": float(train_flow.mean()),
        "q20_train": float(train_flow.quantile(0.20)),
        "q90_train": float(train_flow.quantile(0.90)),
        "train_coverage": round(train_cov, 4),
        "test_coverage": round(test_cov, 4),
        "nwp_test_coverage": round(nwp_cov, 4),
        "test_q_mean": float(test_flow.mean()) if not test_flow.empty else 0.0,
    }
    return meta, frame


def select_and_download(per_regime: int = 6) -> list[dict[str, Any]]:
    catalog = load_catalog()
    by_id = catalog.set_index("station_id", drop=False)
    pools = candidate_pools(catalog)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    for regime, ids in pools.items():
        regime_rows: list[dict[str, Any]] = []
        print(f"Selecting {per_regime} stations for regime '{regime}'...")
        for sid in ids:
            if len(regime_rows) >= per_regime:
                break
            if sid in chosen_ids:
                continue
            row = by_id.loc[sid]
            parquet_path = OUT_DIR / f"{sid}.parquet"
            upstream_id = find_upstream_station(row, catalog)
            try:
                meta, frame = download_station(row, upstream_id)
                meta["regime"] = regime
                frame.to_parquet(parquet_path)
                regime_rows.append(meta)
                chosen_ids.add(sid)
                print(
                    f"  [{len(regime_rows)}/{per_regime}] {sid} ({meta['name'][:32]}) "
                    f"train={meta['train_coverage']:.0%} test={meta['test_coverage']:.0%} "
                    f"nwp={meta['nwp_test_coverage']:.0%} up={meta['upstream_station_id']}"
                )
            except Exception as err:
                print(f"  skip {sid}: {err}")
        selected.extend(regime_rows)

    MANIFEST_PATH.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(selected)} stations to {MANIFEST_PATH}")
    return selected


def load_station_data(station_id: str) -> pd.DataFrame:
    return pd.read_parquet(OUT_DIR / f"{station_id}.parquet")


def load_manifest() -> list[dict[str, Any]]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-and-download", action="store_true")
    ap.add_argument("--per-regime", type=int, default=6)
    args = ap.parse_args()
    if args.select_and_download:
        select_and_download(per_regime=args.per_regime)


if __name__ == "__main__":
    main()
