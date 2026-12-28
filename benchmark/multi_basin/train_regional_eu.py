"""Train Pan European Regional LSTM (200 FR + 60 DE + 60 UK) and evaluate honestly.

Strict zero leakage holds:
  - All 25 German test stations (CAMELS-DE, 2017 to 2020) are excluded from training AND
    all 60 German training basins are truncated at 2016-12-31 (unseen in both space and time).
  - All 25 UK test stations (NRFA gdf + cdr + NASA POWER T2M, 2022 to 2025) are excluded from training.
  - All 40 French PUB unseen basins are excluded from training.

Saves the EU checkpoint to datasets/cross_country/regional_lstm_eu.pt (keeps artifacts/ < 5 MB)
and writes the full before/after comparison into benchmark/multi_basin/results/cross_country_eval.json.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.train_regional_eu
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

from benchmark.multi_basin import dataset, protocol
from benchmark.multi_basin.eval_cross_country import (
    CAMELS_DE_URL,
    DE_BASELINE,
    DE_TEST,
    MIN_BASE_COVERAGE,
    NRFA_INFO_URL,
    OUT_PATH,
    UK_BASELINE,
    UK_TEST,
    _RemoteZipFile,
    _compute_baseline_hydro_stats,
    _evaluate_country,
    _fetch_nasa_power_point,
    _fetch_nrfa_series,
    _fetch_official_camels_de_baselines,
    _load_germany,
    _load_uk,
    _non_overlapping_issues,
    _parse_uk_station_row,
    _safe_num,
    _stratified_pick,
)
from benchmark.multi_basin.train_regional_200 import (
    ARTIFACTS_DIR,
    CACHE_200_DIR,
    RESULTS_DIR,
    STATIONS_30_PATH,
    STATIONS_ALL_PATH,
    _evaluate_on_bench30,
    _load_or_download_frames,
    select_200_stations,
)
from model.hydro import RegionalLSTMForecaster
from model.hydro.features import STATIC_FEATURE_NAMES_V2

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "datasets" / "cross_country"
EU_CKPT_PATH = CACHE_DIR / "regional_lstm_eu.pt"
PUB_CACHE_DIR = REPO_ROOT / "datasets" / "multi_basin_pub"
PUB_EVAL_PATH = RESULTS_DIR / "zero_shot_pub_eval.json"

N_DE_TRAIN = 60
N_UK_TRAIN = 60


def _load_de_train_frames(
    exclude_ids: set[str],
    target: int = N_DE_TRAIN,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    cache = CACHE_DIR / "de_train"
    cache.mkdir(parents=True, exist_ok=True)
    meta_file = cache / "meta.json"
    if meta_file.is_file():
        mlist = json.loads(meta_file.read_text(encoding="utf-8"))
        frames, metas = {}, {}
        for m in mlist:
            p = cache / f"{m['station_id']}.csv"
            if p.is_file() and m["station_id"] not in exclude_ids:
                frames[m["station_id"]] = pd.read_csv(p, index_col=0, parse_dates=True)
                metas[m["station_id"]] = m
        if len(frames) >= target:
            print(f"[DE train] Loaded {len(frames)} cached stations (<= 2016-12-31)", flush=True)
            return frames, metas

    print(f"[DE train] Fetching {target} German training basins (strictly <= 2016-12-31)...", flush=True)
    rf = _RemoteZipFile(CAMELS_DE_URL, session=requests.Session())
    frames, metas = {}, {}
    kept: list[dict[str, Any]] = []
    with zipfile.ZipFile(rf) as zf:
        topo = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_topographic_attributes.csv")))
        lc = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_landcover_attributes.csv")))
        human = pd.read_csv(io.BytesIO(zf.read("CAMELS_DE_humaninfluence_attributes.csv")))
        merged = (
            topo.merge(lc, on="gauge_id", how="left")
            .merge(human[["gauge_id", "dams_total_lake_volume"]], on="gauge_id", how="left")
        )
        merged = merged.dropna(subset=["gauge_id", "gauge_lat", "gauge_lon", "area", "elev_50", "elev_min", "elev_max"])
        merged = merged[(merged["area"] >= 20.0) & (merged["area"] <= 30000.0)]
        merged = merged[~merged["gauge_id"].astype(str).isin(exclude_ids)].copy()

        cands = _stratified_pick(merged, target=target + 55, sort_cols=["gauge_lat", "elev_50", "area"])
        available = set(zf.namelist())
        train_idx = pd.date_range("2011-01-01", "2016-12-31", freq="D")
        base_idx = pd.date_range("2011-01-01", "2016-12-31", freq="D")

        for row in cands:
            if len(frames) >= target:
                break
            gid = str(row["gauge_id"])
            entry = f"timeseries/CAMELS_DE_hydromet_timeseries_{gid}.csv"
            if entry not in available:
                continue
            ts = pd.read_csv(
                io.BytesIO(zf.read(entry)),
                usecols=["date", "discharge_vol_obs", "precipitation_mean", "temperature_mean"],
            )
            ts["date"] = pd.to_datetime(ts["date"])
            ts = ts.set_index("date").sort_index()
            df = pd.DataFrame(index=train_idx)
            df.index.name = "date"
            df["flow_m3s"] = pd.to_numeric(ts["discharge_vol_obs"], errors="coerce").reindex(train_idx)
            df["precip_obs"] = pd.to_numeric(ts["precipitation_mean"], errors="coerce").reindex(train_idx)
            df["temp_obs"] = pd.to_numeric(ts["temperature_mean"], errors="coerce").reindex(train_idx)
            if float(df["flow_m3s"].reindex(base_idx).notna().mean()) < MIN_BASE_COVERAGE:
                continue
            if float(df["precip_obs"].notna().mean()) < 0.95 or float(df["temp_obs"].notna().mean()) < 0.95:
                continue
            lat, lon, area = float(row["gauge_lat"]), float(row["gauge_lon"]), float(row["area"])
            hstats = _compute_baseline_hydro_stats(df, "2011-01-01", "2016-12-31", lat)
            if hstats is None:
                continue
            e_min = _safe_num(row.get("elev_min"), 0.0)
            e_5 = _safe_num(row.get("elev_5"), e_min)
            e_50 = _safe_num(row.get("elev_50"), e_min)
            e_95 = _safe_num(row.get("elev_95"), e_50)
            e_max = _safe_num(row.get("elev_max"), e_95)
            elev_range = max(e_max - e_min, 10.0)
            slope_deg = math.degrees(math.atan(0.5 * elev_range / max(math.sqrt(area) * 1000.0, 500.0)))
            dams_vol_m3 = _safe_num(row.get("dams_total_lake_volume"), 0.0) * 1e6
            dam_inf = float(np.clip(dams_vol_m3 / max(hstats["q_mean_train"] * 86400.0 * 365.25, 1.0), 0.0, 10.0))

            meta = {
                "station_id": f"DE_TR_{gid}",
                "name": str(row.get("gauge_name") or gid),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "area_km2": round(area, 2),
                "elev_median_m": round(e_50, 1),
                "elev_range_m": round(elev_range, 1),
                "slope_mean": round(float(np.clip(slope_deg, 0.5, 45.0)), 2),
                "forest_frac": round(float(np.clip(_safe_num(row.get("forests_and_seminatural_areas_perc")) / 100.0, 0.0, 1.0)), 4),
                "urban_frac": round(float(np.clip(_safe_num(row.get("artificial_surfaces_perc")) / 100.0, 0.0, 1.0)), 4),
                "karst_frac": 0.0,
                "dam_influence": round(dam_inf, 3),
                "hypso": [round(e_min, 1), round(e_5, 1), round(e_50, 1), round(e_95, 1), round(e_max, 1)],
                **hstats,
            }
            df.to_csv(cache / f"{meta['station_id']}.csv")
            frames[meta["station_id"]] = df
            metas[meta["station_id"]] = meta
            kept.append(meta)
            if len(frames) % 15 == 0 or len(frames) == target:
                print(f"  [DE train {len(frames):2d}/{target}]", flush=True)
    meta_file.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return frames, metas


def _load_uk_train_frames(
    exclude_ids: set[str],
    target: int = N_UK_TRAIN,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    cache = CACHE_DIR / "uk_train"
    cache.mkdir(parents=True, exist_ok=True)
    meta_file = cache / "meta.json"
    if meta_file.is_file():
        mlist = json.loads(meta_file.read_text(encoding="utf-8"))
        frames, metas = {}, {}
        for m in mlist:
            p = cache / f"{m['station_id']}.csv"
            if p.is_file() and m["station_id"].replace("UK_TR_", "") not in exclude_ids:
                frames[m["station_id"]] = pd.read_csv(p, index_col=0, parse_dates=True)
                metas[m["station_id"]] = m
        if len(frames) >= target:
            print(f"[UK train] Loaded {len(frames)} cached stations (<= 2021-12-31)", flush=True)
            return frames, metas

    print(f"[UK train] Fetching {target} UK NRFA (gdf + cdr) training basins (<= 2021-12-31)...", flush=True)
    r = requests.get(
        NRFA_INFO_URL,
        params={"station": "*", "format": "json-object", "fields": "all"},
        timeout=30,
    )
    r.raise_for_status()
    rows = []
    for d in (r.json().get("data") or []):
        parsed = _parse_uk_station_row(d)
        if parsed is not None and parsed["station_id"] not in exclude_ids:
            rows.append(parsed)
    cat_df = pd.DataFrame(rows)
    cands = _stratified_pick(cat_df, target=target + 30, sort_cols=["lat", "elev_50", "area_km2"])
    full_idx = pd.date_range("2011-01-01", "2021-12-31", freq="D")
    base_idx = pd.date_range("2012-01-01", "2019-12-31", freq="D")

    valid_cands: list[tuple[dict[str, Any], pd.Series, pd.Series | None]] = []
    for c in cands:
        if len(valid_cands) >= target:
            break
        sid = c["station_id"]
        fser = _fetch_nrfa_series(sid, "gdf", full_idx)
        if fser is None or float(fser.reindex(base_idx).notna().mean()) < MIN_BASE_COVERAGE:
            continue
        cdr_ser = _fetch_nrfa_series(sid, "cdr", full_idx)
        if cdr_ser is None or float(cdr_ser.reindex(base_idx).notna().mean()) < 0.90:
            continue
        valid_cands.append((c, fser, cdr_ser))

    # Deduplicate NASA POWER temperature fetches onto a 0.5 degree grid for speed
    grid_pts: dict[tuple[float, float], pd.DataFrame] = {}
    frames, metas = {}, {}
    kept: list[dict[str, Any]] = []
    for idx_c, (c, fser, cdr_ser) in enumerate(valid_cands, 1):
        gpt = (round(round(c["lat"] * 2.0) / 2.0, 2), round(round(c["lon"] * 2.0) / 2.0, 2))
        if gpt not in grid_pts:
            grid_pts[gpt] = _fetch_nasa_power_point(gpt[0], gpt[1], "20110101", "20211231")
            time.sleep(0.15)
        wdf = grid_pts[gpt]
        p_cdr = cdr_ser.to_numpy(dtype=np.float64)
        p_fb = wdf["precip_obs"].reindex(full_idx).to_numpy(dtype=np.float64)
        df = pd.DataFrame(index=full_idx)
        df.index.name = "date"
        df["flow_m3s"] = fser.to_numpy(dtype=np.float64)
        df["precip_obs"] = np.where(np.isfinite(p_cdr), np.maximum(p_cdr, 0.0), p_fb)
        df["temp_obs"] = wdf["temp_obs"].reindex(full_idx).to_numpy(dtype=np.float64)

        hstats = _compute_baseline_hydro_stats(df, "2012-01-01", "2019-12-31", c["lat"])
        if hstats is None:
            continue
        e_min, e_10, e_50, e_90, e_max = c["elev_min"], c["elev_10"], c["elev_50"], c["elev_90"], c["elev_max"]
        elev_range = max(e_max - e_min, 10.0)
        slope_deg = math.degrees(math.atan(max(c["dpsbar"], 0.0) / 1000.0))
        meta = {
            "station_id": f"UK_TR_{c['station_id']}",
            "name": c["name"],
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
        df.to_csv(cache / f"{meta['station_id']}.csv")
        frames[meta["station_id"]] = df
        metas[meta["station_id"]] = meta
        kept.append(meta)
        if idx_c % 15 == 0 or idx_c == len(valid_cands):
            print(f"  [UK train {idx_c:2d}/{len(valid_cands)} | {len(grid_pts)} temp cells]", flush=True)

    meta_file.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return frames, metas


def _eval_fr_pub40(model: RegionalLSTMForecaster, device: str) -> dict[str, Any]:
    if not (PUB_EVAL_PATH.is_file() and PUB_CACHE_DIR.is_dir()):
        return {}
    pub_eval = json.loads(PUB_EVAL_PATH.read_text(encoding="utf-8"))
    all_by_id = {s["station_id"]: s for s in json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))}
    pub_sids = [r["station_id"] for r in (pub_eval.get("per_station_regional_lstm_200") or [])]
    frames, metas = {}, {}
    for sid in pub_sids:
        p = PUB_CACHE_DIR / f"{sid}.csv"
        if p.is_file() and sid in all_by_id:
            frames[sid] = pd.read_csv(p, index_col=0, parse_dates=True)
            metas[sid] = all_by_id[sid]
    issues = protocol.test_issue_dates()
    return _evaluate_country(
        "FR_PUB40",
        model,
        frames,
        metas,
        issues,
        "2012-01-01 to 2019-12-31",
        f"{protocol.TEST_START} to {protocol.TEST_END}",
        "CAMELS-FR unseen PUB 40 (observed weather)",
        device,
    )


def main() -> None:
    t0 = time.perf_counter()
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    # 1. Load test sets first (DE 25 + UK 25 CDR) to lock strict exclusion lists
    de_test_frames, de_test_metas = _load_germany(25)
    uk_test_frames, uk_test_metas = _load_uk(25)
    de_issues = _non_overlapping_issues(DE_TEST[0], DE_TEST[1], protocol.HORIZON)
    uk_issues = _non_overlapping_issues(UK_TEST[0], UK_TEST[1], protocol.HORIZON)

    print("Evaluating France-only regional_lstm_200.pt on DE 25 and UK 25 (NRFA cdr)...", flush=True)
    fr_model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    de_fr_only = _evaluate_country(
        "DE (FR-only)",
        fr_model,
        de_test_frames,
        de_test_metas,
        de_issues,
        f"{DE_BASELINE[0]} to {DE_BASELINE[1]}",
        f"{DE_TEST[0]} to {DE_TEST[1]}",
        "CAMELS-DE v1 (Zenodo 13837553, observed basin weather)",
        device,
    )
    de_official = _fetch_official_camels_de_baselines(sorted(de_test_frames.keys()), de_test_metas)
    uk_fr_only = _evaluate_country(
        "UK CDR (FR-only)",
        fr_model,
        uk_test_frames,
        uk_test_metas,
        uk_issues,
        f"{UK_BASELINE[0]} to {UK_BASELINE[1]}",
        f"{UK_TEST[0]} to {UK_TEST[1]}",
        "UK NRFA daily gauged flow (gdf) + catchment rainfall (cdr) + NASA POWER temperature",
        device,
    )

    # 2. Load training sets (200 FR cached + 60 DE <= 2016 + 60 UK <= 2021)
    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    bench_ids = {s["station_id"] for s in bench30}
    all_stations = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    fr_selected = select_200_stations(all_stations, bench_ids, target_total=200)
    fr_frames, fr_metas = _load_or_download_frames(fr_selected, bench_ids)

    de_tr_frames, de_tr_metas = _load_de_train_frames(set(de_test_frames.keys()), target=N_DE_TRAIN)
    uk_tr_frames, uk_tr_metas = _load_uk_train_frames(set(uk_test_frames.keys()), target=N_UK_TRAIN)

    all_frames = {**fr_frames, **de_tr_frames, **uk_tr_frames}
    all_metas = {**fr_metas, **de_tr_metas, **uk_tr_metas}
    print(
        f"Training Pan European RegionalLSTMForecaster on {len(all_frames)} basins "
        f"({len(fr_frames)} FR + {len(de_tr_frames)} DE + {len(uk_tr_frames)} UK) on {device}...",
        flush=True,
    )

    eu_model = RegionalLSTMForecaster(
        hidden_size=128,
        num_layers=2,
        dropout=0.15,
        seq_len=180,
        horizon=protocol.HORIZON,
        static_feature_names=STATIC_FEATURE_NAMES_V2,
    )
    train_hist = eu_model.fit(
        all_frames,
        all_metas,
        train_start="2012-01-01",
        train_end="2019-12-31",
        val_start="2020-01-01",
        val_end="2021-12-31",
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    eu_model.save(EU_CKPT_PATH)
    print(f"Saved {EU_CKPT_PATH} ({EU_CKPT_PATH.stat().st_size / 1024:.1f} KB) | {train_hist}", flush=True)

    # 3. Evaluate Pan European model on DE 25, UK 25 CDR, FR Bench 30, and FR PUB 40
    de_eu = _evaluate_country(
        "DE (EU)",
        eu_model,
        de_test_frames,
        de_test_metas,
        de_issues,
        f"{DE_BASELINE[0]} to {DE_BASELINE[1]}",
        f"{DE_TEST[0]} to {DE_TEST[1]}",
        "CAMELS-DE v1 (Zenodo 13837553, observed basin weather)",
        device,
    )
    uk_eu = _evaluate_country(
        "UK CDR (EU)",
        eu_model,
        uk_test_frames,
        uk_test_metas,
        uk_issues,
        f"{UK_BASELINE[0]} to {UK_BASELINE[1]}",
        f"{UK_TEST[0]} to {UK_TEST[1]}",
        "UK NRFA daily gauged flow (gdf) + catchment rainfall (cdr) + NASA POWER temperature",
        device,
    )
    fr_bench30_eu = _evaluate_on_bench30(eu_model, device=device)
    fr_pub40_eu = _eval_fr_pub40(eu_model, device=device)
    print(f"[FR Bench 30 (EU)] NWP KGE={fr_bench30_eu['nwp']['kge_median']} | Obs KGE={fr_bench30_eu['observed']['kge_median']}", flush=True)

    # Attach official baselines & EU comparison while keeping top-level uk/de keys pointing to the upgraded EU model
    de_eu["official_camels_de_baselines"] = de_official
    de_eu["france_only_baseline"] = {
        "overall_median": de_fr_only["overall_median"],
        "crise_q05": de_fr_only["drought_metrics"]["crise_q05"],
    }
    uk_eu["france_only_baseline"] = {
        "overall_median": uk_fr_only["overall_median"],
        "crise_q05": uk_fr_only["drought_metrics"]["crise_q05"],
    }

    payload = {
        "checkpoint": "regional_lstm_200.pt vs regional_lstm_eu.pt",
        "training_summary": {
            "n_fr": len(fr_frames),
            "n_de": len(de_tr_frames),
            "n_uk": len(uk_tr_frames),
            "n_total": len(all_frames),
            "de_train_cutoff": "2016-12-31",
            "uk_train_cutoff": "2021-12-31",
            "training": train_hist,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        },
        "device": device,
        "de": de_eu,
        "uk": uk_eu,
        "france_regression_check": {
            "bench30_eu": fr_bench30_eu,
            "pub40_eu": fr_pub40_eu.get("overall_median") if fr_pub40_eu else {},
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
