"""Export compact 14 day backtest hydrographs for all 120 backtested stations.

Zero network requests: reads only cached local data for:
  - 30 core French CAMELS-FR stations (2024-06-12 to 2025-11-12, archived NWP, regional_lstm_200.pt)
  - 40 unseen French PUB stations (2024-06-12 to 2025-11-12, observed weather, regional_lstm_200.pt)
  - 25 unseen UK NRFA (cdr) stations (2024-06-12 to 2025-09-03, observed weather, regional_lstm_eu.pt.gz)
  - 25 unseen Germany CAMELS-DE stations (2018-06-12 to 2020-11-10, observed weather, regional_lstm_eu.pt.gz)

Writes benchmark/multi_basin/results/backtest_extra_hydrographs.json.gz.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.export_extra_backtests
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from benchmark.multi_basin import dataset, protocol
from benchmark.multi_basin.train_regional_200 import _extract_obs_windows
from model.hydro import RegionalLSTMForecaster

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
HYDRO_PATH = RESULTS_DIR / "backtest_hydrographs.csv.gz"
PUB_EVAL_PATH = RESULTS_DIR / "zero_shot_pub_eval.json"
CC_EVAL_PATH = RESULTS_DIR / "cross_country_eval.json"
PUB_CACHE_DIR = REPO_ROOT / "datasets" / "multi_basin_pub"
UK_CACHE_DIR = REPO_ROOT / "datasets" / "cross_country" / "uk_cdr"
DE_CACHE_DIR = REPO_ROOT / "datasets" / "cross_country" / "de"
OUT_PATH = RESULTS_DIR / "backtest_extra_hydrographs.json.gz"


def _r2(arr: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for v in np.asarray(arr, dtype=np.float64).ravel():
        fv = float(v)
        out.append(round(fv, 2) if math.isfinite(fv) else None)
    return out


def _run_trace(
    model: RegionalLSTMForecaster,
    df: pd.DataFrame,
    meta: dict[str, Any],
    issue_dates: list[date],
    *,
    weather_mode: str,
    model_name: str,
    period: str,
    device: str,
) -> dict[str, Any]:
    pred = model.predict(df, meta, issue_dates, horizon=protocol.HORIZON, weather_mode=weather_mode, device=device)
    y_true = _extract_obs_windows(df, issue_dates, protocol.HORIZON)
    iss_list: list[str] = []
    td_list: list[str] = []
    obs_list: list[float] = []
    p10_list: list[float] = []
    p50_list: list[float] = []
    p90_list: list[float] = []
    for i, iss in enumerate(issue_dates):
        iss_s = pd.Timestamp(iss).date().isoformat()
        for h in range(protocol.HORIZON):
            td_s = (pd.Timestamp(iss) + pd.Timedelta(days=h + 1)).date().isoformat()
            iss_list.append(iss_s)
            td_list.append(td_s)
            obs_list.append(float(y_true[i, h]))
            p10_list.append(float(pred["p10"][i, h]))
            p50_list.append(float(pred["p50"][i, h]))
            p90_list.append(float(pred["p90"][i, h]))
    return {
        "model": model_name,
        "weather_mode": weather_mode,
        "period": period,
        "issued_at": iss_list,
        "target_date": td_list,
        "observed": _r2(np.array(obs_list)),
        "p10": _r2(np.array(p10_list)),
        "p50": _r2(np.array(p50_list)),
        "p90": _r2(np.array(p90_list)),
    }


def _meta_slim(src: dict[str, Any], stats: dict[str, Any], *, country: str, cohort: str, regime: str) -> dict[str, Any]:
    q_fields = {}
    mq = src.get("monthly_q") or {}
    for k in ("q05_train", "q10_train", "q15_train", "q20_train", "q25_train", "q_mean_train"):
        val = src.get(k)
        if val is not None:
            q_fields[k] = round(float(val), 3)
    # Derive annual fallback quantiles from monthly_q if missing (e.g. DE/UK meta)
    if mq and "q25_train" not in q_fields:
        q_lists = list(mq.values())
        for idx_q, qk in enumerate(("q05_train", "q10_train", "q15_train", "q25_train")):
            vals = [float(x[idx_q]) for x in q_lists if len(x) > idx_q and x[idx_q] is not None]
            if vals:
                q_fields[qk] = round(float(np.median(vals)), 3)
    return {
        "station_id": str(src["station_id"]),
        "name": str(src.get("name") or src["station_id"]),
        "regime": regime,
        "country": country,
        "cohort": cohort,
        "is_benchmark_30": False,
        "lat": round(float(src["lat"]), 5),
        "lon": round(float(src["lon"]), 5),
        "area_km2": round(float(src.get("area_km2") or 0.0), 1),
        "elev_median_m": round(float(src.get("elev_median_m") or 0.0), 1),
        "snow_frac": round(float(src.get("snow_frac") or 0.0), 3),
        "karst_frac": round(float(src.get("karst_frac") or 0.0), 3),
        "bfi": round(float(src.get("bfi") or 0.0), 3),
        "monthly_q": mq,
        **q_fields,
        "backtest_metrics": {
            k: stats.get(k)
            for k in ("kge", "kge_sqrt", "nse", "log_nse", "low_kge", "high_kge", "coverage_80", "bias_ratio")
            if stats.get(k) is not None
        },
    }


def main() -> None:
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Exporting 120 station backtest traces on {device}...", flush=True)

    fr_model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    eu_model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_eu.pt.gz")
    all_fr_by_id = {s["station_id"]: s for s in json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))}

    # Match exact 38 issue dates shown in Historical backtest dropdown (2024-06-12 to 2025-11-12)
    h_iss_df = pd.read_csv(HYDRO_PATH, usecols=["issued_at"])
    fr_issues = [pd.Timestamp(d).date() for d in sorted(h_iss_df["issued_at"].unique().tolist())]
    uk_issues = [d for d in fr_issues if d <= date(2025, 9, 1)]
    de_issues = [
        (pd.Timestamp("2018-06-12") + pd.Timedelta(days=14 * k)).date()
        for k in range(len(fr_issues))
        if (pd.Timestamp("2018-06-12") + pd.Timedelta(days=14 * k)).date() <= date(2020, 12, 1)
    ]

    traces: dict[str, dict[str, Any]] = {}
    extra_meta: list[dict[str, Any]] = []

    # 1. Core 30 French stations (archived NWP)
    manifest = dataset.load_manifest()
    for m in manifest:
        sid = str(m["station_id"])
        df = dataset.load_station_data(sid)
        traces[sid] = _run_trace(
            fr_model,
            df,
            m,
            fr_issues,
            weather_mode="nwp",
            model_name="regional_lstm_200",
            period=f"{fr_issues[0]} to {fr_issues[-1]}",
            device=device,
        )
    print(f"  [FR core 30] Done ({len(fr_issues)} windows each).", flush=True)

    # 2. Unseen 40 French PUB stations (observed weather)
    pub_eval = json.loads(PUB_EVAL_PATH.read_text(encoding="utf-8"))
    pub_rows = pub_eval.get("per_station_regional_lstm_200") or []
    n_pub = 0
    for st_row in pub_rows:
        sid = str(st_row["station_id"])
        csv_p = PUB_CACHE_DIR / f"{sid}.csv"
        if not csv_p.is_file() or sid not in all_fr_by_id:
            continue
        meta = all_fr_by_id[sid]
        df = pd.read_csv(csv_p, index_col=0, parse_dates=True)
        traces[sid] = _run_trace(
            fr_model,
            df,
            meta,
            fr_issues,
            weather_mode="observed",
            model_name="regional_lstm_200",
            period=f"{fr_issues[0]} to {fr_issues[-1]}",
            device=device,
        )
        extra_meta.append(
            _meta_slim(meta, st_row, country="FR", cohort="FR unseen PUB", regime=str(meta.get("regime") or "PUB"))
        )
        n_pub += 1
    print(f"  [FR PUB {n_pub}] Done ({len(fr_issues)} windows each).", flush=True)

    # 3. Unseen 25 UK (NRFA cdr) and 25 Germany (CAMELS-DE) stations
    cc_eval = json.loads(CC_EVAL_PATH.read_text(encoding="utf-8"))
    uk_meta_list = json.loads((UK_CACHE_DIR / "selected_meta.json").read_text(encoding="utf-8"))
    uk_stats_by_id = {str(r["station_id"]): r for r in (cc_eval["uk"].get("per_station") or [])}
    n_uk = 0
    for meta in uk_meta_list:
        sid = str(meta["station_id"])
        csv_p = UK_CACHE_DIR / f"{sid}.csv"
        if not csv_p.is_file():
            continue
        df = pd.read_csv(csv_p, index_col=0, parse_dates=True)
        traces[sid] = _run_trace(
            eu_model,
            df,
            meta,
            uk_issues,
            weather_mode="observed",
            model_name="regional_lstm_eu",
            period=f"{uk_issues[0]} to {uk_issues[-1]}",
            device=device,
        )
        extra_meta.append(
            _meta_slim(meta, uk_stats_by_id.get(sid, {}), country="UK", cohort="UK NRFA (unseen)", regime="UK backtest")
        )
        n_uk += 1
    print(f"  [UK {n_uk}] Done ({len(uk_issues)} windows each).", flush=True)

    de_meta_list = json.loads((DE_CACHE_DIR / "selected_meta.json").read_text(encoding="utf-8"))
    de_stats_by_id = {str(r["station_id"]): r for r in (cc_eval["de"].get("per_station") or [])}
    n_de = 0
    for meta in de_meta_list:
        sid = str(meta["station_id"])
        csv_p = DE_CACHE_DIR / f"{sid}.csv"
        if not csv_p.is_file():
            continue
        df = pd.read_csv(csv_p, index_col=0, parse_dates=True)
        traces[sid] = _run_trace(
            eu_model,
            df,
            meta,
            de_issues,
            weather_mode="observed",
            model_name="regional_lstm_eu",
            period=f"{de_issues[0]} to {de_issues[-1]}",
            device=device,
        )
        extra_meta.append(
            _meta_slim(meta, de_stats_by_id.get(sid, {}), country="DE", cohort="DE CAMELS-DE (unseen)", regime="DE backtest")
        )
        n_de += 1
    print(f"  [DE {n_de}] Done ({len(de_issues)} windows each).", flush=True)

    payload = {
        "fr_core_count": len(manifest),
        "fr_pub_count": n_pub,
        "uk_count": n_uk,
        "de_count": n_de,
        "total_stations": len(traces),
        "fr_issue_dates": [d.isoformat() for d in fr_issues],
        "de_issue_dates": [d.isoformat() for d in de_issues],
        "stations_meta": extra_meta,
        "traces": traces,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=9))
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) | total={len(traces)} stations "
        f"(30 FR core + {n_pub} FR PUB + {n_uk} UK + {n_de} DE)",
        flush=True,
    )


if __name__ == "__main__":
    main()
