"""Spatial zero shot (PUB: Predictions in Ungauged Basins) backtest and drought hit rate audit.

Evaluates regional_lstm_200.pt vs regional_lstm_30.pt on up to 40 unseen French
stations (outside the 200 training basins) over the preregistered 2022 to 2025 test
window (91 non overlapping 14 day issue dates), plus a Summer 2022 and Summer 2023
drought hit rate audit (+1d, +7d, +14d) on both the unseen PUB stations and the
30 seen benchmark stations.

Caches downloaded CSVs under datasets/multi_basin_pub/ (gitignored).
Writes results to benchmark/multi_basin/results/zero_shot_pub_eval.json.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_zero_shot_pub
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
import torch

from benchmark.multi_basin import dataset, metrics, protocol
from benchmark.multi_basin.run_live_forecasts import fetch_hubeau_flow
from benchmark.multi_basin.train_regional_200 import (
    _extract_obs_windows,
    _fetch_archive_grid_batch,
    select_200_stations,
)
from model.hydro import RegionalLSTMForecaster

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
STATIONS_30_PATH = BENCHMARK_DIR / "stations_30.json"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
LIVE_PATH = BENCHMARK_DIR / "results" / "live_forecasts_latest.json"
CACHE_200_DIR = REPO_ROOT / "datasets" / "multi_basin_200"
CACHE_PUB_DIR = REPO_ROOT / "datasets" / "multi_basin_pub"
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"

DATA_START = date(2021, 11, 1)
DATA_END = date(2025, 12, 15)
CANDIDATE_COUNT = 50
TARGET_COUNT = 40
MIN_COVERAGE = 0.80

METRIC_KEYS = [
    "kge",
    "nse",
    "log_nse",
    "mae",
    "rmse",
    "crps",
    "coverage_80",
    "peak_timing_mae_days",
    "low_kge",
    "high_kge",
]


def _excluded_training_ids(
    all_stations: list[dict[str, Any]],
    bench_ids: set[str],
) -> set[str]:
    selected_200 = select_200_stations(all_stations, bench_ids, target_total=200)
    excluded = {s["station_id"] for s in selected_200} | set(bench_ids)
    if CACHE_200_DIR.is_dir():
        for p in CACHE_200_DIR.glob("*.csv"):
            excluded.add(p.stem)
    return excluded


def select_candidate_stations(
    all_stations: list[dict[str, Any]],
    live_stations: dict[str, Any],
    excluded_ids: set[str],
    *,
    n_candidates: int = CANDIDATE_COUNT,
) -> list[dict[str, Any]]:
    """Select stratified active unseen candidates spanning regimes, areas, and dams."""
    eligible: list[dict[str, Any]] = []
    for s in all_stations:
        sid = s["station_id"]
        if sid in excluded_ids:
            continue
        if not s.get("monthly_q") or len(s["monthly_q"]) < 12:
            continue
        if s.get("q25_train") is None:
            continue
        rec = live_stations.get(sid) or {}
        gap = rec.get("flow_gap_days")
        if gap is None or gap > 3:
            continue
        eligible.append(s)

    by_regime: dict[str, list[dict[str, Any]]] = {}
    for s in eligible:
        by_regime.setdefault(s["regime"], []).append(s)

    regimes = sorted(by_regime.keys())
    per_reg = max(1, n_candidates // max(1, len(regimes)))

    picked: dict[str, dict[str, Any]] = {}
    # First pass: stratified per regime, picking spread across area AND prioritizing some dammed basins.
    for reg in regimes:
        pool = sorted(by_regime[reg], key=lambda x: float(x.get("area_km2") or 0.0))
        if len(pool) <= per_reg:
            for s in pool:
                picked[s["station_id"]] = s
            continue
        # Reserve up to 2 slots per regime for dammed basins if present.
        dammed = [s for s in pool if float(s.get("dam_influence") or 0.0) > 0.0]
        reg_picked: list[dict[str, Any]] = []
        if dammed:
            dam_step = max(1, len(dammed) // 2)
            for ds in dammed[::dam_step][:2]:
                if ds["station_id"] not in picked:
                    reg_picked.append(ds)
                    picked[ds["station_id"]] = ds
        rem_slots = per_reg - len(reg_picked)
        if rem_slots > 0:
            idxs = np.linspace(0, len(pool) - 1, rem_slots, dtype=int).tolist()
            for idx in idxs:
                cand = pool[idx]
                if cand["station_id"] not in picked:
                    reg_picked.append(cand)
                    picked[cand["station_id"]] = cand
            # Fill any duplicate index collision
            if len(reg_picked) < per_reg:
                for cand in pool:
                    if len(reg_picked) >= per_reg:
                        break
                    if cand["station_id"] not in picked:
                        reg_picked.append(cand)
                        picked[cand["station_id"]] = cand

    # Top up round robin if fewer than n_candidates
    if len(picked) < n_candidates:
        for reg in regimes:
            for cand in sorted(by_regime[reg], key=lambda x: -float(x.get("area_km2") or 0.0)):
                if len(picked) >= n_candidates:
                    break
                if cand["station_id"] not in picked:
                    picked[cand["station_id"]] = cand

    return list(picked.values())


def _fetch_flow_safe(station_id: str) -> tuple[str, pd.Series]:
    try:
        return station_id, fetch_hubeau_flow(station_id, DATA_START, end_date=DATA_END)
    except Exception:
        return station_id, pd.Series(dtype=np.float64)


def _load_or_download_pub(
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], int]:
    CACHE_PUB_DIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    metas: dict[str, dict[str, Any]] = {}
    to_fetch: list[dict[str, Any]] = []

    for s in candidates:
        sid = s["station_id"]
        csv_path = CACHE_PUB_DIR / f"{sid}.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if not df.empty:
                frames[sid] = df
                metas[sid] = s
                continue
        to_fetch.append(s)

    weather_failures = 0
    if to_fetch:
        print(
            f"Downloading 2021-11 to 2025-12 Hub'Eau flows for {len(to_fetch)} unseen candidates...",
            flush=True,
        )
        flow_map: dict[str, pd.Series] = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            for sid, ser in pool.map(lambda s: _fetch_flow_safe(s["station_id"]), to_fetch):
                flow_map[sid] = ser

        pt_by_sid: dict[str, tuple[float, float]] = {}
        unique_pts: set[tuple[float, float]] = set()
        for s in to_fetch:
            pt = (round(float(s["lat"]), 4), round(float(s["lon"]), 4))
            pt_by_sid[s["station_id"]] = pt
            unique_pts.add(pt)

        print(
            f"Downloading exact coordinate OpenMeteo Archive for {len(unique_pts)} points (batch_size=5)...",
            flush=True,
        )
        weather_map = _fetch_archive_grid_batch(
            sorted(unique_pts),
            start_date=DATA_START,
            end_date=DATA_END,
            batch_size=5,
            delay_s=2.2,
        )

        full_idx = pd.date_range(DATA_START, DATA_END, freq="D")
        for s in to_fetch:
            sid = s["station_id"]
            wdf = weather_map.get(pt_by_sid[sid])
            if wdf is None or wdf.empty:
                weather_failures += 1
                continue
            fser = flow_map.get(sid, pd.Series(dtype=np.float64))
            df = pd.DataFrame(index=full_idx)
            df.index.name = "date"
            df["flow_m3s"] = fser.reindex(full_idx).to_numpy(dtype=np.float64)
            df["precip_obs"] = pd.to_numeric(wdf["precip_obs"].reindex(full_idx), errors="coerce").astype(np.float64)
            df["temp_obs"] = pd.to_numeric(wdf["temp_obs"].reindex(full_idx), errors="coerce").astype(np.float64)
            df.to_csv(CACHE_PUB_DIR / f"{sid}.csv")
            frames[sid] = df
            metas[sid] = s

    return frames, metas, weather_failures


def _filter_to_target_set(
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    *,
    target_count: int = TARGET_COUNT,
    min_coverage: float = MIN_COVERAGE,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, float]]:
    test_idx = pd.date_range(protocol.TEST_START, protocol.TEST_END, freq="D")
    valid: list[tuple[str, float]] = []
    for sid, df in frames.items():
        cov = float(df["flow_m3s"].reindex(test_idx).notna().mean())
        if cov >= min_coverage:
            valid.append((sid, cov))

    # Keep stratified balance across regimes up to target_count
    by_reg: dict[str, list[tuple[str, float]]] = {}
    for sid, cov in valid:
        reg = metas[sid]["regime"]
        by_reg.setdefault(reg, []).append((sid, cov))
    for reg in by_reg:
        by_reg[reg].sort(key=lambda x: (-x[1], x[0]))

    kept: dict[str, float] = {}
    regimes = sorted(by_reg.keys())
    idx = 0
    while len(kept) < target_count:
        added = False
        for reg in regimes:
            if len(kept) >= target_count:
                break
            if idx < len(by_reg[reg]):
                sid, cov = by_reg[reg][idx]
                kept[sid] = cov
                added = True
        if not added:
            break
        idx += 1

    out_frames = {sid: frames[sid] for sid in kept}
    out_metas = {sid: metas[sid] for sid in kept}
    return out_frames, out_metas, kept


def _area_bucket(area_km2: float) -> str:
    if area_km2 < 50.0:
        return "<50 km2"
    if area_km2 < 500.0:
        return "50-500 km2"
    if area_km2 < 2000.0:
        return "500-2000 km2"
    return ">2000 km2"


def _median_metrics(rows: list[dict[str, Any]], keys: list[str] = METRIC_KEYS) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        out[k] = round(float(np.median(vals)), 4) if vals else None
    return out


def _eval_model(
    model: RegionalLSTMForecaster,
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    issue_dates: list[date],
    *,
    weather_mode: str,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    preds: dict[str, dict[str, np.ndarray]] = {}
    for sid, df in frames.items():
        meta = metas[sid]
        pred = model.predict(df, meta, issue_dates, horizon=protocol.HORIZON, weather_mode=weather_mode, device=device)
        y_true = _extract_obs_windows(df, issue_dates, protocol.HORIZON)
        q20 = meta.get("q20_train")
        q90 = meta.get("q90_train")
        if q20 is None:
            q20 = float(np.nanpercentile(df["flow_m3s"].to_numpy(dtype=np.float64), 20))
        if q90 is None:
            q90 = float(np.nanpercentile(df["flow_m3s"].to_numpy(dtype=np.float64), 90))
        sc = metrics.evaluate_forecasts(
            y_true,
            pred["p10"],
            pred["p50"],
            pred["p90"],
            q20=float(q20),
            q90=float(q90),
        )
        valid = np.isfinite(y_true) & np.isfinite(pred["p50"])
        mean_obs = float(np.mean(y_true[valid])) if np.any(valid) else float("nan")
        mean_pred = float(np.mean(pred["p50"][valid])) if np.any(valid) else float("nan")
        bias_ratio = float(mean_pred / mean_obs) if (np.isfinite(mean_obs) and mean_obs > 0) else float("nan")
        area = float(meta.get("area_km2") or 0.0)
        dam = float(meta.get("dam_influence") or 0.0)
        row = {
            "station_id": sid,
            "name": meta.get("name", sid),
            "regime": meta.get("regime", "unknown"),
            "area_km2": round(area, 1),
            "area_bucket": _area_bucket(area),
            "dam_influence": round(dam, 2),
            "bias_ratio": round(bias_ratio, 3) if np.isfinite(bias_ratio) else None,
        }
        for k in METRIC_KEYS:
            v = sc.get(k)
            row[k] = round(float(v), 4) if (v is not None and np.isfinite(v)) else None
        rows.append(row)
        preds[sid] = {"y_true": y_true, "p50": pred["p50"]}
    return rows, preds


def _drought_hit_rates(
    preds: dict[str, dict[str, np.ndarray]],
    metas: dict[str, dict[str, Any]],
    issue_dates: list[date],
    *,
    period_name: str,
) -> dict[str, Any]:
    """Compute TP/FP/FN/precision/recall/F1/CSI for Crise (<=Q05) and AR+ (<=Q10)."""
    out: dict[str, Any] = {}
    summer_months = {6, 7, 8, 9, 10}
    summer_years = {2022, 2023}

    for level_name, q_idx in (("crise_q05", 0), ("alerte_renforcee_q10", 1)):
        level_out: dict[str, Any] = {}
        for lead_label, h_idx in (("+1d", 0), ("+7d", 6), ("+14d", 13)):
            tp = fp = fn = tn = 0
            for sid, arrs in preds.items():
                mq = metas[sid].get("monthly_q") or {}
                y_true = arrs["y_true"]
                p50 = arrs["p50"]
                for i, issued in enumerate(issue_dates):
                    target_date = pd.Timestamp(issued) + pd.Timedelta(days=h_idx + 1)
                    if period_name == "summer_2022_2023":
                        if not (target_date.year in summer_years and target_date.month in summer_months):
                            continue
                    m_vals = mq.get(str(target_date.month))
                    if not m_vals or len(m_vals) < 2:
                        continue
                    thresh = float(m_vals[q_idx])
                    o = float(y_true[i, h_idx])
                    p = float(p50[i, h_idx])
                    if not (np.isfinite(o) and np.isfinite(p)):
                        continue
                    o_evt = o <= thresh
                    p_evt = p <= thresh
                    if o_evt and p_evt:
                        tp += 1
                    elif not o_evt and p_evt:
                        fp += 1
                    elif o_evt and not p_evt:
                        fn += 1
                    else:
                        tn += 1
            prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
            rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
            f1 = (2 * prec * rec / (prec + rec)) if (np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0) else float("nan")
            csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
            level_out[lead_label] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "n_events": tp + fn,
                "precision": round(prec, 4) if np.isfinite(prec) else None,
                "recall": round(rec, 4) if np.isfinite(rec) else None,
                "f1": round(f1, 4) if np.isfinite(f1) else None,
                "csi": round(csi, 4) if np.isfinite(csi) else None,
            }
        out[level_name] = level_out
    return out


def _group_breakdown(rows: list[dict[str, Any]], key_fn) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(key_fn(r), []).append(r)
    out: dict[str, Any] = {}
    for g in sorted(groups.keys()):
        med = _median_metrics(groups[g], ["kge", "low_kge", "log_nse", "coverage_80", "crps"])
        med["n"] = len(groups[g])
        out[g] = med
    return out


def main() -> None:
    t0 = time.perf_counter()
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    all_stations = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    bench_ids = {s["station_id"] for s in bench30}
    live = json.loads(LIVE_PATH.read_text(encoding="utf-8"))
    live_stations = live.get("stations") or {}

    excluded_ids = _excluded_training_ids(all_stations, bench_ids)
    candidates = select_candidate_stations(all_stations, live_stations, excluded_ids, n_candidates=CANDIDATE_COUNT)
    print(f"Excluded {len(excluded_ids)} training/benchmark IDs. Selected {len(candidates)} unseen candidates.", flush=True)

    raw_frames, raw_metas, weather_failures = _load_or_download_pub(candidates)
    print(f"Downloaded/loaded {len(raw_frames)}/{len(candidates)} candidates (weather failures={weather_failures}).", flush=True)

    pub_frames, pub_metas, cov_map = _filter_to_target_set(raw_frames, raw_metas, target_count=TARGET_COUNT, min_coverage=MIN_COVERAGE)
    reg_counts: dict[str, int] = {}
    for m in pub_metas.values():
        reg_counts[m["regime"]] = reg_counts.get(m["regime"], 0) + 1
    dam_count = sum(1 for m in pub_metas.values() if float(m.get("dam_influence") or 0.0) > 0.0)
    print(
        f"Retained {len(pub_frames)} unseen PUB stations (>= {MIN_COVERAGE:.0%} test coverage) | regimes={reg_counts} | dammed={dam_count}",
        flush=True,
    )
    if len(pub_frames) < 25:
        raise RuntimeError(f"Only {len(pub_frames)} unseen stations met coverage threshold (<25).")

    test_issues = protocol.test_issue_dates()
    model_200 = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    model_30 = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_30.pt")

    print(f"Evaluating regional_lstm_200 and regional_lstm_30 on {len(pub_frames)} unseen PUB stations (device={device})...", flush=True)
    rows_200, preds_200 = _eval_model(model_200, pub_frames, pub_metas, test_issues, weather_mode="observed", device=device)
    rows_30, preds_30 = _eval_model(model_30, pub_frames, pub_metas, test_issues, weather_mode="observed", device=device)

    overall_200 = _median_metrics(rows_200)
    overall_30 = _median_metrics(rows_30)

    by_regime = _group_breakdown(rows_200, lambda r: r["regime"])
    by_area = _group_breakdown(rows_200, lambda r: r["area_bucket"])
    by_dam = _group_breakdown(rows_200, lambda r: "dam>0" if r["dam_influence"] > 0 else "dam=0")

    worst_10 = sorted(
        rows_200,
        key=lambda r: r["kge"] if r["kge"] is not None else -999.0,
    )[:10]

    # Load 30 seen benchmark stations for drought hit rate comparison
    manifest = dataset.load_manifest()
    all_by_id = {s["station_id"]: s for s in all_stations}
    b30_metas: dict[str, dict[str, Any]] = {}
    b30_frames: dict[str, pd.DataFrame] = {}
    for m in manifest:
        sid = m["station_id"]
        merged = dict(m)
        if not merged.get("monthly_q") and sid in all_by_id:
            merged["monthly_q"] = all_by_id[sid].get("monthly_q")
        b30_metas[sid] = merged
        b30_frames[sid] = dataset.load_station_data(sid)

    print("Evaluating regional_lstm_200 on 30 seen benchmark stations (observed + nwp) for drought hit rates...", flush=True)
    _, preds_b30_obs = _eval_model(model_200, b30_frames, b30_metas, test_issues, weather_mode="observed", device=device)
    _, preds_b30_nwp = _eval_model(model_200, b30_frames, b30_metas, test_issues, weather_mode="nwp", device=device)

    drought_audit = {
        "pub_unseen_observed": {
            "full_2022_2025": _drought_hit_rates(preds_200, pub_metas, test_issues, period_name="full"),
            "summer_2022_2023": _drought_hit_rates(preds_200, pub_metas, test_issues, period_name="summer_2022_2023"),
        },
        "bench30_seen_observed": {
            "full_2022_2025": _drought_hit_rates(preds_b30_obs, b30_metas, test_issues, period_name="full"),
            "summer_2022_2023": _drought_hit_rates(preds_b30_obs, b30_metas, test_issues, period_name="summer_2022_2023"),
        },
        "bench30_seen_nwp": {
            "full_2022_2025": _drought_hit_rates(preds_b30_nwp, b30_metas, test_issues, period_name="full"),
            "summer_2022_2023": _drought_hit_rates(preds_b30_nwp, b30_metas, test_issues, period_name="summer_2022_2023"),
        },
    }

    report = {
        "n_pub_stations": len(pub_frames),
        "n_candidates": len(candidates),
        "weather_failures": weather_failures,
        "min_coverage": MIN_COVERAGE,
        "test_window": f"{protocol.TEST_START} to {protocol.TEST_END}",
        "n_issue_dates": len(test_issues),
        "regime_counts": reg_counts,
        "dammed_count": dam_count,
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "overall_median_observed": {
            "regional_lstm_200": overall_200,
            "regional_lstm_30": overall_30,
        },
        "breakdown_regional_lstm_200": {
            "by_regime": by_regime,
            "by_area_bucket": by_area,
            "by_dam": by_dam,
        },
        "worst_10_stations": worst_10,
        "drought_hit_rate_audit": drought_audit,
        "per_station_regional_lstm_200": rows_200,
        "per_station_regional_lstm_30": rows_30,
        "coverage_by_station": {sid: round(c, 4) for sid, c in cov_map.items()},
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "zero_shot_pub_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Concise stdout summary
    print("\n=== ZERO SHOT PUB OVERALL MEDIANS (observed weather, 2022 to 2025) ===")
    print(f"{'Metric':22s} | {'LSTM-30':>10s} | {'LSTM-200':>10s} | {'Delta':>10s}")
    print("-" * 62)
    for k in METRIC_KEYS:
        v30 = overall_30.get(k)
        v200 = overall_200.get(k)
        d = (v200 - v30) if (v30 is not None and v200 is not None) else None
        s30 = f"{v30:.4f}" if v30 is not None else "n/a"
        s200 = f"{v200:.4f}" if v200 is not None else "n/a"
        sd = f"{d:+.4f}" if d is not None else "n/a"
        print(f"{k:22s} | {s30:>10s} | {s200:>10s} | {sd:>10s}")

    print("\n=== LSTM-200 BY REGIME ===")
    for k, v in by_regime.items():
        print(f"  {k:20s} (n={v['n']:2d}) | KGE={v['kge']} | low_KGE={v['low_kge']} | log_NSE={v['log_nse']} | cov80={v['coverage_80']}")

    print("\n=== LSTM-200 BY AREA ===")
    for k in ("<50 km2", "50-500 km2", "500-2000 km2", ">2000 km2"):
        if k in by_area:
            v = by_area[k]
            print(f"  {k:20s} (n={v['n']:2d}) | KGE={v['kge']} | low_KGE={v['low_kge']} | log_NSE={v['log_nse']} | cov80={v['coverage_80']}")

    print("\n=== LSTM-200 BY DAM INFLUENCE ===")
    for k, v in by_dam.items():
        print(f"  {k:20s} (n={v['n']:2d}) | KGE={v['kge']} | low_KGE={v['low_kge']} | log_NSE={v['log_nse']} | cov80={v['coverage_80']}")

    print("\n=== WORST 10 UNSEEN STATIONS (by KGE) ===")
    for r in worst_10:
        print(
            f"  {r['station_id']} {r['name'][:28]:28s} | {r['regime'][:10]:10s} | {r['area_km2']:7.1f}km2 | dam={r['dam_influence']:4.1f}"
            f" | KGE={r['kge']} | low={r['low_kge']} | logNSE={r['log_nse']} | bias={r['bias_ratio']}"
        )

    print("\n=== DROUGHT HIT RATE AUDIT (Summer 2022 & 2023 Jun-Oct) ===")
    for cohort, data in drought_audit.items():
        print(f"\n  [{cohort}]")
        for level in ("crise_q05", "alerte_renforcee_q10"):
            for lead in ("+1d", "+7d", "+14d"):
                m = data["summer_2022_2023"][level][lead]
                print(
                    f"    {level:20s} {lead:4s} | n_evt={m['n_events']:4d} | TP={m['tp']:3d} FP={m['fp']:3d} FN={m['fn']:3d}"
                    f" | P={m['precision']} R={m['recall']} F1={m['f1']} CSI={m['csi']}"
                )

    print(f"\nSaved report to {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
