"""Experiment 1: fuse GR6J physics predictions into TimestralSeqAdapter.

Isolates the effect of adding open loop GR6J+CemaNeige simulated flow features
alongside frozen Timestral-28M quantiles using the exact same train28 windows
(2015-01-01 to 2019-12-31, step_days=28) as PR #22.

Appends 4 GR6J channels to fut_x right after the 6 Timestral channels:
  - log_gr6j_p50: log normalized GR6J open loop flow
  - log_gr6j_delta_t0: log_gr6j_p50 minus observed log flow at issue day t0
  - log_gr6j_res_t0: observed log flow at t0 minus log_gr6j_p50 at lead 1
  - log_ts_minus_gr6j: Timestral log_p50 minus log_gr6j_p50

Caches validation and test predictions under models_cache/ for Experiment 3.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_exp1_gr6j_fusion
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from benchmark.multi_basin import baselines, dataset, metrics, protocol
from model.hydro import (
    DYNAMIC_COLS,
    TimestralSeqAdapter,
    build_dynamic_features,
    extract_static_vector,
)
from model.hydro.hybrid_residual import LOG_NORM_EPS, to_log_norm

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")

PAST_DAYS = 30
FUT_DYN_COLS = [c for c in DYNAMIC_COLS if c not in ("upstream_flow_norm", "has_upstream")]
WEATHER_COLS = (
    "precip_mm",
    "temp_c",
    "pet_mm",
    "liquid_precip_mm",
    "snow_precip_mm",
    "snowmelt_mm",
    "effective_precip_mm",
    "water_balance_mm",
)
PRECIP_COLS = (
    "precip_mm",
    "liquid_precip_mm",
    "snow_precip_mm",
    "snowmelt_mm",
    "effective_precip_mm",
    "water_balance_mm",
)
TEMP_COLS = ("temp_c",)

# Offset in fut_x before dynamic covariates:
# [log_p10, log_p50, log_p90, log_spread, log_obs_t0, log_delta_t0,
#  log_gr6j_p50, log_gr6j_delta_t0, log_gr6j_res_t0, log_ts_minus_gr6j]
DYN_OFFSET = 10
WEATHER_FUT_IDX = tuple(DYN_OFFSET + FUT_DYN_COLS.index(c) for c in WEATHER_COLS)
PRECIP_FUT_IDX = tuple(DYN_OFFSET + FUT_DYN_COLS.index(c) for c in PRECIP_COLS)
TEMP_FUT_IDX = tuple(DYN_OFFSET + FUT_DYN_COLS.index(c) for c in TEMP_COLS)


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def _build_dyn_frame(df: pd.DataFrame, meta: dict[str, Any], *, weather_mode: str) -> pd.DataFrame:
    raw = pd.DataFrame(index=df.index)
    if weather_mode == "nwp":
        raw["precip_mm"] = df["precip_nwp"].combine_first(df["precip_obs"])
        raw["temp_c"] = df["temp_nwp"].combine_first(df["temp_obs"])
    else:
        raw["precip_mm"] = df["precip_obs"]
        raw["temp_c"] = df["temp_obs"]
    return build_dynamic_features(
        raw,
        meta.get("hypso") or [],
        float(meta["lat"]),
        upstream_flow=df["upstream_flow_m3s"] if "upstream_flow_m3s" in df.columns else None,
    )


def _load_ts_cache(sid: str, split_name: str, weather_mode: str) -> dict[str, np.ndarray]:
    path = CACHE_DIR / f"mb_ts28_{sid}_{split_name}_{weather_mode}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cached Timestral file: {path}")
    data = np.load(path)
    return {k: data[k] for k in ("p10", "p50", "p90")}


def _build_fusion_dataset(
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    gr6j_preds: dict[str, dict[str, np.ndarray]],
    sids: list[str],
    issue_dates: list[date],
    *,
    split_name: str,
    weather_mode: str,
    include_y: bool,
    horizon: int = 14,
) -> dict[str, np.ndarray]:
    past_list, fut_list, base_list, qm_list, y_list = [], [], [], [], []
    static_dim = len(extract_static_vector(metas[sids[0]]))

    for sid in sids:
        df = frames[sid]
        meta = metas[sid]
        q_mean = max(float(meta["q_mean_train"]), 1e-4)
        static_vec = extract_static_vector(meta)
        ts = _load_ts_cache(sid, split_name, weather_mode)
        gr = gr6j_preds[sid]

        dyn_obs = _build_dyn_frame(df, meta, weather_mode="observed")
        dyn_fut = _build_dyn_frame(df, meta, weather_mode=weather_mode)
        past_dyn_arr = dyn_obs[list(DYNAMIC_COLS)].to_numpy(dtype=np.float64)
        fut_dyn_arr = dyn_fut[FUT_DYN_COLS].to_numpy(dtype=np.float64)
        flow_arr = df["flow_m3s"].to_numpy(dtype=np.float64)
        idx_map = {ts_d: i for i, ts_d in enumerate(df.index)}

        n = len(issue_dates)
        past_x = np.zeros((n, PAST_DAYS, len(DYNAMIC_COLS) + 2), dtype=np.float32)
        fut_x = np.zeros((n, horizon, DYN_OFFSET + len(FUT_DYN_COLS) + static_dim + 1), dtype=np.float32)

        base_log = to_log_norm(ts["p50"], q_mean, eps=LOG_NORM_EPS).astype(np.float32)
        log_p10 = to_log_norm(ts["p10"], q_mean, eps=LOG_NORM_EPS)
        log_p50 = to_log_norm(ts["p50"], q_mean, eps=LOG_NORM_EPS)
        log_p90 = to_log_norm(ts["p90"], q_mean, eps=LOG_NORM_EPS)
        log_spread = log_p90 - log_p10

        log_gr6j_p50 = to_log_norm(np.nan_to_num(gr["p50"], nan=0.0), q_mean, eps=LOG_NORM_EPS)
        gr6j_finite = np.isfinite(gr["p50"])
        log_gr6j_p50 = np.where(gr6j_finite, log_gr6j_p50, np.nan)

        lead_frac = (np.arange(1, horizon + 1, dtype=np.float64) / float(horizon))[:, None]
        static_grid = np.broadcast_to(static_vec[None, :], (horizon, static_dim))

        for i, issued in enumerate(issue_dates):
            t0 = pd.Timestamp(issued)
            if t0 not in idx_map:
                base_log[i] = np.nan
                continue
            pos = idx_map[t0]
            if pos - PAST_DAYS + 1 < 0 or pos + 1 + horizon > len(df):
                base_log[i] = np.nan
                continue

            p_flow = flow_arr[pos - PAST_DAYS + 1 : pos + 1]
            p_has = np.isfinite(p_flow).astype(np.float64)
            p_log_flow = np.where(
                np.isfinite(p_flow),
                to_log_norm(np.nan_to_num(p_flow, nan=0.0), q_mean, eps=LOG_NORM_EPS),
                0.0,
            )
            past_x[i] = np.concatenate(
                [past_dyn_arr[pos - PAST_DAYS + 1 : pos + 1], p_log_flow[:, None], p_has[:, None]],
                axis=1,
            ).astype(np.float32)

            obs_t0 = p_log_flow[-1] if p_has[-1] > 0.5 else log_p50[i, 0]
            obs_grid = np.full((horizon, 1), obs_t0, dtype=np.float64)
            delta_grid = (log_p50[i] - obs_t0)[:, None]

            gr_i = np.where(np.isfinite(log_gr6j_p50[i]), log_gr6j_p50[i], obs_t0)
            gr_delta_grid = (gr_i - obs_t0)[:, None]
            gr_res_grid = np.full((horizon, 1), obs_t0 - gr_i[0], dtype=np.float64)
            ts_minus_gr_grid = (log_p50[i] - gr_i)[:, None]

            fut_x[i] = np.concatenate(
                [
                    log_p10[i, :, None],
                    log_p50[i, :, None],
                    log_p90[i, :, None],
                    log_spread[i, :, None],
                    obs_grid,
                    delta_grid,
                    gr_i[:, None],
                    gr_delta_grid,
                    gr_res_grid,
                    ts_minus_gr_grid,
                    fut_dyn_arr[pos + 1 : pos + 1 + horizon],
                    static_grid,
                    lead_frac,
                ],
                axis=1,
            ).astype(np.float32)

        past_list.append(past_x)
        fut_list.append(fut_x)
        base_list.append(base_log)
        qm_list.append(np.full(n, q_mean, dtype=np.float64))
        if include_y:
            y_obs = _extract_obs_windows(df, issue_dates, horizon)
            y_log = np.where(
                np.isfinite(y_obs),
                to_log_norm(np.nan_to_num(y_obs, nan=0.0), q_mean, eps=LOG_NORM_EPS),
                np.nan,
            )
            y_list.append(y_log.astype(np.float32))

    out = {
        "past_x": np.concatenate(past_list, axis=0),
        "fut_x": np.concatenate(fut_list, axis=0),
        "base_log_p50": np.concatenate(base_list, axis=0),
        "q_mean": np.concatenate(qm_list, axis=0),
    }
    if include_y:
        out["y_true_log"] = np.concatenate(y_list, axis=0)
    return out


def _save_pred_cache(
    path: Path,
    preds: dict[str, np.ndarray],
    sids: list[str],
    n_per_station: int,
) -> None:
    n_sids = len(sids)
    horizon = preds["p50"].shape[1]
    np.savez_compressed(
        path,
        sids=np.asarray(sids),
        p10=preds["p10"].reshape(n_sids, n_per_station, horizon),
        p50=preds["p50"].reshape(n_sids, n_per_station, horizon),
        p90=preds["p90"].reshape(n_sids, n_per_station, horizon),
    )


def _load_or_run_gr6j_station(
    args: tuple[str, dict[str, Any], list[date], list[date], list[date], int],
) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    sid, meta, train_issues_ts, val_issues, test_issues, horizon = args
    cache_specs = [
        ("train28_observed", train_issues_ts, "observed"),
        ("val_observed", val_issues, "observed"),
        ("test_nwp", test_issues, "nwp"),
        ("test_observed", test_issues, "observed"),
    ]
    out_maps: dict[str, dict[str, np.ndarray]] = {}
    missing = [spec for spec in cache_specs if not (CACHE_DIR / f"mb_gr6j_preds_{sid}_{spec[0]}.npz").is_file()]
    if missing:
        df = dataset.load_station_data(sid)
        pdict = baselines.calibrate_gr6j_train(
            df,
            meta,
            warmup_start=protocol.WARMUP_START,
            train_start=protocol.TRAIN_START,
            train_end=protocol.TRAIN_END,
            maxiter=40,
            use_cache=True,
        )
        CACHE_DIR.mkdir(exist_ok=True)
        for name, issues, wmode in missing:
            res = baselines.forecast_gr6j(df, meta, pdict, issues, horizon, weather_mode=wmode, assimilate=False)
            np.savez_compressed(CACHE_DIR / f"mb_gr6j_preds_{sid}_{name}.npz", p50=res["p50"])
    for name, _, _ in cache_specs:
        d = np.load(CACHE_DIR / f"mb_gr6j_preds_{sid}_{name}.npz")
        p50 = d["p50"]
        out_maps[name] = {"p10": p50, "p50": p50, "p90": p50}
    return (
        sid,
        out_maps["train28_observed"],
        out_maps["val_observed"],
        out_maps["test_nwp"],
        out_maps["test_observed"],
    )


def _aggregate(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        out[f"{k}_median"] = round(float(np.median(vals)), 4) if vals else float("nan")
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Running Experiment 1 (GR6J fusion into TimestralSeqAdapter) on device={device}")

    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    train_issues_ts = protocol.issue_dates("2015-01-01", protocol.TRAIN_END, step_days=28)
    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()

    print("Loading cached GR6J parameters and generating open loop forecasts (parallel, cached)...", flush=True)
    gr6j_train: dict[str, dict[str, np.ndarray]] = {}
    gr6j_val: dict[str, dict[str, np.ndarray]] = {}
    gr6j_test_nwp: dict[str, dict[str, np.ndarray]] = {}
    gr6j_test_obs: dict[str, dict[str, np.ndarray]] = {}
    jobs = [(sid, metas[sid], train_issues_ts, val_issues, test_issues, protocol.HORIZON) for sid in sids]
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_load_or_run_gr6j_station, job) for job in jobs]
        done = 0
        for fut in as_completed(futs):
            sid, g_tr, g_va, g_tn, g_to = fut.result()
            gr6j_train[sid] = g_tr
            gr6j_val[sid] = g_va
            gr6j_test_nwp[sid] = g_tn
            gr6j_test_obs[sid] = g_to
            done += 1
            if done % 5 == 0 or done == len(sids):
                print(f"  GR6J cached/ready: {done}/{len(sids)} stations ({time.perf_counter() - t0:.1f}s)", flush=True)
    print(f"  GR6J forecasts ready for {len(sids)} stations in {time.perf_counter() - t0:.1f}s.", flush=True)

    print("Building fused sequence datasets (train28 + 4 GR6J channels)...")
    tr_data = _build_fusion_dataset(
        frames, metas, gr6j_train, sids, train_issues_ts, split_name="train28", weather_mode="observed", include_y=True
    )
    va_data = _build_fusion_dataset(
        frames, metas, gr6j_val, sids, val_issues, split_name="val", weather_mode="observed", include_y=True
    )
    te_nwp = _build_fusion_dataset(
        frames, metas, gr6j_test_nwp, sids, test_issues, split_name="test", weather_mode="nwp", include_y=False
    )
    te_obs = _build_fusion_dataset(
        frames, metas, gr6j_test_obs, sids, test_issues, split_name="test", weather_mode="observed", include_y=False
    )

    n_val = len(val_issues)
    n_test = len(test_issues)
    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]

    variants = (
        ("timestral_28m_seq_gr6j_no_noise", False),
        ("timestral_28m_seq_gr6j_nwp_noise", True),
    )
    rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}
    CACHE_DIR.mkdir(exist_ok=True)

    for variant, use_noise in variants:
        print(f"[Training] {variant} (nwp_noise={use_noise})...")
        adapter = TimestralSeqAdapter(past_hidden=64, seq_hidden=96, num_layers=2, dropout=0.15)
        hist = adapter.fit(
            tr_data,
            va_data,
            nwp_noise=use_noise,
            weather_fut_idx=WEATHER_FUT_IDX,
            precip_fut_idx=PRECIP_FUT_IDX,
            temp_fut_idx=TEMP_FUT_IDX,
            jitter_prob=0.25,
            epochs=45,
            batch_size=128,
            lr=1e-3,
            device=device,
            seed=42,
        )
        histories[variant] = hist
        print(
            f"  {variant}: best_epoch={hist['best_epoch']} "
            f"best_val_loss={hist['best_val_loss']:.5f} cov={hist['val_coverage_after']:.3f}"
        )

        va_preds = adapter.predict(va_data, device=device)
        _save_pred_cache(CACHE_DIR / f"exp1_{variant}_val.npz", va_preds, sids, n_val)

        for mode, te_data in (("nwp", te_nwp), ("observed", te_obs)):
            preds = adapter.predict(te_data, device=device)
            _save_pred_cache(CACHE_DIR / f"exp1_{variant}_test_{mode}.npz", preds, sids, n_test)
            for idx, sid in enumerate(sids):
                sl = slice(idx * n_test, (idx + 1) * n_test)
                y_true = _extract_obs_windows(frames[sid], test_issues, protocol.HORIZON)
                sc = metrics.evaluate_forecasts(
                    y_true,
                    preds["p10"][sl],
                    preds["p50"][sl],
                    preds["p90"][sl],
                    q20=float(metas[sid]["q20_train"]),
                    q90=float(metas[sid]["q90_train"]),
                )
                rows.append({
                    "weather_mode": mode,
                    "model": variant,
                    "station_id": sid,
                    "regime": metas[sid]["regime"],
                    **sc,
                })

    base_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")
    seq_json = json.loads((RESULTS_DIR / "timestral_seq_adapter.json").read_text(encoding="utf-8"))
    regimes = sorted({m["regime"] for m in manifest})

    overall: dict[str, dict[str, Any]] = {"nwp": {}, "observed": {}}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {"nwp": {}, "observed": {}}
    for mode in ("nwp", "observed"):
        for variant, _ in variants:
            subset = [r for r in rows if r["weather_mode"] == mode and r["model"] == variant]
            overall[mode][variant] = _aggregate(subset, metric_keys)
        for regime in regimes:
            by_regime[mode][regime] = {}
            for variant, _ in variants:
                subset = [
                    r for r in rows
                    if r["weather_mode"] == mode and r["model"] == variant and r["regime"] == regime
                ]
                by_regime[mode][regime][variant] = _aggregate(subset, metric_keys)

    nwp_base = base_csv[base_csv["weather_mode"] == "nwp"]
    piv_base = nwp_base.pivot(index="station_id", columns="model", values="kge")
    seq_no_noise_map = {
        r["station_id"]: r["kge"]
        for r in seq_json["per_station"]
        if r["weather_mode"] == "nwp" and r["model"] == "timestral_28m_seq_no_noise"
    }
    seq_noise_map = {
        r["station_id"]: r["kge"]
        for r in seq_json["per_station"]
        if r["weather_mode"] == "nwp" and r["model"] == "timestral_28m_seq_nwp_noise"
    }

    wins: dict[str, dict[str, dict[str, int]]] = {}
    for variant, _ in variants:
        v_map = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp" and r["model"] == variant}
        wins[variant] = {}
        for ref in (
            "timestral_28m_zs",
            "timestral_28m_adapted",
            "regional_lstm",
            "hybrid_gr6j_residual",
            "gr6j_cemaneige",
            "gr6j_assimilated",
        ):
            if ref not in piv_base.columns:
                continue
            vw = sum(
                1 for sid in sids
                if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] > piv_base.loc[sid, ref]
            )
            rw = sum(
                1 for sid in sids
                if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] <= piv_base.loc[sid, ref]
            )
            wins[variant][ref] = {"variant_wins": vw, "ref_wins": rw}
        for ref_name, ref_map in (
            ("timestral_28m_seq_no_noise", seq_no_noise_map),
            ("timestral_28m_seq_nwp_noise", seq_noise_map),
        ):
            vw = sum(
                1 for sid in sids
                if np.isfinite(v_map[sid]) and np.isfinite(ref_map[sid]) and v_map[sid] > ref_map[sid]
            )
            rw = sum(
                1 for sid in sids
                if np.isfinite(v_map[sid]) and np.isfinite(ref_map[sid]) and v_map[sid] <= ref_map[sid]
            )
            wins[variant][ref_name] = {"variant_wins": vw, "ref_wins": rw}

    out = {
        "experiment": "exp1_gr6j_fusion",
        "stations": len(sids),
        "train_windows_per_station": len(train_issues_ts),
        "val_issue_dates": n_val,
        "test_issue_dates": n_test,
        "extra_features": [
            "log_gr6j_p50",
            "log_gr6j_delta_t0",
            "log_gr6j_res_t0",
            "log_ts_minus_gr6j",
        ],
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "training": histories,
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "exp1_gr6j_fusion.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Experiment 1: Archived NWP Median Comparison (30 stations) ===")
    models_show = [
        ("timestral_28m_seq_no_noise", seq_json["overall"]["nwp"]["timestral_28m_seq_no_noise"]),
        ("timestral_28m_seq_nwp_noise", seq_json["overall"]["nwp"]["timestral_28m_seq_nwp_noise"]),
        ("timestral_28m_seq_gr6j_no_noise", overall["nwp"]["timestral_28m_seq_gr6j_no_noise"]),
        ("timestral_28m_seq_gr6j_nwp_noise", overall["nwp"]["timestral_28m_seq_gr6j_nwp_noise"]),
        ("regional_lstm", base_summary["overall"]["nwp"]["regional_lstm"]),
        ("hybrid_gr6j_residual", base_summary["overall"]["nwp"]["hybrid_gr6j_residual"]),
    ]
    print(f"{'Model':<34} {'KGE':>6} {'NSE':>6} {'logNSE':>7} {'MAE':>6} {'CRPS':>6} {'Cov80':>6} {'PeakD':>6} {'LowKGE':>7} {'HighKGE':>8}")
    for name, m in models_show:
        print(
            f"{name:<34} {m['kge_median']:>6.3f} {m['nse_median']:>6.3f} {m['log_nse_median']:>7.3f} "
            f"{m['mae_median']:>6.3f} {m['crps_median']:>6.3f} {m['coverage_80_median']:>6.2f} "
            f"{m['peak_timing_mae_days_median']:>6.2f} {m['low_kge_median']:>7.3f} {m['high_kge_median']:>8.3f}"
        )

    print("\n=== Observed Weather Median KGE ===")
    for name, m in [
        ("timestral_28m_seq_no_noise", seq_json["overall"]["observed"]["timestral_28m_seq_no_noise"]),
        ("timestral_28m_seq_gr6j_no_noise", overall["observed"]["timestral_28m_seq_gr6j_no_noise"]),
        ("timestral_28m_seq_gr6j_nwp_noise", overall["observed"]["timestral_28m_seq_gr6j_nwp_noise"]),
        ("regional_lstm", base_summary["overall"]["observed"]["regional_lstm"]),
    ]:
        print(f"  {name:<34} KGE={m['kge_median']:.3f}  CRPS={m['crps_median']:.3f}  LowKGE={m['low_kge_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        s0 = seq_json["by_regime"]["nwp"][regime]["timestral_28m_seq_no_noise"]["kge_median"]
        f0 = by_regime["nwp"][regime]["timestral_28m_seq_gr6j_no_noise"]["kge_median"]
        f1 = by_regime["nwp"][regime]["timestral_28m_seq_gr6j_nwp_noise"]["kge_median"]
        lstm_v = base_summary["by_regime"]["nwp"][regime]["regional_lstm"]["kge_median"]
        print(
            f"  {regime:<18} seq={s0:.3f} gr6j_seq={f0:.3f} gr6j_seq_noise={f1:.3f} lstm={lstm_v:.3f}"
        )

    print("\n=== Head to Head Wins (Archived NWP KGE) ===")
    for variant, refs in wins.items():
        print(f"  {variant}: {refs}")
    print(f"\nSaved to {out_path} in {out['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
