"""Run the preregistered 30 basin CAMELS-FR benchmark across all 6 models.

Usage:
  .venv/bin/python -m benchmark.multi_basin.run_benchmark
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from benchmark.multi_basin import baselines, dataset, metrics, protocol
from model.hydro import (
    DYNAMIC_COLS,
    HybridResidualForecaster,
    RegionalLSTMForecaster,
    TimestralHydroAdapter,
    build_dynamic_features,
    build_tabular_samples,
    build_timestral_adapter_samples,
    extract_static_vector,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")

# Non-upstream dynamic columns used as future covariates in tabular models.
FUT_DYN_COLS = [c for c in DYNAMIC_COLS if c not in ("upstream_flow_norm", "has_upstream")]


def _calibrate_worker(args: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    sid, meta = args
    df = dataset.load_station_data(sid)
    params = baselines.calibrate_gr6j_train(
        df,
        meta,
        warmup_start=protocol.WARMUP_START,
        train_start=protocol.TRAIN_START,
        train_end=protocol.TRAIN_END,
        maxiter=40,
        use_cache=True,
    )
    return sid, params


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def _export_backtest_hydrographs(
    frames: dict[str, pd.DataFrame],
    test_issues: list[date],
    nwp_model_maps: dict[str, dict[str, dict[str, np.ndarray]]],
    out_path: Path,
    *,
    start_date: date = date(2024, 6, 1),
    horizon: int = 14,
) -> int:
    """Export wide gzipped daily NWP backtest hydrographs for all stations."""
    keep_idx = [i for i, d in enumerate(test_issues) if d >= start_date]
    rows: list[dict[str, Any]] = []
    for sid in sorted(frames):
        y_obs = _extract_obs_windows(frames[sid], test_issues, horizon)
        for i in keep_idx:
            issued = test_issues[i]
            fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
            for h in range(horizon):
                obs_val = y_obs[i, h]
                row: dict[str, Any] = {
                    "station_id": sid,
                    "issued_at": issued.isoformat(),
                    "target_date": fut_idx[h].date().isoformat(),
                    "observed": round(float(obs_val), 3) if np.isfinite(obs_val) else np.nan,
                    "gr6j_cemaneige_p50": round(float(nwp_model_maps["gr6j_cemaneige"][sid]["p50"][i, h]), 3),
                    "gr6j_assimilated_p50": round(float(nwp_model_maps["gr6j_assimilated"][sid]["p50"][i, h]), 3),
                }
                for m in (
                    "timestral_28m_zs",
                    "timestral_28m_adapted",
                    "regional_lstm",
                    "hybrid_gr6j_residual",
                ):
                    pred = nwp_model_maps[m][sid]
                    row[f"{m}_p10"] = round(float(pred["p10"][i, h]), 3)
                    row[f"{m}_p50"] = round(float(pred["p50"][i, h]), 3)
                    row[f"{m}_p90"] = round(float(pred["p90"][i, h]), 3)
                rows.append(row)
    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, compression="gzip")
    return len(out_df)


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


def _extract_tabular_inputs(
    df: pd.DataFrame,
    meta: dict[str, Any],
    base_pred: dict[str, np.ndarray],
    issue_dates: list[date],
    horizon: int,
    *,
    weather_mode: str,
    include_y: bool,
) -> dict[str, np.ndarray]:
    dyn_df = _build_dyn_frame(df, meta, weather_mode=weather_mode)
    dyn_arr = dyn_df[FUT_DYN_COLS].to_numpy(dtype=np.float64)
    idx_map = {ts: i for i, ts in enumerate(df.index)}
    n = len(issue_dates)
    d = len(FUT_DYN_COLS)

    base_at_t0 = np.full(n, np.nan, dtype=np.float64)
    obs_at_t0 = np.full(n, np.nan, dtype=np.float64)
    past7_res = np.zeros(n, dtype=np.float64)
    upstream_t0 = np.zeros(n, dtype=np.float64)
    future_dyn = np.full((n, horizon, d), np.nan, dtype=np.float64)

    flow_s = df["flow_m3s"]
    up_s = df["upstream_flow_m3s"] if "upstream_flow_m3s" in df.columns else pd.Series(np.nan, index=df.index)
    p50 = base_pred["p50"]

    for i, issued in enumerate(issue_dates):
        t0 = pd.Timestamp(issued)
        if t0 not in idx_map:
            continue
        pos = idx_map[t0]
        obs_val = float(flow_s.iloc[pos]) if np.isfinite(flow_s.iloc[pos]) else float("nan")
        obs_at_t0[i] = obs_val
        base_at_t0[i] = float(p50[i, 0]) if np.isfinite(p50[i, 0]) else obs_val
        if np.isfinite(obs_val) and np.isfinite(base_at_t0[i]):
            q_m = max(float(meta["q_mean_train"]), 1e-4)
            past7_res[i] = np.log(max(obs_val, 0.0) / q_m + 0.01) - np.log(max(base_at_t0[i], 0.0) / q_m + 0.01)
        up_val = float(up_s.iloc[pos]) if np.isfinite(up_s.iloc[pos]) else 0.0
        upstream_t0[i] = np.log1p(max(up_val, 0.0))
        if pos + 1 + horizon <= len(dyn_arr):
            future_dyn[i] = dyn_arr[pos + 1 : pos + 1 + horizon]

    static_vec = extract_static_vector(meta)
    y_true = _extract_obs_windows(df, issue_dates, horizon) if include_y else None
    return {
        "base_at_t0": base_at_t0,
        "obs_at_t0": obs_at_t0,
        "past7_residual": past7_res,
        "future_dyn": future_dyn,
        "upstream_at_t0": upstream_t0,
        "static_vec": static_vec,
        "q_mean": float(meta["q_mean_train"]),
        "y_true": y_true,
    }


def _concat_sample_dicts(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(items[0].keys())
    return {k: np.concatenate([item[k] for item in items], axis=0) for k in keys}


def _load_or_run_timestral(
    sid: str,
    df: pd.DataFrame,
    split_name: str,
    issue_dates: list[date],
    weather_mode: str,
    device: str,
) -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(exist_ok=True)
    cache_path = CACHE_DIR / f"mb_ts28_{sid}_{split_name}_{weather_mode}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        if data["p50"].shape == (len(issue_dates), protocol.HORIZON):
            return {k: data[k] for k in ("p10", "p50", "p90")}
    try:
        preds = baselines.forecast_timestral_zeroshot(
            df,
            issue_dates,
            protocol.HORIZON,
            weather_mode=weather_mode,
            context_days=1024,
            batch_size=32,
            device=device,
        )
    except Exception:
        preds = baselines.forecast_timestral_zeroshot(
            df,
            issue_dates,
            protocol.HORIZON,
            weather_mode=weather_mode,
            context_days=1024,
            batch_size=16,
            device="cpu",
        )
    np.savez_compressed(cache_path, **preds)
    return preds


def _aggregate(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        if vals:
            out[f"{k}_median"] = round(float(np.median(vals)), 4)
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        else:
            out[f"{k}_median"] = None
            out[f"{k}_mean"] = None
    return out


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# 30 Basin CAMELS-FR Benchmark Report",
        "",
        "Preregistered evaluation on 30 stratified French gauging stations across 5 regimes:",
        "`alpine_snow`, `karst_groundwater`, `mediterranean_dry`, `large_mainstem`, and `oceanic_pluvial` (6 stations each).",
        "",
        f"* Train period: `{protocol.TRAIN_START}` to `{protocol.TRAIN_END}` (warmup from `{protocol.WARMUP_START}`)",
        f"* Validation and conformal calibration period: `{protocol.VAL_START}` to `{protocol.VAL_END}`",
        f"* Held out test period: `{protocol.TEST_START}` to `{protocol.TEST_END}` (non overlapping {protocol.HORIZON} day windows)",
        "* Weather inputs on held out test: **archived operational OpenMeteo NWP forecasts** (primary operational comparison) and **observed oracle weather** (diagnostic).",
        "",
        "## Primary Comparison: Archived NWP Forecasts (Median across 30 stations)",
        "",
        "| Model | KGE ↑ | NSE ↑ | log NSE ↑ | MAE ↓ | CRPS ↓ | 80% Cov (target 0.80) | Peak Timing MAE (d) ↓ | Low KGE ↑ | High KGE ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(val: float | None, digits: int = 3) -> str:
        return "n/a" if val is None else f"{val:.{digits}f}"

    for mode, title in (("nwp", "Archived NWP"), ("observed", "Observed Oracle Weather (Diagnostic)")):
        if mode == "observed":
            lines.extend([
                "",
                f"## {title} (Median across 30 stations)",
                "",
                "| Model | KGE ↑ | NSE ↑ | log NSE ↑ | MAE ↓ | CRPS ↓ | 80% Cov | Peak Timing MAE (d) ↓ | Low KGE ↑ | High KGE ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
        for model_name in summary["models"]:
            m = summary["overall"][mode][model_name]
            lines.append(
                f"| `{model_name}` | {_fmt(m['kge_median'])} | {_fmt(m['nse_median'])} | "
                f"{_fmt(m['log_nse_median'])} | {_fmt(m['mae_median'])} | {_fmt(m['crps_median'])} | "
                f"{_fmt(m['coverage_80_median'], 2)} | {_fmt(m['peak_timing_mae_days_median'], 2)} | "
                f"{_fmt(m['low_kge_median'])} | {_fmt(m['high_kge_median'])} |"
            )

    lines.extend([
        "",
        "## Per Regime Median KGE (Archived NWP)",
        "",
        "| Regime | " + " | ".join(f"`{m}`" for m in summary["models"]) + " | Winner |",
        "|---|" + "---:|" * len(summary["models"]) + "---|",
    ])
    for regime, regime_map in summary["by_regime"]["nwp"].items():
        vals = {m: regime_map[m]["kge_median"] for m in summary["models"]}
        winner = max((m for m, v in vals.items() if v is not None), key=lambda m: vals[m])
        row = " | ".join(_fmt(vals[m]) for m in summary["models"])
        lines.append(f"| `{regime}` | {row} | `{winner}` |")

    lines.extend([
        "",
        "## Where GR6J Still Wins (Archived NWP KGE)",
        "",
    ])
    gr6j_wins = summary["gr6j_wins_nwp"]
    for challenger, info in gr6j_wins.items():
        lines.append(
            f"* **`{challenger}` vs `gr6j_cemaneige`**: `{challenger}` wins {info['challenger_wins']}/30 basins, "
            f"`gr6j_cemaneige` wins {info['gr6j_wins']}/30 basins."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    t_start = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Running 30 basin benchmark using device={device}")

    manifest = dataset.load_manifest()
    metas = {m["station_id"]: m for m in manifest}
    frames = {m["station_id"]: dataset.load_station_data(m["station_id"]) for m in manifest}
    sids = [m["station_id"] for m in manifest]

    train_issues_gr6j = protocol.issue_dates("2012-06-01", protocol.TRAIN_END, step_days=21)
    train_issues_ts = protocol.issue_dates("2015-01-01", protocol.TRAIN_END, step_days=28)
    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    print(
        f"Windows per station: train_gr6j={len(train_issues_gr6j)}, train_ts={len(train_issues_ts)}, "
        f"val={len(val_issues)}, test={len(test_issues)}"
    )

    # Step A: GR6J calibration and predictions (differential_evolution already uses workers=-1)
    print("[Step A] Calibrating GR6J+CemaNeige (2012 to 2019, cached)...", flush=True)
    gr6j_params: dict[str, dict[str, Any]] = {}
    for idx, sid in enumerate(sids, 1):
        t0 = time.perf_counter()
        _, pdict = _calibrate_worker((sid, metas[sid]))
        gr6j_params[sid] = pdict
        print(f"  [{idx}/{len(sids)}] {sid} calib_kge={pdict['calib_kge']:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)
    print("  GR6J calibration done for 30/30 stations.", flush=True)

    gr6j_train: dict[str, dict[str, np.ndarray]] = {}
    gr6j_val: dict[str, dict[str, np.ndarray]] = {}
    gr6j_test_nwp: dict[str, dict[str, np.ndarray]] = {}
    gr6j_test_obs: dict[str, dict[str, np.ndarray]] = {}
    gr6j_assim_test_nwp: dict[str, dict[str, np.ndarray]] = {}
    gr6j_assim_test_obs: dict[str, dict[str, np.ndarray]] = {}
    for sid in sids:
        df, meta, pd_ = frames[sid], metas[sid], gr6j_params[sid]
        gr6j_train[sid] = baselines.forecast_gr6j(df, meta, pd_, train_issues_gr6j, protocol.HORIZON, weather_mode="observed", assimilate=False)
        gr6j_val[sid] = baselines.forecast_gr6j(df, meta, pd_, val_issues, protocol.HORIZON, weather_mode="observed", assimilate=False)
        gr6j_test_nwp[sid] = baselines.forecast_gr6j(df, meta, pd_, test_issues, protocol.HORIZON, weather_mode="nwp", assimilate=False)
        gr6j_test_obs[sid] = baselines.forecast_gr6j(df, meta, pd_, test_issues, protocol.HORIZON, weather_mode="observed", assimilate=False)
        gr6j_assim_test_nwp[sid] = baselines.forecast_gr6j(df, meta, pd_, test_issues, protocol.HORIZON, weather_mode="nwp", assimilate=True)
        gr6j_assim_test_obs[sid] = baselines.forecast_gr6j(df, meta, pd_, test_issues, protocol.HORIZON, weather_mode="observed", assimilate=True)
    print("  GR6J open loop and assimilated forecasts complete.")

    # Step B: Zero shot Timestral-28M
    print("[Step B] Running pinned Timestral-28M zero shot (cached)...")
    ts_train: dict[str, dict[str, np.ndarray]] = {}
    ts_val: dict[str, dict[str, np.ndarray]] = {}
    ts_test_nwp: dict[str, dict[str, np.ndarray]] = {}
    ts_test_obs: dict[str, dict[str, np.ndarray]] = {}
    for idx, sid in enumerate(sids, 1):
        df = frames[sid]
        ts_train[sid] = _load_or_run_timestral(sid, df, "train28", train_issues_ts, "observed", device)
        ts_val[sid] = _load_or_run_timestral(sid, df, "val", val_issues, "observed", device)
        ts_test_nwp[sid] = _load_or_run_timestral(sid, df, "test", test_issues, "nwp", device)
        ts_test_obs[sid] = _load_or_run_timestral(sid, df, "test", test_issues, "observed", device)
        if idx % 5 == 0 or idx == len(sids):
            print(f"  Timestral-28M: {idx}/{len(sids)} stations")

    # Step C: Regional Probabilistic LSTM
    print("[Step C] Training RegionalLSTMForecaster jointly across 30 basins...")
    lstm = RegionalLSTMForecaster(hidden_size=128, num_layers=2, dropout=0.15, seq_len=180, horizon=protocol.HORIZON)
    lstm_hist = lstm.fit(
        frames,
        metas,
        train_start=protocol.TRAIN_START,
        train_end=protocol.TRAIN_END,
        val_start=protocol.VAL_START,
        val_end=protocol.VAL_END,
        seq_len=180,
        horizon=protocol.HORIZON,
        stride_days=5,
        epochs=20,
        batch_size=256,
        lr=1.5e-3,
        device=device,
        seed=42,
    )
    print(f"  LSTM trained: {lstm_hist}")
    lstm_test_nwp = {
        sid: lstm.predict(frames[sid], metas[sid], test_issues, horizon=protocol.HORIZON, weather_mode="nwp", device=device)
        for sid in sids
    }
    lstm_test_obs = {
        sid: lstm.predict(frames[sid], metas[sid], test_issues, horizon=protocol.HORIZON, weather_mode="observed", device=device)
        for sid in sids
    }

    # Step D: Hybrid GR6J Residual Model
    print("[Step D] Training HybridResidualForecaster on GR6J + hydrological features...")
    hyb_train_list, hyb_val_list = [], []
    for sid in sids:
        df, meta = frames[sid], metas[sid]
        ti = _extract_tabular_inputs(df, meta, gr6j_train[sid], train_issues_gr6j, protocol.HORIZON, weather_mode="observed", include_y=True)
        hyb_train_list.append(build_tabular_samples(
            gr6j_train[sid]["p50"], ti["base_at_t0"], ti["obs_at_t0"], ti["past7_residual"],
            ti["future_dyn"], ti["upstream_at_t0"], ti["static_vec"], ti["q_mean"], ti["y_true"]
        ))
        vi = _extract_tabular_inputs(df, meta, gr6j_val[sid], val_issues, protocol.HORIZON, weather_mode="observed", include_y=True)
        hyb_val_list.append(build_tabular_samples(
            gr6j_val[sid]["p50"], vi["base_at_t0"], vi["obs_at_t0"], vi["past7_residual"],
            vi["future_dyn"], vi["upstream_at_t0"], vi["static_vec"], vi["q_mean"], vi["y_true"]
        ))
    hybrid = HybridResidualForecaster()
    hyb_hist = hybrid.fit(_concat_sample_dicts(hyb_train_list), _concat_sample_dicts(hyb_val_list), epochs=35, batch_size=512, device=device, seed=42)
    print(f"  Hybrid trained: {hyb_hist}")

    hyb_test_nwp: dict[str, dict[str, np.ndarray]] = {}
    hyb_test_obs: dict[str, dict[str, np.ndarray]] = {}
    for sid in sids:
        df, meta = frames[sid], metas[sid]
        ni = _extract_tabular_inputs(df, meta, gr6j_test_nwp[sid], test_issues, protocol.HORIZON, weather_mode="nwp", include_y=False)
        hyb_test_nwp[sid] = hybrid.predict(build_tabular_samples(
            gr6j_test_nwp[sid]["p50"], ni["base_at_t0"], ni["obs_at_t0"], ni["past7_residual"],
            ni["future_dyn"], ni["upstream_at_t0"], ni["static_vec"], ni["q_mean"]
        ), horizon=protocol.HORIZON, device=device)
        oi = _extract_tabular_inputs(df, meta, gr6j_test_obs[sid], test_issues, protocol.HORIZON, weather_mode="observed", include_y=False)
        hyb_test_obs[sid] = hybrid.predict(build_tabular_samples(
            gr6j_test_obs[sid]["p50"], oi["base_at_t0"], oi["obs_at_t0"], oi["past7_residual"],
            oi["future_dyn"], oi["upstream_at_t0"], oi["static_vec"], oi["q_mean"]
        ), horizon=protocol.HORIZON, device=device)

    # Step E: Domain adapted Timestral-28M Adapter
    print("[Step E] Training TimestralHydroAdapter on frozen Timestral-28M outputs...")
    adp_train_list, adp_val_list = [], []
    for sid in sids:
        df, meta = frames[sid], metas[sid]
        ti = _extract_tabular_inputs(df, meta, ts_train[sid], train_issues_ts, protocol.HORIZON, weather_mode="observed", include_y=True)
        adp_train_list.append(build_timestral_adapter_samples(
            ts_train[sid]["p10"], ts_train[sid]["p50"], ts_train[sid]["p90"], ti["obs_at_t0"],
            ti["future_dyn"], ti["upstream_at_t0"], ti["static_vec"], ti["q_mean"], ti["y_true"]
        ))
        vi = _extract_tabular_inputs(df, meta, ts_val[sid], val_issues, protocol.HORIZON, weather_mode="observed", include_y=True)
        adp_val_list.append(build_timestral_adapter_samples(
            ts_val[sid]["p10"], ts_val[sid]["p50"], ts_val[sid]["p90"], vi["obs_at_t0"],
            vi["future_dyn"], vi["upstream_at_t0"], vi["static_vec"], vi["q_mean"], vi["y_true"]
        ))
    ts_adapter = TimestralHydroAdapter()
    adp_hist = ts_adapter.fit(_concat_sample_dicts(adp_train_list), _concat_sample_dicts(adp_val_list), epochs=35, batch_size=512, device=device, seed=42)
    print(f"  Timestral adapter trained: {adp_hist}")

    tsa_test_nwp: dict[str, dict[str, np.ndarray]] = {}
    tsa_test_obs: dict[str, dict[str, np.ndarray]] = {}
    for sid in sids:
        df, meta = frames[sid], metas[sid]
        ni = _extract_tabular_inputs(df, meta, ts_test_nwp[sid], test_issues, protocol.HORIZON, weather_mode="nwp", include_y=False)
        tsa_test_nwp[sid] = ts_adapter.predict(build_timestral_adapter_samples(
            ts_test_nwp[sid]["p10"], ts_test_nwp[sid]["p50"], ts_test_nwp[sid]["p90"], ni["obs_at_t0"],
            ni["future_dyn"], ni["upstream_at_t0"], ni["static_vec"], ni["q_mean"]
        ), horizon=protocol.HORIZON, device=device)
        oi = _extract_tabular_inputs(df, meta, ts_test_obs[sid], test_issues, protocol.HORIZON, weather_mode="observed", include_y=False)
        tsa_test_obs[sid] = ts_adapter.predict(build_timestral_adapter_samples(
            ts_test_obs[sid]["p10"], ts_test_obs[sid]["p50"], ts_test_obs[sid]["p90"], oi["obs_at_t0"],
            oi["future_dyn"], oi["upstream_at_t0"], oi["static_vec"], oi["q_mean"]
        ), horizon=protocol.HORIZON, device=device)

    # Step F: Unified evaluation
    print("[Step F] Evaluating all 6 models across 30 stations...")
    model_maps = {
        "nwp": {
            "gr6j_cemaneige": gr6j_test_nwp,
            "gr6j_assimilated": gr6j_assim_test_nwp,
            "timestral_28m_zs": ts_test_nwp,
            "timestral_28m_adapted": tsa_test_nwp,
            "regional_lstm": lstm_test_nwp,
            "hybrid_gr6j_residual": hyb_test_nwp,
        },
        "observed": {
            "gr6j_cemaneige": gr6j_test_obs,
            "gr6j_assimilated": gr6j_assim_test_obs,
            "timestral_28m_zs": ts_test_obs,
            "timestral_28m_adapted": tsa_test_obs,
            "regional_lstm": lstm_test_obs,
            "hybrid_gr6j_residual": hyb_test_obs,
        },
    }
    model_names = list(model_maps["nwp"].keys())
    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]
    rows: list[dict[str, Any]] = []
    for mode in ("nwp", "observed"):
        for model_name in model_names:
            preds_by_sid = model_maps[mode][model_name]
            for sid in sids:
                y_true = _extract_obs_windows(frames[sid], test_issues, protocol.HORIZON)
                pred = preds_by_sid[sid]
                sc = metrics.evaluate_forecasts(
                    y_true,
                    pred["p10"],
                    pred["p50"],
                    pred["p90"],
                    q20=float(metas[sid]["q20_train"]),
                    q90=float(metas[sid]["q90_train"]),
                )
                rows.append({
                    "weather_mode": mode,
                    "model": model_name,
                    "station_id": sid,
                    "regime": metas[sid]["regime"],
                    **sc,
                })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "per_station.csv", index=False)
    hydro_path = RESULTS_DIR / "backtest_hydrographs.csv.gz"
    n_hydro = _export_backtest_hydrographs(
        frames,
        test_issues,
        model_maps["nwp"],
        hydro_path,
        start_date=date(2024, 6, 1),
        horizon=protocol.HORIZON,
    )
    print(f"Exported {n_hydro} backtest hydrograph rows to {hydro_path} ({hydro_path.stat().st_size / 1024:.1f} KB).")

    overall: dict[str, dict[str, Any]] = {}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in ("nwp", "observed"):
        overall[mode] = {}
        by_regime[mode] = {}
        for model_name in model_names:
            subset = [r for r in rows if r["weather_mode"] == mode and r["model"] == model_name]
            overall[mode][model_name] = _aggregate(subset, metric_keys)
        for regime in sorted({m["regime"] for m in manifest}):
            by_regime[mode][regime] = {}
            for model_name in model_names:
                subset = [
                    r for r in rows
                    if r["weather_mode"] == mode and r["model"] == model_name and r["regime"] == regime
                ]
                by_regime[mode][regime][model_name] = _aggregate(subset, metric_keys)

    gr6j_wins_nwp: dict[str, dict[str, int]] = {}
    gr6j_by_sid = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp" and r["model"] == "gr6j_cemaneige"}
    for challenger in ("timestral_28m_zs", "timestral_28m_adapted", "regional_lstm", "hybrid_gr6j_residual", "gr6j_assimilated"):
        ch_by_sid = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp" and r["model"] == challenger}
        ch_wins = sum(1 for sid in sids if np.isfinite(ch_by_sid[sid]) and np.isfinite(gr6j_by_sid[sid]) and ch_by_sid[sid] > gr6j_by_sid[sid])
        g_wins = sum(1 for sid in sids if np.isfinite(ch_by_sid[sid]) and np.isfinite(gr6j_by_sid[sid]) and gr6j_by_sid[sid] >= ch_by_sid[sid])
        gr6j_wins_nwp[challenger] = {"challenger_wins": ch_wins, "gr6j_wins": g_wins}

    summary = {
        "stations": len(sids),
        "test_issue_dates": len(test_issues),
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "models": model_names,
        "training": {
            "lstm": lstm_hist,
            "hybrid": hyb_hist,
            "timestral_adapter": adp_hist,
        },
        "overall": overall,
        "by_regime": by_regime,
        "gr6j_wins_nwp": gr6j_wins_nwp,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_md = _render_report(summary)
    (RESULTS_DIR / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md)
    print(f"Benchmark completed in {summary['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
