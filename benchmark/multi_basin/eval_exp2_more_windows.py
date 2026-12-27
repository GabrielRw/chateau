"""Experiment 2: scale TimestralSeqAdapter training windows to 2012 through 2019.

Isolates data scaling by keeping the exact same pure Timestral features as PR #22
(no GR6J fusion) while expanding training windows from train28 (2015 to 2019,
step_days=28, 65 windows per station) to train14 (2012-06-01 to 2019-12-31,
step_days=14, ~196 windows per station, about 3x larger).

Uses an MPS float32 wrapper around timestral.scaler.compute_causal_statistics
(verified to match CPU float64 within 2.3e-5 max abs error at 2.5x speed).

Caches train14 frozen Timestral predictions and adapter val/test predictions
under models_cache/ for reuse in Experiment 3.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_exp2_more_windows
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from benchmark.multi_basin import dataset, metrics, protocol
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

DYN_OFFSET = 6
WEATHER_FUT_IDX = tuple(DYN_OFFSET + FUT_DYN_COLS.index(c) for c in WEATHER_COLS)
PRECIP_FUT_IDX = tuple(DYN_OFFSET + FUT_DYN_COLS.index(c) for c in PRECIP_COLS)
TEMP_FUT_IDX = tuple(DYN_OFFSET + FUT_DYN_COLS.index(c) for c in TEMP_COLS)


def _enable_mps_float32_scaler() -> None:
    import timestral.scaler as ts_scaler

    orig_fn = ts_scaler.compute_causal_statistics

    def mps_safe_causal_stats(
        data: torch.Tensor,
        observation_mask: torch.Tensor,
        minimum_scale: float,
        stabilize_with_global: bool,
        scale_factor_exponent: float = 10.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if data.device.type != "mps":
            return orig_fn(
                data,
                observation_mask,
                minimum_scale,
                stabilize_with_global,
                scale_factor_exponent,
            )
        weights = torch.ones_like(data) * observation_mask
        with torch.no_grad():
            x = data.to(torch.float32)
            w = weights.to(torch.float32)
            weighted = w * x
            cum_w = torch.cumsum(w, dim=-1)
            cum_x = torch.cumsum(weighted, dim=-1)
            denominator = cum_w.clamp_min(1.0)
            means = cum_x / denominator
            shifted = torch.zeros_like(means)
            shifted[..., 1:] = means[..., :-1]
            increment = (x - shifted) * (x - means) * w
            m2 = torch.cumsum(increment, dim=-1)
            variance = (m2 / torch.clamp(denominator - 1.0, min=1.0)).clamp_min(0.0)
            scales = torch.sqrt(variance).clamp(min=minimum_scale)
            if stabilize_with_global:
                lo, hi = 10.0 ** (-scale_factor_exponent), 10.0**scale_factor_exponent
                global_den = (weights * observation_mask).sum(-1, keepdim=True).clamp_min(1.0)
                global_means = torch.nan_to_num(weighted.sum(-1, keepdim=True) / global_den)
                global_var = (
                    ((x - global_means) * weights * observation_mask) ** 2
                ).sum(-1, keepdim=True) / global_den
                global_scale = torch.sqrt(global_var + minimum_scale).expand_as(scales)
                floor = torch.max(
                    torch.tensor(minimum_scale, device=scales.device, dtype=scales.dtype),
                    global_scale * lo,
                )
                scales = torch.clamp(scales, min=floor, max=global_scale * hi)
            return means.to(data.dtype), scales.to(data.dtype)

    ts_scaler.compute_causal_statistics = mps_safe_causal_stats


def _forecast_timestral_fast(
    model: Any,
    df: pd.DataFrame,
    issue_dates: list[date],
    horizon: int = 14,
    *,
    context_days: int = 1024,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    n = len(issue_dates)
    out = {k: np.full((n, horizon), np.nan, dtype=float) for k in ("p10", "p50", "p90")}

    valid_idx: list[int] = []
    ctx_list: list[np.ndarray] = []
    cov_list: list[np.ndarray] = []

    p_obs = df["precip_obs"].interpolate(limit_direction="both").fillna(0.0)
    t_obs = df["temp_obs"].interpolate(limit_direction="both").fillna(0.0)

    for i, issued in enumerate(issue_dates):
        t0 = pd.Timestamp(issued)
        ctx_idx = pd.date_range(t0 - pd.Timedelta(days=context_days - 1), t0, freq="D")
        fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")
        flow_ctx = df["flow_m3s"].reindex(ctx_idx).to_numpy(dtype=np.float64)
        if np.isnan(flow_ctx).all():
            continue
        p_full = np.concatenate([
            p_obs.reindex(ctx_idx).to_numpy(dtype=np.float64),
            p_obs.reindex(fut_idx).to_numpy(dtype=np.float64),
        ])
        t_full = np.concatenate([
            t_obs.reindex(ctx_idx).to_numpy(dtype=np.float64),
            t_obs.reindex(fut_idx).to_numpy(dtype=np.float64),
        ])
        ctx_list.append(flow_ctx)
        cov_list.append(np.stack([p_full, t_full]))
        valid_idx.append(i)

    for start in range(0, len(valid_idx), batch_size):
        sl = slice(start, start + batch_size)
        y_batch = np.stack(ctx_list[sl])[:, None].copy()
        cov_batch = np.stack(cov_list[sl]).copy()
        fc = model.forecast(y_batch, prediction_length=horizon, known_covariates=cov_batch)
        for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            q_tensor = fc.quantile(q)
            arr = q_tensor.detach().cpu().numpy() if torch.is_tensor(q_tensor) else np.asarray(q_tensor)
            vals = np.clip(arr.reshape(-1, horizon), 0.0, None)
            for j, orig_i in enumerate(valid_idx[sl]):
                out[k][orig_i] = vals[j]
    return out


def _ensure_train14_caches(
    frames: dict[str, pd.DataFrame],
    sids: list[str],
    train_issues_14: list[date],
    *,
    device: str,
) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    missing = []
    for sid in sids:
        path = CACHE_DIR / f"mb_ts28_{sid}_train14_observed.npz"
        if path.is_file():
            d = np.load(path)
            if d["p50"].shape == (len(train_issues_14), protocol.HORIZON):
                continue
        missing.append(sid)

    if not missing:
        print(f"All {len(sids)} train14 Timestral caches already present.", flush=True)
        return

    print(f"Generating train14 Timestral-28M caches for {len(missing)}/{len(sids)} stations on {device}...", flush=True)
    if device == "mps":
        _enable_mps_float32_scaler()
    from model.features import MODEL_REVISION, checkpoint
    from timestral import TimestralForecaster

    model = TimestralForecaster.from_pretrained(checkpoint(), device=device, revision=MODEL_REVISION)
    t_gen = time.perf_counter()
    for idx, sid in enumerate(missing, 1):
        preds = _forecast_timestral_fast(
            model,
            frames[sid],
            train_issues_14,
            horizon=protocol.HORIZON,
            context_days=1024,
            batch_size=32,
        )
        np.savez_compressed(CACHE_DIR / f"mb_ts28_{sid}_train14_observed.npz", **preds)
        if idx % 5 == 0 or idx == len(missing):
            print(f"  train14 cache: {idx}/{len(missing)} stations ({time.perf_counter() - t_gen:.1f}s)", flush=True)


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


def _build_seq_dataset(
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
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
            fut_x[i] = np.concatenate(
                [
                    log_p10[i, :, None],
                    log_p50[i, :, None],
                    log_p90[i, :, None],
                    log_spread[i, :, None],
                    obs_grid,
                    delta_grid,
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


def _save_pred_cache(path: Path, preds: dict[str, np.ndarray], sids: list[str], n_per_station: int) -> None:
    n_sids = len(sids)
    horizon = preds["p50"].shape[1]
    np.savez_compressed(
        path,
        sids=np.asarray(sids),
        p10=preds["p10"].reshape(n_sids, n_per_station, horizon),
        p50=preds["p50"].reshape(n_sids, n_per_station, horizon),
        p90=preds["p90"].reshape(n_sids, n_per_station, horizon),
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
    print(f"Running Experiment 2 (more training windows 2012 to 2019, step_days=14) on device={device}", flush=True)

    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    train_issues_14 = protocol.issue_dates("2012-06-01", protocol.TRAIN_END, step_days=14)
    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    print(f"Windows per station: train14={len(train_issues_14)} (~{len(train_issues_14)*len(sids)} total), val={len(val_issues)}, test={len(test_issues)}", flush=True)

    _ensure_train14_caches(frames, sids, train_issues_14, device=device)

    print("Building pure Timestral sequence datasets (train14, no GR6J)...", flush=True)
    tr_data = _build_seq_dataset(frames, metas, sids, train_issues_14, split_name="train14", weather_mode="observed", include_y=True)
    va_data = _build_seq_dataset(frames, metas, sids, val_issues, split_name="val", weather_mode="observed", include_y=True)
    te_nwp = _build_seq_dataset(frames, metas, sids, test_issues, split_name="test", weather_mode="nwp", include_y=False)
    te_obs = _build_seq_dataset(frames, metas, sids, test_issues, split_name="test", weather_mode="observed", include_y=False)

    n_val = len(val_issues)
    n_test = len(test_issues)
    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]

    variants = (
        ("timestral_28m_seq_more_win_no_noise", False),
        ("timestral_28m_seq_more_win_nwp_noise", True),
    )
    rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}

    for variant, use_noise in variants:
        print(f"[Training] {variant} (nwp_noise={use_noise})...", flush=True)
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
            f"best_val_loss={hist['best_val_loss']:.5f} cov={hist['val_coverage_after']:.3f}",
            flush=True,
        )

        va_preds = adapter.predict(va_data, device=device)
        _save_pred_cache(CACHE_DIR / f"exp2_{variant}_val.npz", va_preds, sids, n_val)

        for mode, te_data in (("nwp", te_nwp), ("observed", te_obs)):
            preds = adapter.predict(te_data, device=device)
            _save_pred_cache(CACHE_DIR / f"exp2_{variant}_test_{mode}.npz", preds, sids, n_test)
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
        "experiment": "exp2_more_windows",
        "stations": len(sids),
        "train_windows_per_station": len(train_issues_14),
        "train_range": "2012-06-01 to 2019-12-31 (step_days=14)",
        "val_issue_dates": n_val,
        "test_issue_dates": n_test,
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "training": histories,
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "exp2_more_windows.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Experiment 2: Archived NWP Median Comparison (30 stations) ===")
    models_show = [
        ("timestral_28m_seq_no_noise", seq_json["overall"]["nwp"]["timestral_28m_seq_no_noise"]),
        ("timestral_28m_seq_nwp_noise", seq_json["overall"]["nwp"]["timestral_28m_seq_nwp_noise"]),
        ("timestral_28m_seq_more_win_no_noise", overall["nwp"]["timestral_28m_seq_more_win_no_noise"]),
        ("timestral_28m_seq_more_win_nwp_noise", overall["nwp"]["timestral_28m_seq_more_win_nwp_noise"]),
        ("regional_lstm", base_summary["overall"]["nwp"]["regional_lstm"]),
        ("hybrid_gr6j_residual", base_summary["overall"]["nwp"]["hybrid_gr6j_residual"]),
    ]
    print(f"{'Model':<38} {'KGE':>6} {'NSE':>6} {'logNSE':>7} {'MAE':>6} {'CRPS':>6} {'Cov80':>6} {'PeakD':>6} {'LowKGE':>7} {'HighKGE':>8}")
    for name, m in models_show:
        print(
            f"{name:<38} {m['kge_median']:>6.3f} {m['nse_median']:>6.3f} {m['log_nse_median']:>7.3f} "
            f"{m['mae_median']:>6.3f} {m['crps_median']:>6.3f} {m['coverage_80_median']:>6.2f} "
            f"{m['peak_timing_mae_days_median']:>6.2f} {m['low_kge_median']:>7.3f} {m['high_kge_median']:>8.3f}"
        )

    print("\n=== Observed Weather Median KGE ===")
    for name, m in [
        ("timestral_28m_seq_no_noise", seq_json["overall"]["observed"]["timestral_28m_seq_no_noise"]),
        ("timestral_28m_seq_more_win_no_noise", overall["observed"]["timestral_28m_seq_more_win_no_noise"]),
        ("timestral_28m_seq_more_win_nwp_noise", overall["observed"]["timestral_28m_seq_more_win_nwp_noise"]),
        ("regional_lstm", base_summary["overall"]["observed"]["regional_lstm"]),
    ]:
        print(f"  {name:<38} KGE={m['kge_median']:.3f}  CRPS={m['crps_median']:.3f}  LowKGE={m['low_kge_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        s0 = seq_json["by_regime"]["nwp"][regime]["timestral_28m_seq_no_noise"]["kge_median"]
        m0 = by_regime["nwp"][regime]["timestral_28m_seq_more_win_no_noise"]["kge_median"]
        m1 = by_regime["nwp"][regime]["timestral_28m_seq_more_win_nwp_noise"]["kge_median"]
        lstm_v = base_summary["by_regime"]["nwp"][regime]["regional_lstm"]["kge_median"]
        print(
            f"  {regime:<18} seq={s0:.3f} more_win={m0:.3f} more_win_noise={m1:.3f} lstm={lstm_v:.3f}"
        )

    print("\n=== Head to Head Wins (Archived NWP KGE) ===")
    for variant, refs in wins.items():
        print(f"  {variant}: {refs}")
    print(f"\nSaved to {out_path} in {out['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
