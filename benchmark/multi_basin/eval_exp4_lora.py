"""Experiment 4: fine tune Timestral-28M with rank 8 LoRA on CAMELS-FR.

Attaches zero initialized rank 8 LoRA adapters (alpha=16, dropout=0.05) to
Timestral-28M transformer projections (wQKV, wO, w12, w3), freezes all base
weights, and trains directly in log normalized flow space (log(Q / q_mean + 0.01))
on the 30 CAMELS-FR basins (train14: 2012-06-01 to 2019-12-31, step_days=14).

Uses context_days=256 (8 patches of 32), horizon=14 inside one 32 step decode
block, and pinball loss over knots (0.1, 0.25, 0.5, 0.75, 0.9), followed by
per lead split conformal calibration on 2020 to 2021 validation windows.

Saves the lightweight LoRA adapter weights and val/test prediction caches under
gitignored models_cache/, and commits summary metrics under
benchmark/multi_basin/results/exp4_timestral_lora.json.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_exp4_lora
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
from model.features import MODEL_REVISION, checkpoint
from model.hydro import TimestralLoRAFineTuner, enable_mps_float32_scaler
from model.hydro.hybrid_residual import LOG_NORM_EPS, to_log_norm

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")

CONTEXT_DAYS = 256
HORIZON = 14


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def _build_lora_dataset(
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    sids: list[str],
    issue_dates: list[date],
    *,
    weather_mode: str,
    include_y: bool,
    context_days: int = CONTEXT_DAYS,
    horizon: int = HORIZON,
) -> dict[str, np.ndarray]:
    fc_list, fo_list, cc_list, cf_list, valid_list, qm_list, y_list = [], [], [], [], [], [], []

    for sid in sids:
        df = frames[sid]
        meta = metas[sid]
        q_mean = max(float(meta["q_mean_train"]), 1e-4)
        p_obs = df["precip_obs"].interpolate(limit_direction="both").fillna(0.0)
        t_obs = df["temp_obs"].interpolate(limit_direction="both").fillna(0.0)

        n = len(issue_dates)
        flow_ctx = np.zeros((n, context_days), dtype=np.float32)
        flow_obs = np.zeros((n, context_days), dtype=bool)
        cov_ctx = np.zeros((n, 2, context_days), dtype=np.float32)
        cov_fut = np.zeros((n, 2, horizon), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)

        for i, issued in enumerate(issue_dates):
            t0 = pd.Timestamp(issued)
            ctx_idx = pd.date_range(t0 - pd.Timedelta(days=context_days - 1), t0, freq="D")
            fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")

            raw_flow = df["flow_m3s"].reindex(ctx_idx).to_numpy(dtype=np.float64)
            obs_mask = np.isfinite(raw_flow)
            if not obs_mask.any():
                continue

            if weather_mode == "nwp":
                p_nwp = df["precip_nwp"].reindex(fut_idx)
                t_nwp = df["temp_nwp"].reindex(fut_idx)
                if p_nwp.isna().any() or t_nwp.isna().any():
                    continue
                p_fut = p_nwp.to_numpy(dtype=np.float64)
                t_fut = t_nwp.to_numpy(dtype=np.float64)
            else:
                p_fut = p_obs.reindex(fut_idx).to_numpy(dtype=np.float64)
                t_fut = t_obs.reindex(fut_idx).to_numpy(dtype=np.float64)

            clean_flow = np.where(obs_mask, np.maximum(raw_flow, 0.0), 0.0)
            log_flow = np.where(obs_mask, to_log_norm(clean_flow, q_mean, eps=LOG_NORM_EPS), 0.0)
            flow_ctx[i] = log_flow.astype(np.float32)
            flow_obs[i] = obs_mask
            cov_ctx[i, 0] = p_obs.reindex(ctx_idx).to_numpy(dtype=np.float32)
            cov_ctx[i, 1] = t_obs.reindex(ctx_idx).to_numpy(dtype=np.float32)
            cov_fut[i, 0] = p_fut.astype(np.float32)
            cov_fut[i, 1] = t_fut.astype(np.float32)
            valid[i] = True

        fc_list.append(flow_ctx)
        fo_list.append(flow_obs)
        cc_list.append(cov_ctx)
        cf_list.append(cov_fut)
        valid_list.append(valid)
        qm_list.append(np.full(n, q_mean, dtype=np.float64))

        if include_y:
            y_obs = _extract_obs_windows(df, issue_dates, horizon)
            y_fin = np.isfinite(y_obs)
            y_log = np.where(
                y_fin,
                to_log_norm(np.where(y_fin, np.maximum(y_obs, 0.0), 0.0), q_mean, eps=LOG_NORM_EPS),
                np.nan,
            )
            y_list.append(y_log.astype(np.float32))

    out: dict[str, np.ndarray] = {
        "flow_ctx": np.concatenate(fc_list, axis=0),
        "flow_obs": np.concatenate(fo_list, axis=0),
        "cov_ctx": np.concatenate(cc_list, axis=0),
        "cov_fut": np.concatenate(cf_list, axis=0),
        "valid": np.concatenate(valid_list, axis=0),
        "q_mean": np.concatenate(qm_list, axis=0),
    }
    if include_y:
        out["y_true_log"] = np.concatenate(y_list, axis=0)
    return out


def _save_pred_cache(path: Path, preds: dict[str, np.ndarray], sids: list[str], n_per_station: int) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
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
    print(f"Running Experiment 4 (Timestral-28M rank 8 LoRA fine tuning) on device={device}", flush=True)

    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    train_issues_14 = protocol.issue_dates("2012-06-01", protocol.TRAIN_END, step_days=14)
    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    n_val = len(val_issues)
    n_test = len(test_issues)
    print(
        f"Windows per station: train14={len(train_issues_14)}, val={n_val}, test={n_test}, context={CONTEXT_DAYS}d",
        flush=True,
    )

    print("Building log normalized Timestral LoRA datasets...", flush=True)
    tr_data = _build_lora_dataset(frames, metas, sids, train_issues_14, weather_mode="observed", include_y=True)
    va_data = _build_lora_dataset(frames, metas, sids, val_issues, weather_mode="observed", include_y=True)
    te_nwp = _build_lora_dataset(frames, metas, sids, test_issues, weather_mode="nwp", include_y=False)
    te_obs = _build_lora_dataset(frames, metas, sids, test_issues, weather_mode="observed", include_y=False)
    print(
        f"  Valid windows: train={int(tr_data['valid'].sum())}, val={int(va_data['valid'].sum())}, "
        f"test_nwp={int(te_nwp['valid'].sum())}, test_obs={int(te_obs['valid'].sum())}",
        flush=True,
    )

    if device == "mps":
        enable_mps_float32_scaler()
    from timestral import TimestralForecaster

    fc = TimestralForecaster.from_pretrained(checkpoint(), device=device, revision=MODEL_REVISION)
    tuner = TimestralLoRAFineTuner(
        fc.model,
        rank=8,
        alpha=16.0,
        dropout=0.05,
        horizon=protocol.HORIZON,
        coverage_target=0.80,
    )
    print(
        f"Injected LoRA: trainable={tuner.trainable_params:,} / total={tuner.total_params:,} "
        f"({100.0 * tuner.trainable_params / tuner.total_params:.2f}%)",
        flush=True,
    )

    ckpt_path = CACHE_DIR / "exp4_timestral_lora.pt"
    hist = tuner.fit(
        tr_data,
        va_data,
        epochs=6,
        max_epoch1_seconds=180.0,
        batch_size=16,
        lr=2e-4,
        weight_decay=1e-2,
        device=device,
        ckpt_path=ckpt_path,
        seed=42,
    )
    print(f"LoRA training finished: best_epoch={hist['best_epoch']} best_val_pinball={hist['best_val_pinball_log']:.5f} cov={hist['val_coverage_after']:.3f}", flush=True)

    va_preds = tuner.predict(va_data, batch_size=32, device=device)
    _save_pred_cache(CACHE_DIR / "exp4_timestral_lora_val.npz", va_preds, sids, n_val)

    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]
    rows: list[dict[str, Any]] = []
    model_name = "timestral_28m_lora_r8"
    for mode, te_data in (("nwp", te_nwp), ("observed", te_obs)):
        preds = tuner.predict(te_data, batch_size=32, device=device)
        _save_pred_cache(CACHE_DIR / f"exp4_timestral_lora_test_{mode}.npz", preds, sids, n_test)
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
                "model": model_name,
                "station_id": sid,
                "regime": metas[sid]["regime"],
                **sc,
            })

    base_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")
    exp2_json = json.loads((RESULTS_DIR / "exp2_more_windows.json").read_text(encoding="utf-8"))
    exp3_json = json.loads((RESULTS_DIR / "exp3_ensemble.json").read_text(encoding="utf-8"))
    regimes = sorted({m["regime"] for m in manifest})

    overall: dict[str, dict[str, Any]] = {"nwp": {}, "observed": {}}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {"nwp": {}, "observed": {}}
    for mode in ("nwp", "observed"):
        subset = [r for r in rows if r["weather_mode"] == mode]
        overall[mode][model_name] = _aggregate(subset, metric_keys)
        for regime in regimes:
            rsub = [r for r in subset if r["regime"] == regime]
            by_regime[mode][regime] = {model_name: _aggregate(rsub, metric_keys)}

    nwp_base = base_csv[base_csv["weather_mode"] == "nwp"]
    piv_base = nwp_base.pivot(index="station_id", columns="model", values="kge")
    exp2_map = {
        r["station_id"]: r["kge"]
        for r in exp2_json["per_station"]
        if r["weather_mode"] == "nwp" and r["model"] == "timestral_28m_seq_more_win_no_noise"
    }
    v_map = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp"}
    wins: dict[str, dict[str, int]] = {}
    for ref in ("timestral_28m_zs", "timestral_28m_adapted", "regional_lstm", "hybrid_gr6j_residual", "gr6j_cemaneige", "gr6j_assimilated"):
        if ref not in piv_base.columns:
            continue
        vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] > piv_base.loc[sid, ref])
        rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] <= piv_base.loc[sid, ref])
        wins[ref] = {"variant_wins": vw, "ref_wins": rw}
    vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(exp2_map[sid]) and v_map[sid] > exp2_map[sid])
    rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(exp2_map[sid]) and v_map[sid] <= exp2_map[sid])
    wins["timestral_28m_seq_more_win_no_noise"] = {"variant_wins": vw, "ref_wins": rw}

    out = {
        "experiment": "exp4_timestral_lora",
        "model_name": model_name,
        "stations": len(sids),
        "context_days": CONTEXT_DAYS,
        "train_windows_per_station": len(train_issues_14),
        "train_range": "2012-06-01 to 2019-12-31 (step_days=14)",
        "val_issue_dates": n_val,
        "test_issue_dates": n_test,
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "training": hist,
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "exp4_timestral_lora.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Experiment 4: Archived NWP Median Comparison (30 stations) ===")
    models_show = [
        ("timestral_28m_zs", base_summary["overall"]["nwp"]["timestral_28m_zs"]),
        ("timestral_28m_adapted", base_summary["overall"]["nwp"]["timestral_28m_adapted"]),
        ("timestral_28m_lora_r8", overall["nwp"][model_name]),
        ("ts_seq_more_win_no_noise", exp2_json["overall"]["nwp"]["timestral_28m_seq_more_win_no_noise"]),
        ("regional_lstm", base_summary["overall"]["nwp"]["regional_lstm"]),
        ("ensemble_3fam_global", exp3_json["overall"]["nwp"]["ensemble_3fam_global"]),
    ]
    print(f"{'Model':<30} {'KGE':>6} {'NSE':>6} {'logNSE':>7} {'MAE':>6} {'CRPS':>6} {'Cov80':>6} {'PeakD':>6} {'LowKGE':>7} {'HighKGE':>8}")
    for name, m in models_show:
        print(
            f"{name:<30} {m['kge_median']:>6.3f} {m['nse_median']:>6.3f} {m['log_nse_median']:>7.3f} "
            f"{m['mae_median']:>6.3f} {m['crps_median']:>6.3f} {m['coverage_80_median']:>6.2f} "
            f"{m['peak_timing_mae_days_median']:>6.2f} {m['low_kge_median']:>7.3f} {m['high_kge_median']:>8.3f}"
        )

    print("\n=== Observed Weather Median KGE ===")
    for name, m in [
        ("timestral_28m_zs", base_summary["overall"]["observed"]["timestral_28m_zs"]),
        ("timestral_28m_lora_r8", overall["observed"][model_name]),
        ("ts_seq_more_win_no_noise", exp2_json["overall"]["observed"]["timestral_28m_seq_more_win_no_noise"]),
        ("ensemble_3fam_global", exp3_json["overall"]["observed"]["ensemble_3fam_global"]),
    ]:
        print(f"  {name:<30} KGE={m['kge_median']:.3f}  CRPS={m['crps_median']:.3f}  LowKGE={m['low_kge_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        zs = base_summary["by_regime"]["nwp"][regime]["timestral_28m_zs"]["kge_median"]
        lo = by_regime["nwp"][regime][model_name]["kge_median"]
        ts2 = exp2_json["by_regime"]["nwp"][regime]["timestral_28m_seq_more_win_no_noise"]["kge_median"]
        ls = base_summary["by_regime"]["nwp"][regime]["regional_lstm"]["kge_median"]
        print(f"  {regime:<18} zs={zs:.3f} lora={lo:.3f} ts2={ts2:.3f} lstm={ls:.3f}")

    print(f"\n=== Head to Head Wins (Archived NWP KGE) ===\n  {wins}")
    print(f"\nSaved to {out_path} in {out['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
