"""Experiment 4 v2: Timestral-28M rank 8 LoRA with 512 day context and hydro covariates.

Addresses the three bottlenecks observed in LoRA v1:
  1. Expands context from 256 to 512 days (16 patches of 32) to recover multi
     season groundwater and mainstem recession memory.
  2. Replaces raw precip and temp with 3 hydrological covariates from
     build_dynamic_features: effective_precip_mm (snowmelt + liquid rain),
     temp_c, and pet_mm (Oudin PET).
  3. Trains up to 8 epochs (auto capping to 6 if epoch 1 exceeds 240s) with
     lr=1.5e-4, batch_size=8 (4 packed rows per sample).

Also evaluates LoRA v2 inside QuantileEnsemble alongside regional_lstm,
timestral_28m_seq_more_win_no_noise, and hybrid_gr6j_residual.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_exp4_lora_v2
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
from model.hydro import (
    QuantileEnsemble,
    TimestralLoRAFineTuner,
    build_dynamic_features,
    enable_mps_float32_scaler,
)
from model.hydro.hybrid_residual import LOG_NORM_EPS, to_log_norm

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")

CONTEXT_DAYS = 512
HORIZON = 14
HYDRO_COV_COLS: tuple[str, ...] = ("effective_precip_mm", "temp_c", "pet_mm")


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def _build_lora_hydro_dataset(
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
    n_cov = len(HYDRO_COV_COLS)

    for sid in sids:
        df = frames[sid]
        meta = metas[sid]
        q_mean = max(float(meta["q_mean_train"]), 1e-4)
        hypso = meta.get("hypso") or []
        lat = float(meta["lat"])

        p_obs = df["precip_obs"].interpolate(limit_direction="both").fillna(0.0)
        t_obs = df["temp_obs"].interpolate(limit_direction="both").fillna(0.0)
        raw_obs = pd.DataFrame({"precip_mm": p_obs, "temp_c": t_obs}, index=df.index)
        hydro_obs = build_dynamic_features(raw_obs, hypso, lat)

        hydro_nwp = None
        if weather_mode == "nwp":
            p_nwp_full = df["precip_nwp"].combine_first(p_obs)
            t_nwp_full = df["temp_nwp"].combine_first(t_obs)
            raw_nwp = pd.DataFrame({"precip_mm": p_nwp_full, "temp_c": t_nwp_full}, index=df.index)
            hydro_nwp = build_dynamic_features(raw_nwp, hypso, lat)

        fut_source = hydro_nwp if weather_mode == "nwp" else hydro_obs
        assert fut_source is not None

        n = len(issue_dates)
        flow_ctx = np.zeros((n, context_days), dtype=np.float32)
        flow_obs = np.zeros((n, context_days), dtype=bool)
        cov_ctx = np.zeros((n, n_cov, context_days), dtype=np.float32)
        cov_fut = np.zeros((n, n_cov, horizon), dtype=np.float32)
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
                if df["precip_nwp"].reindex(fut_idx).isna().any() or df["temp_nwp"].reindex(fut_idx).isna().any():
                    continue

            clean_flow = np.where(obs_mask, np.maximum(raw_flow, 0.0), 0.0)
            log_flow = np.where(obs_mask, to_log_norm(clean_flow, q_mean, eps=LOG_NORM_EPS), 0.0)
            flow_ctx[i] = log_flow.astype(np.float32)
            flow_obs[i] = obs_mask

            past_mat = hydro_obs.loc[:, list(HYDRO_COV_COLS)].reindex(ctx_idx).fillna(0.0).to_numpy(dtype=np.float32).T
            fut_mat = fut_source.loc[:, list(HYDRO_COV_COLS)].reindex(fut_idx).fillna(0.0).to_numpy(dtype=np.float32).T
            cov_ctx[i] = past_mat
            cov_fut[i] = fut_mat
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


def _load_stacked_flat(path: Path, sids: list[str]) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    cached_sids = [str(x) for x in data["sids"]]
    idx = [cached_sids.index(s) for s in sids]
    out: dict[str, np.ndarray] = {}
    for k in ("p10", "p50", "p90"):
        arr = data[k][idx]
        out[k] = arr.reshape(-1, arr.shape[-1])
    return out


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
    print(f"Running Experiment 4 v2 (LoRA r8, 512d context, 3 hydro covariates) on device={device}", flush=True)

    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    train_issues_14 = protocol.issue_dates("2012-06-01", protocol.TRAIN_END, step_days=14)
    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    n_val = len(val_issues)
    n_test = len(test_issues)

    print("Building 512 day hydro covariate datasets...", flush=True)
    tr_data = _build_lora_hydro_dataset(frames, metas, sids, train_issues_14, weather_mode="observed", include_y=True)
    va_data = _build_lora_hydro_dataset(frames, metas, sids, val_issues, weather_mode="observed", include_y=True)
    te_nwp = _build_lora_hydro_dataset(frames, metas, sids, test_issues, weather_mode="nwp", include_y=False)
    te_obs = _build_lora_hydro_dataset(frames, metas, sids, test_issues, weather_mode="observed", include_y=False)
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
        f"Injected LoRA v2: trainable={tuner.trainable_params:,} / total={tuner.total_params:,} "
        f"({100.0 * tuner.trainable_params / tuner.total_params:.2f}%)",
        flush=True,
    )

    ckpt_path = CACHE_DIR / "exp4_v2_timestral_lora.pt"
    hist = tuner.fit(
        tr_data,
        va_data,
        epochs=8,
        max_epoch1_seconds=240.0,
        batch_size=8,
        lr=1.5e-4,
        weight_decay=1e-2,
        device=device,
        ckpt_path=ckpt_path,
        seed=42,
    )
    print(
        f"LoRA v2 finished: best_epoch={hist['best_epoch']} "
        f"best_val_pinball={hist['best_val_pinball_log']:.5f} cov={hist['val_coverage_after']:.3f}",
        flush=True,
    )

    va_preds = tuner.predict(va_data, batch_size=16, device=device)
    _save_pred_cache(CACHE_DIR / "exp4_v2_timestral_lora_val.npz", va_preds, sids, n_val)
    nwp_preds = tuner.predict(te_nwp, batch_size=16, device=device)
    _save_pred_cache(CACHE_DIR / "exp4_v2_timestral_lora_test_nwp.npz", nwp_preds, sids, n_test)
    obs_preds = tuner.predict(te_obs, batch_size=16, device=device)
    _save_pred_cache(CACHE_DIR / "exp4_v2_timestral_lora_test_observed.npz", obs_preds, sids, n_test)

    # Evaluate LoRA v2 standalone and inside QuantileEnsemble.
    lstm_val = _load_stacked_flat(CACHE_DIR / "exp3_regional_lstm_val.npz", sids)
    lstm_nwp = _load_stacked_flat(CACHE_DIR / "exp3_regional_lstm_test_nwp.npz", sids)
    lstm_obs = _load_stacked_flat(CACHE_DIR / "exp3_regional_lstm_test_obs.npz", sids)

    ts2_val = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_val.npz", sids)
    ts2_nwp = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_nwp.npz", sids)
    ts2_obs = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_observed.npz", sids)

    hyb_val = _load_stacked_flat(CACHE_DIR / "exp3_hybrid_gr6j_val.npz", sids)
    hyb_nwp = _load_stacked_flat(CACHE_DIR / "exp3_hybrid_gr6j_test_nwp.npz", sids)
    hyb_obs = _load_stacked_flat(CACHE_DIR / "exp3_hybrid_gr6j_test_obs.npz", sids)

    y_val = np.concatenate([_extract_obs_windows(frames[s], val_issues, protocol.HORIZON) for s in sids], axis=0)
    qm_val = np.concatenate([np.full(n_val, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    reg_val = np.concatenate([np.full(n_val, metas[s]["regime"]) for s in sids], axis=0)
    qm_test = np.concatenate([np.full(n_test, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    reg_test = np.concatenate([np.full(n_test, metas[s]["regime"]) for s in sids], axis=0)

    ens_members = [
        "regional_lstm",
        "timestral_28m_seq_more_win_no_noise",
        "hybrid_gr6j_residual",
        "timestral_28m_lora_v2",
    ]
    ens_info: dict[str, Any] = {}
    model_outputs: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {
        "timestral_28m_lora_v2": (nwp_preds, obs_preds),
    }

    for ens_name, per_reg in (
        ("ensemble_with_lora_v2_global", False),
        ("ensemble_with_lora_v2_per_regime", True),
    ):
        ens = QuantileEnsemble(coverage_target=0.80)
        info = ens.fit(
            [lstm_val, ts2_val, hyb_val, va_preds],
            y_val,
            qm_val,
            regimes=reg_val,
            per_regime=per_reg,
        )
        info["members"] = ens_members
        ens_info[ens_name] = info
        print(
            f"  {ens_name}: global_weights={info['global_weights']} "
            f"val_pinball={info['val_pinball_log']:.5f} cov={info['val_coverage_after']:.3f}",
            flush=True,
        )
        model_outputs[ens_name] = (
            ens.predict([lstm_nwp, ts2_nwp, hyb_nwp, nwp_preds], qm_test, regimes=reg_test),
            ens.predict([lstm_obs, ts2_obs, hyb_obs, obs_preds], qm_test, regimes=reg_test),
        )

    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]
    rows: list[dict[str, Any]] = []
    for m_name, (m_nwp, m_obs) in model_outputs.items():
        for mode, preds in (("nwp", m_nwp), ("observed", m_obs)):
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
                    "model": m_name,
                    "station_id": sid,
                    "regime": metas[sid]["regime"],
                    **sc,
                })

    base_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")
    exp2_json = json.loads((RESULTS_DIR / "exp2_more_windows.json").read_text(encoding="utf-8"))
    exp3_json = json.loads((RESULTS_DIR / "exp3_ensemble.json").read_text(encoding="utf-8"))
    exp4_json = json.loads((RESULTS_DIR / "exp4_timestral_lora.json").read_text(encoding="utf-8"))
    regimes = sorted({m["regime"] for m in manifest})
    variant_names = list(model_outputs.keys())

    overall: dict[str, dict[str, Any]] = {"nwp": {}, "observed": {}}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {"nwp": {}, "observed": {}}
    for mode in ("nwp", "observed"):
        for v in variant_names:
            subset = [r for r in rows if r["weather_mode"] == mode and r["model"] == v]
            overall[mode][v] = _aggregate(subset, metric_keys)
        for regime in regimes:
            by_regime[mode][regime] = {}
            for v in variant_names:
                subset = [
                    r for r in rows
                    if r["weather_mode"] == mode and r["model"] == v and r["regime"] == regime
                ]
                by_regime[mode][regime][v] = _aggregate(subset, metric_keys)

    nwp_base = base_csv[base_csv["weather_mode"] == "nwp"]
    piv_base = nwp_base.pivot(index="station_id", columns="model", values="kge")
    lora_v1_map = {r["station_id"]: r["kge"] for r in exp4_json["per_station"] if r["weather_mode"] == "nwp"}
    ens3_map = {
        r["station_id"]: r["kge"]
        for r in exp3_json["per_station"]
        if r["weather_mode"] == "nwp" and r["model"] == "ensemble_3fam_global"
    }
    wins: dict[str, dict[str, dict[str, int]]] = {}
    for v in variant_names:
        v_map = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp" and r["model"] == v}
        wins[v] = {}
        for ref in ("timestral_28m_zs", "regional_lstm", "hybrid_gr6j_residual", "gr6j_cemaneige"):
            if ref not in piv_base.columns:
                continue
            vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] > piv_base.loc[sid, ref])
            rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] <= piv_base.loc[sid, ref])
            wins[v][ref] = {"variant_wins": vw, "ref_wins": rw}
        for rname, rmap in (("timestral_28m_lora_r8", lora_v1_map), ("ensemble_3fam_global", ens3_map)):
            vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(rmap[sid]) and v_map[sid] > rmap[sid])
            rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(rmap[sid]) and v_map[sid] <= rmap[sid])
            wins[v][rname] = {"variant_wins": vw, "ref_wins": rw}

    out = {
        "experiment": "exp4_timestral_lora_v2",
        "context_days": CONTEXT_DAYS,
        "covariates": list(HYDRO_COV_COLS),
        "stations": len(sids),
        "val_issue_dates": n_val,
        "test_issue_dates": n_test,
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "training": hist,
        "ensembles": ens_info,
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "exp4_timestral_lora_v2.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Experiment 4 v2: Archived NWP Median Comparison (30 stations) ===")
    models_show = [
        ("timestral_28m_zs", base_summary["overall"]["nwp"]["timestral_28m_zs"]),
        ("timestral_28m_lora_r8 (v1)", exp4_json["overall"]["nwp"]["timestral_28m_lora_r8"]),
        ("timestral_28m_lora_v2", overall["nwp"]["timestral_28m_lora_v2"]),
        ("ts_seq_more_win_no_noise", exp2_json["overall"]["nwp"]["timestral_28m_seq_more_win_no_noise"]),
        ("regional_lstm", base_summary["overall"]["nwp"]["regional_lstm"]),
        ("ensemble_3fam_global", exp3_json["overall"]["nwp"]["ensemble_3fam_global"]),
        ("ensemble_with_lora_v2_global", overall["nwp"]["ensemble_with_lora_v2_global"]),
        ("ensemble_with_lora_v2_per_reg", overall["nwp"]["ensemble_with_lora_v2_per_regime"]),
    ]
    print(f"{'Model':<32} {'KGE':>6} {'NSE':>6} {'logNSE':>7} {'MAE':>6} {'CRPS':>6} {'Cov80':>6} {'PeakD':>6} {'LowKGE':>7} {'HighKGE':>8}")
    for name, m in models_show:
        print(
            f"{name:<32} {m['kge_median']:>6.3f} {m['nse_median']:>6.3f} {m['log_nse_median']:>7.3f} "
            f"{m['mae_median']:>6.3f} {m['crps_median']:>6.3f} {m['coverage_80_median']:>6.2f} "
            f"{m['peak_timing_mae_days_median']:>6.2f} {m['low_kge_median']:>7.3f} {m['high_kge_median']:>8.3f}"
        )

    print("\n=== Observed Weather Median KGE ===")
    for name, m in [
        ("timestral_28m_lora_r8 (v1)", exp4_json["overall"]["observed"]["timestral_28m_lora_r8"]),
        ("timestral_28m_lora_v2", overall["observed"]["timestral_28m_lora_v2"]),
        ("ensemble_3fam_global", exp3_json["overall"]["observed"]["ensemble_3fam_global"]),
        ("ensemble_with_lora_v2_global", overall["observed"]["ensemble_with_lora_v2_global"]),
    ]:
        print(f"  {name:<32} KGE={m['kge_median']:.3f}  CRPS={m['crps_median']:.3f}  LowKGE={m['low_kge_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        l1 = exp4_json["by_regime"]["nwp"][regime]["timestral_28m_lora_r8"]["kge_median"]
        l2 = by_regime["nwp"][regime]["timestral_28m_lora_v2"]["kge_median"]
        e3 = exp3_json["by_regime"]["nwp"][regime]["ensemble_3fam_global"]["kge_median"]
        ev = by_regime["nwp"][regime]["ensemble_with_lora_v2_global"]["kge_median"]
        print(f"  {regime:<18} lora_v1={l1:.3f} lora_v2={l2:.3f} ens3={e3:.3f} ens_lv2={ev:.3f}")

    print(f"\n=== Head to Head Wins ===\n  {wins}")
    print(f"\nSaved to {out_path} in {out['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
