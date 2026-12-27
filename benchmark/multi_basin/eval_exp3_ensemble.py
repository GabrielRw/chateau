"""Experiment 3: 3 family convex quantile ensemble with conformal calibration.

Combines three distinct model families on the exact same 30 basin CAMELS-FR
split (2020 to 2021 validation fit + conformal calibration, 2022-06-01 to
2025-11-30 held out test):
  1. regional_lstm (end to end sequence neural network)
  2. timestral_28m_seq_more_win_no_noise (best pure Timestral-28M sequence
     adapter from Experiment 2, loaded from models_cache/)
  3. hybrid_gr6j_residual (GR6J physics + residual MLP)

Evaluates both global weights (ensemble_3fam_global) and per regime weights
(ensemble_3fam_per_regime). Also evaluates an optional ensemble swapping in
the Experiment 1 GR6J fused adapter for comparison.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_exp3_ensemble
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

from benchmark.multi_basin import baselines, dataset, metrics, protocol
from benchmark.multi_basin.run_benchmark import (
    _concat_sample_dicts,
    _extract_obs_windows,
    _extract_tabular_inputs,
)
from model.hydro import (
    HybridResidualForecaster,
    QuantileEnsemble,
    RegionalLSTMForecaster,
    build_tabular_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")


def _save_stacked(path: Path, preds_by_sid: dict[str, dict[str, np.ndarray]], sids: list[str]) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez_compressed(
        path,
        sids=np.asarray(sids),
        p10=np.stack([preds_by_sid[s]["p10"] for s in sids], axis=0),
        p50=np.stack([preds_by_sid[s]["p50"] for s in sids], axis=0),
        p90=np.stack([preds_by_sid[s]["p90"] for s in sids], axis=0),
    )


def _load_stacked_flat(path: Path, sids: list[str]) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    cached_sids = [str(x) for x in data["sids"]]
    idx = [cached_sids.index(s) for s in sids]
    out: dict[str, np.ndarray] = {}
    for k in ("p10", "p50", "p90"):
        arr = data[k][idx]  # (S, N, H)
        out[k] = arr.reshape(-1, arr.shape[-1])
    return out


def _get_lstm_caches(
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    sids: list[str],
    val_issues: list[date],
    test_issues: list[date],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    p_val = CACHE_DIR / "exp3_regional_lstm_val.npz"
    p_nwp = CACHE_DIR / "exp3_regional_lstm_test_nwp.npz"
    p_obs = CACHE_DIR / "exp3_regional_lstm_test_obs.npz"
    if p_val.is_file() and p_nwp.is_file() and p_obs.is_file():
        print("Loaded cached Regional LSTM val/test predictions.", flush=True)
        return (
            _load_stacked_flat(p_val, sids),
            _load_stacked_flat(p_nwp, sids),
            _load_stacked_flat(p_obs, sids),
            {"cached": True},
        )

    print("Training RegionalLSTMForecaster (exact run_benchmark.py config)...", flush=True)
    lstm = RegionalLSTMForecaster(hidden_size=128, num_layers=2, dropout=0.15, seq_len=180, horizon=protocol.HORIZON)
    hist = lstm.fit(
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
    val_map = {
        sid: lstm.predict(frames[sid], metas[sid], val_issues, horizon=protocol.HORIZON, weather_mode="observed", device=device)
        for sid in sids
    }
    nwp_map = {
        sid: lstm.predict(frames[sid], metas[sid], test_issues, horizon=protocol.HORIZON, weather_mode="nwp", device=device)
        for sid in sids
    }
    obs_map = {
        sid: lstm.predict(frames[sid], metas[sid], test_issues, horizon=protocol.HORIZON, weather_mode="observed", device=device)
        for sid in sids
    }
    _save_stacked(p_val, val_map, sids)
    _save_stacked(p_nwp, nwp_map, sids)
    _save_stacked(p_obs, obs_map, sids)
    print(f"  LSTM trained: {hist}", flush=True)
    return (
        _load_stacked_flat(p_val, sids),
        _load_stacked_flat(p_nwp, sids),
        _load_stacked_flat(p_obs, sids),
        hist,
    )


def _get_hybrid_caches(
    frames: dict[str, pd.DataFrame],
    metas: dict[str, dict[str, Any]],
    sids: list[str],
    train_issues_gr6j: list[date],
    val_issues: list[date],
    test_issues: list[date],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    p_val = CACHE_DIR / "exp3_hybrid_gr6j_val.npz"
    p_nwp = CACHE_DIR / "exp3_hybrid_gr6j_test_nwp.npz"
    p_obs = CACHE_DIR / "exp3_hybrid_gr6j_test_obs.npz"
    if p_val.is_file() and p_nwp.is_file() and p_obs.is_file():
        print("Loaded cached Hybrid GR6J val/test predictions.", flush=True)
        return (
            _load_stacked_flat(p_val, sids),
            _load_stacked_flat(p_nwp, sids),
            _load_stacked_flat(p_obs, sids),
            {"cached": True},
        )

    print("Training HybridResidualForecaster (reusing cached GR6J val/test forecasts)...", flush=True)
    hyb_train_list, hyb_val_list = [], []
    gr6j_val_map: dict[str, dict[str, np.ndarray]] = {}
    gr6j_nwp_map: dict[str, dict[str, np.ndarray]] = {}
    gr6j_obs_map: dict[str, dict[str, np.ndarray]] = {}
    for sid in sids:
        df, meta = frames[sid], metas[sid]
        pdict = baselines.calibrate_gr6j_train(
            df, meta, warmup_start=protocol.WARMUP_START, train_start=protocol.TRAIN_START,
            train_end=protocol.TRAIN_END, maxiter=40, use_cache=True,
        )
        gr_tr = baselines.forecast_gr6j(df, meta, pdict, train_issues_gr6j, protocol.HORIZON, weather_mode="observed", assimilate=False)
        gr_va_p50 = np.load(CACHE_DIR / f"mb_gr6j_preds_{sid}_val_observed.npz")["p50"]
        gr_tn_p50 = np.load(CACHE_DIR / f"mb_gr6j_preds_{sid}_test_nwp.npz")["p50"]
        gr_to_p50 = np.load(CACHE_DIR / f"mb_gr6j_preds_{sid}_test_observed.npz")["p50"]
        gr6j_val_map[sid] = {"p10": gr_va_p50, "p50": gr_va_p50, "p90": gr_va_p50}
        gr6j_nwp_map[sid] = {"p10": gr_tn_p50, "p50": gr_tn_p50, "p90": gr_tn_p50}
        gr6j_obs_map[sid] = {"p10": gr_to_p50, "p50": gr_to_p50, "p90": gr_to_p50}

        ti = _extract_tabular_inputs(df, meta, gr_tr, train_issues_gr6j, protocol.HORIZON, weather_mode="observed", include_y=True)
        hyb_train_list.append(build_tabular_samples(
            gr_tr["p50"], ti["base_at_t0"], ti["obs_at_t0"], ti["past7_residual"],
            ti["future_dyn"], ti["upstream_at_t0"], ti["static_vec"], ti["q_mean"], ti["y_true"],
        ))
        vi = _extract_tabular_inputs(df, meta, gr6j_val_map[sid], val_issues, protocol.HORIZON, weather_mode="observed", include_y=True)
        hyb_val_list.append(build_tabular_samples(
            gr6j_val_map[sid]["p50"], vi["base_at_t0"], vi["obs_at_t0"], vi["past7_residual"],
            vi["future_dyn"], vi["upstream_at_t0"], vi["static_vec"], vi["q_mean"], vi["y_true"],
        ))

    hybrid = HybridResidualForecaster()
    hist = hybrid.fit(
        _concat_sample_dicts(hyb_train_list),
        _concat_sample_dicts(hyb_val_list),
        epochs=35,
        batch_size=512,
        device=device,
        seed=42,
    )
    print(f"  Hybrid trained: best_epoch={hist['best_epoch']} best_val_loss={hist['best_val_loss']:.5f}", flush=True)

    val_map, nwp_map, obs_map = {}, {}, {}
    for sid in sids:
        df, meta = frames[sid], metas[sid]
        vi = _extract_tabular_inputs(df, meta, gr6j_val_map[sid], val_issues, protocol.HORIZON, weather_mode="observed", include_y=False)
        val_map[sid] = hybrid.predict(build_tabular_samples(
            gr6j_val_map[sid]["p50"], vi["base_at_t0"], vi["obs_at_t0"], vi["past7_residual"],
            vi["future_dyn"], vi["upstream_at_t0"], vi["static_vec"], vi["q_mean"],
        ), horizon=protocol.HORIZON, device=device)

        ni = _extract_tabular_inputs(df, meta, gr6j_nwp_map[sid], test_issues, protocol.HORIZON, weather_mode="nwp", include_y=False)
        nwp_map[sid] = hybrid.predict(build_tabular_samples(
            gr6j_nwp_map[sid]["p50"], ni["base_at_t0"], ni["obs_at_t0"], ni["past7_residual"],
            ni["future_dyn"], ni["upstream_at_t0"], ni["static_vec"], ni["q_mean"],
        ), horizon=protocol.HORIZON, device=device)

        oi = _extract_tabular_inputs(df, meta, gr6j_obs_map[sid], test_issues, protocol.HORIZON, weather_mode="observed", include_y=False)
        obs_map[sid] = hybrid.predict(build_tabular_samples(
            gr6j_obs_map[sid]["p50"], oi["base_at_t0"], oi["obs_at_t0"], oi["past7_residual"],
            oi["future_dyn"], oi["upstream_at_t0"], oi["static_vec"], oi["q_mean"],
        ), horizon=protocol.HORIZON, device=device)

    _save_stacked(p_val, val_map, sids)
    _save_stacked(p_nwp, nwp_map, sids)
    _save_stacked(p_obs, obs_map, sids)
    return (
        _load_stacked_flat(p_val, sids),
        _load_stacked_flat(p_nwp, sids),
        _load_stacked_flat(p_obs, sids),
        {k: v for k, v in hist.items() if k not in ("train_losses", "val_losses")},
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
    print(f"Running Experiment 3 (3 family convex quantile ensemble) on device={device}", flush=True)

    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    train_issues_gr6j = protocol.issue_dates("2012-06-01", protocol.TRAIN_END, step_days=21)
    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    n_val = len(val_issues)
    n_test = len(test_issues)

    lstm_val, lstm_nwp, lstm_obs, lstm_hist = _get_lstm_caches(frames, metas, sids, val_issues, test_issues, device)
    hyb_val, hyb_nwp, hyb_obs, hyb_hist = _get_hybrid_caches(frames, metas, sids, train_issues_gr6j, val_issues, test_issues, device)

    # Best pure TimestralSeqAdapter from Experiment 2 (0.823 NWP KGE).
    ts2_val = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_val.npz", sids)
    ts2_nwp = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_nwp.npz", sids)
    ts2_obs = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_observed.npz", sids)

    # Best GR6J fused TimestralSeqAdapter from Experiment 1 (0.820 NWP KGE).
    ts1_val = _load_stacked_flat(CACHE_DIR / "exp1_timestral_28m_seq_gr6j_nwp_noise_val.npz", sids)
    ts1_nwp = _load_stacked_flat(CACHE_DIR / "exp1_timestral_28m_seq_gr6j_nwp_noise_test_nwp.npz", sids)
    ts1_obs = _load_stacked_flat(CACHE_DIR / "exp1_timestral_28m_seq_gr6j_nwp_noise_test_observed.npz", sids)

    y_val = np.concatenate([_extract_obs_windows(frames[s], val_issues, protocol.HORIZON) for s in sids], axis=0)
    qm_val = np.concatenate([np.full(n_val, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    reg_val = np.concatenate([np.full(n_val, metas[s]["regime"]) for s in sids], axis=0)

    qm_test = np.concatenate([np.full(n_test, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    reg_test = np.concatenate([np.full(n_test, metas[s]["regime"]) for s in sids], axis=0)

    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]

    configs = [
        (
            "ensemble_3fam_global",
            ["regional_lstm", "timestral_28m_seq_more_win_no_noise", "hybrid_gr6j_residual"],
            [lstm_val, ts2_val, hyb_val],
            [lstm_nwp, ts2_nwp, hyb_nwp],
            [lstm_obs, ts2_obs, hyb_obs],
            False,
        ),
        (
            "ensemble_3fam_per_regime",
            ["regional_lstm", "timestral_28m_seq_more_win_no_noise", "hybrid_gr6j_residual"],
            [lstm_val, ts2_val, hyb_val],
            [lstm_nwp, ts2_nwp, hyb_nwp],
            [lstm_obs, ts2_obs, hyb_obs],
            True,
        ),
        (
            "ensemble_4mod_global",
            [
                "regional_lstm",
                "timestral_28m_seq_more_win_no_noise",
                "timestral_28m_seq_gr6j_nwp_noise",
                "hybrid_gr6j_residual",
            ],
            [lstm_val, ts2_val, ts1_val, hyb_val],
            [lstm_nwp, ts2_nwp, ts1_nwp, hyb_nwp],
            [lstm_obs, ts2_obs, ts1_obs, hyb_obs],
            False,
        ),
    ]

    rows: list[dict[str, Any]] = []
    fit_info: dict[str, Any] = {}
    for name, members, v_list, n_list, o_list, per_reg in configs:
        ens = QuantileEnsemble(coverage_target=0.80)
        info = ens.fit(v_list, y_val, qm_val, regimes=reg_val, per_regime=per_reg)
        info["members"] = members
        fit_info[name] = info
        print(f"  {name}: weights={info['global_weights']} val_pinball={info['val_pinball_log']:.5f} cov={info['val_coverage_after']:.3f}", flush=True)

        for mode, t_list in (("nwp", n_list), ("observed", o_list)):
            preds = ens.predict(t_list, qm_test, regimes=reg_test)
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
                    "model": name,
                    "station_id": sid,
                    "regime": metas[sid]["regime"],
                    **sc,
                })

    # Also evaluate cached standalone LSTM & Hybrid to verify exact parity.
    for s_name, s_nwp, s_obs in (
        ("exp3_repro_regional_lstm", lstm_nwp, lstm_obs),
        ("exp3_repro_hybrid_gr6j", hyb_nwp, hyb_obs),
    ):
        for mode, preds in (("nwp", s_nwp), ("observed", s_obs)):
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
                    "model": s_name,
                    "station_id": sid,
                    "regime": metas[sid]["regime"],
                    **sc,
                })

    base_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")
    exp2_json = json.loads((RESULTS_DIR / "exp2_more_windows.json").read_text(encoding="utf-8"))
    regimes = sorted({m["regime"] for m in manifest})
    variant_names = [c[0] for c in configs]

    overall: dict[str, dict[str, Any]] = {"nwp": {}, "observed": {}}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {"nwp": {}, "observed": {}}
    for mode in ("nwp", "observed"):
        for v in variant_names + ["exp3_repro_regional_lstm", "exp3_repro_hybrid_gr6j"]:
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
    exp2_map = {
        r["station_id"]: r["kge"]
        for r in exp2_json["per_station"]
        if r["weather_mode"] == "nwp" and r["model"] == "timestral_28m_seq_more_win_no_noise"
    }
    wins: dict[str, dict[str, dict[str, int]]] = {}
    for v in variant_names:
        v_map = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp" and r["model"] == v}
        wins[v] = {}
        for ref in ("regional_lstm", "hybrid_gr6j_residual", "timestral_28m_zs", "gr6j_cemaneige"):
            if ref not in piv_base.columns:
                continue
            vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] > piv_base.loc[sid, ref])
            rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(piv_base.loc[sid, ref]) and v_map[sid] <= piv_base.loc[sid, ref])
            wins[v][ref] = {"variant_wins": vw, "ref_wins": rw}
        vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(exp2_map[sid]) and v_map[sid] > exp2_map[sid])
        rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(exp2_map[sid]) and v_map[sid] <= exp2_map[sid])
        wins[v]["timestral_28m_seq_more_win_no_noise"] = {"variant_wins": vw, "ref_wins": rw}

    out = {
        "experiment": "exp3_quantile_ensemble",
        "stations": len(sids),
        "val_issue_dates": n_val,
        "test_issue_dates": n_test,
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "component_training": {"regional_lstm": lstm_hist, "hybrid_gr6j": hyb_hist},
        "ensembles": fit_info,
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "exp3_ensemble.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Experiment 3: Archived NWP Median Comparison (30 stations) ===")
    models_show = [
        ("regional_lstm (base)", base_summary["overall"]["nwp"]["regional_lstm"]),
        ("exp3_repro_regional_lstm", overall["nwp"]["exp3_repro_regional_lstm"]),
        ("hybrid_gr6j_residual (base)", base_summary["overall"]["nwp"]["hybrid_gr6j_residual"]),
        ("exp3_repro_hybrid_gr6j", overall["nwp"]["exp3_repro_hybrid_gr6j"]),
        ("ts_seq_more_win_no_noise", exp2_json["overall"]["nwp"]["timestral_28m_seq_more_win_no_noise"]),
        ("ensemble_3fam_global", overall["nwp"]["ensemble_3fam_global"]),
        ("ensemble_3fam_per_regime", overall["nwp"]["ensemble_3fam_per_regime"]),
        ("ensemble_4mod_global", overall["nwp"]["ensemble_4mod_global"]),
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
        ("regional_lstm (base)", base_summary["overall"]["observed"]["regional_lstm"]),
        ("ts_seq_more_win_no_noise", exp2_json["overall"]["observed"]["timestral_28m_seq_more_win_no_noise"]),
        ("ensemble_3fam_global", overall["observed"]["ensemble_3fam_global"]),
        ("ensemble_3fam_per_regime", overall["observed"]["ensemble_3fam_per_regime"]),
        ("ensemble_4mod_global", overall["observed"]["ensemble_4mod_global"]),
    ]:
        print(f"  {name:<30} KGE={m['kge_median']:.3f}  CRPS={m['crps_median']:.3f}  LowKGE={m['low_kge_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        l_v = base_summary["by_regime"]["nwp"][regime]["regional_lstm"]["kge_median"]
        t_v = exp2_json["by_regime"]["nwp"][regime]["timestral_28m_seq_more_win_no_noise"]["kge_median"]
        e_g = by_regime["nwp"][regime]["ensemble_3fam_global"]["kge_median"]
        e_r = by_regime["nwp"][regime]["ensemble_3fam_per_regime"]["kge_median"]
        e_4 = by_regime["nwp"][regime]["ensemble_4mod_global"]["kge_median"]
        print(f"  {regime:<18} lstm={l_v:.3f} ts2={t_v:.3f} ens_g={e_g:.3f} ens_r={e_r:.3f} ens_4={e_4:.3f}")

    print("\n=== Head to Head Wins (Archived NWP KGE) ===")
    for v, refs in wins.items():
        print(f"  {v}: {refs}")
    print(f"\nSaved to {out_path} in {out['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
