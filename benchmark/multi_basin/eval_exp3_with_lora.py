"""Zero cost check: evaluate cached rank 8 LoRA inside QuantileEnsemble.

Loads cached validation and test predictions from models_cache/ for:
  1. regional_lstm
  2. timestral_28m_seq_more_win_no_noise (Exp 2)
  3. hybrid_gr6j_residual
  4. timestral_28m_lora_r8 (Exp 4)

Fits convex simplex weights on 2020 to 2021 validation pinball loss (global and
per regime) with per lead split conformal calibration targeting 0.80 coverage,
and specifically checks whether LoRA lifts alpine_snow above 0.788.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_exp3_with_lora
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmark.multi_basin import dataset, metrics, protocol
from model.hydro import QuantileEnsemble

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")


def _load_stacked_flat(path: Path, sids: list[str]) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    cached_sids = [str(x) for x in data["sids"]]
    idx = [cached_sids.index(s) for s in sids]
    out: dict[str, np.ndarray] = {}
    for k in ("p10", "p50", "p90"):
        arr = data[k][idx]
        out[k] = arr.reshape(-1, arr.shape[-1])
    return out


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def _aggregate(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        out[f"{k}_median"] = round(float(np.median(vals)), 4) if vals else float("nan")
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return out


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    n_val = len(val_issues)
    n_test = len(test_issues)

    lstm_val = _load_stacked_flat(CACHE_DIR / "exp3_regional_lstm_val.npz", sids)
    lstm_nwp = _load_stacked_flat(CACHE_DIR / "exp3_regional_lstm_test_nwp.npz", sids)
    lstm_obs = _load_stacked_flat(CACHE_DIR / "exp3_regional_lstm_test_obs.npz", sids)

    ts2_val = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_val.npz", sids)
    ts2_nwp = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_nwp.npz", sids)
    ts2_obs = _load_stacked_flat(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_observed.npz", sids)

    hyb_val = _load_stacked_flat(CACHE_DIR / "exp3_hybrid_gr6j_val.npz", sids)
    hyb_nwp = _load_stacked_flat(CACHE_DIR / "exp3_hybrid_gr6j_test_nwp.npz", sids)
    hyb_obs = _load_stacked_flat(CACHE_DIR / "exp3_hybrid_gr6j_test_obs.npz", sids)

    lora_val = _load_stacked_flat(CACHE_DIR / "exp4_timestral_lora_val.npz", sids)
    lora_nwp = _load_stacked_flat(CACHE_DIR / "exp4_timestral_lora_test_nwp.npz", sids)
    lora_obs = _load_stacked_flat(CACHE_DIR / "exp4_timestral_lora_test_observed.npz", sids)

    y_val = np.concatenate([_extract_obs_windows(frames[s], val_issues, protocol.HORIZON) for s in sids], axis=0)
    qm_val = np.concatenate([np.full(n_val, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    reg_val = np.concatenate([np.full(n_val, metas[s]["regime"]) for s in sids], axis=0)

    qm_test = np.concatenate([np.full(n_test, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    reg_test = np.concatenate([np.full(n_test, metas[s]["regime"]) for s in sids], axis=0)

    members = [
        "regional_lstm",
        "timestral_28m_seq_more_win_no_noise",
        "hybrid_gr6j_residual",
        "timestral_28m_lora_r8",
    ]
    v_list = [lstm_val, ts2_val, hyb_val, lora_val]
    n_list = [lstm_nwp, ts2_nwp, hyb_nwp, lora_nwp]
    o_list = [lstm_obs, ts2_obs, hyb_obs, lora_obs]

    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]

    configs = [
        ("ensemble_4fam_with_lora_global", False),
        ("ensemble_4fam_with_lora_per_regime", True),
    ]
    rows: list[dict[str, Any]] = []
    fit_info: dict[str, Any] = {}

    for name, per_reg in configs:
        ens = QuantileEnsemble(coverage_target=0.80)
        info = ens.fit(v_list, y_val, qm_val, regimes=reg_val, per_regime=per_reg)
        info["members"] = members
        fit_info[name] = info
        print(f"  {name}: global_weights={info['global_weights']} val_pinball={info['val_pinball_log']:.5f} cov={info['val_coverage_after']:.3f}")
        if per_reg:
            for reg, w in info["regime_weights"].items():
                print(f"    {reg:<18}: {w}")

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

    base_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")
    exp3_json = json.loads((RESULTS_DIR / "exp3_ensemble.json").read_text(encoding="utf-8"))
    regimes = sorted({m["regime"] for m in manifest})
    variant_names = [c[0] for c in configs]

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
    ens3_map = {
        r["station_id"]: r["kge"]
        for r in exp3_json["per_station"]
        if r["weather_mode"] == "nwp" and r["model"] == "ensemble_3fam_global"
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
        vw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(ens3_map[sid]) and v_map[sid] > ens3_map[sid])
        rw = sum(1 for sid in sids if np.isfinite(v_map[sid]) and np.isfinite(ens3_map[sid]) and v_map[sid] <= ens3_map[sid])
        wins[v]["ensemble_3fam_global"] = {"variant_wins": vw, "ref_wins": rw}

    out = {
        "experiment": "exp3_ensemble_with_lora",
        "stations": len(sids),
        "val_issue_dates": n_val,
        "test_issue_dates": n_test,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "ensembles": fit_info,
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "exp3_ensemble_with_lora.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Archived NWP Median Comparison (30 stations) ===")
    models_show = [
        ("ensemble_3fam_global", exp3_json["overall"]["nwp"]["ensemble_3fam_global"]),
        ("ensemble_4mod_global", exp3_json["overall"]["nwp"]["ensemble_4mod_global"]),
        ("ensemble_4fam_with_lora_global", overall["nwp"]["ensemble_4fam_with_lora_global"]),
        ("ensemble_4fam_with_lora_per_regime", overall["nwp"]["ensemble_4fam_with_lora_per_regime"]),
        ("regional_lstm", base_summary["overall"]["nwp"]["regional_lstm"]),
    ]
    print(f"{'Model':<36} {'KGE':>6} {'NSE':>6} {'logNSE':>7} {'MAE':>6} {'CRPS':>6} {'Cov80':>6} {'PeakD':>6} {'LowKGE':>7} {'HighKGE':>8}")
    for name, m in models_show:
        print(
            f"{name:<36} {m['kge_median']:>6.3f} {m['nse_median']:>6.3f} {m['log_nse_median']:>7.3f} "
            f"{m['mae_median']:>6.3f} {m['crps_median']:>6.3f} {m['coverage_80_median']:>6.2f} "
            f"{m['peak_timing_mae_days_median']:>6.2f} {m['low_kge_median']:>7.3f} {m['high_kge_median']:>8.3f}"
        )

    print("\n=== Observed Weather Median KGE ===")
    for name, m in [
        ("ensemble_3fam_global", exp3_json["overall"]["observed"]["ensemble_3fam_global"]),
        ("ensemble_4fam_with_lora_global", overall["observed"]["ensemble_4fam_with_lora_global"]),
        ("ensemble_4fam_with_lora_per_regime", overall["observed"]["ensemble_4fam_with_lora_per_regime"]),
    ]:
        print(f"  {name:<36} KGE={m['kge_median']:.3f}  CRPS={m['crps_median']:.3f}  LowKGE={m['low_kge_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        e3 = exp3_json["by_regime"]["nwp"][regime]["ensemble_3fam_global"]["kge_median"]
        eg = by_regime["nwp"][regime]["ensemble_4fam_with_lora_global"]["kge_median"]
        er = by_regime["nwp"][regime]["ensemble_4fam_with_lora_per_regime"]["kge_median"]
        print(f"  {regime:<18} ens3_g={e3:.3f} ens4_lora_g={eg:.3f} ens4_lora_r={er:.3f}")

    print(f"\n=== Head to Head Wins ===\n  {wins}")
    print(f"\nSaved to {out_path} in {out['runtime_seconds']:.2f}s.")


if __name__ == "__main__":
    main()
