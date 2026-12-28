"""Promote winning models into the canonical 30 basin benchmark artifacts.

Merges two validated winners alongside the original 6 benchmark models:
  1. timestral_28m_seq_more_win_no_noise (best standalone Timestral: 0.823 NWP KGE)
  2. ensemble_3fam_global (best overall KGE champion: 0.845 NWP KGE, 0.901 obs KGE)

Updates:
  - benchmark/multi_basin/results/per_station.csv (8 models)
  - benchmark/multi_basin/results/summary.json (8 models)
  - benchmark/multi_basin/results/backtest_hydrographs.csv.gz (adds p10/p50/p90)
  - benchmark/multi_basin/results/REPORT.md (8 models)

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.promote_winners
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmark.multi_basin import dataset, metrics, protocol
from benchmark.multi_basin.run_benchmark import _aggregate, _render_report
from model.hydro import QuantileEnsemble

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")

BASE_MODELS = [
    "gr6j_cemaneige",
    "gr6j_assimilated",
    "timestral_28m_zs",
    "timestral_28m_adapted",
    "regional_lstm",
    "hybrid_gr6j_residual",
]
PROMOTED_MODELS = [
    "timestral_28m_seq_more_win_no_noise",
    "ensemble_3fam_global",
]
ALL_MODELS = BASE_MODELS + PROMOTED_MODELS


def _load_stacked_by_sid(path: Path, sids: list[str]) -> dict[str, dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    cached_sids = [str(x) for x in data["sids"]]
    out: dict[str, dict[str, np.ndarray]] = {}
    for sid in sids:
        i = cached_sids.index(sid)
        out[sid] = {k: data[k][i] for k in ("p10", "p50", "p90")}
    return out


def _flatten(by_sid: dict[str, dict[str, np.ndarray]], sids: list[str]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([by_sid[s][k] for s in sids], axis=0) for k in ("p10", "p50", "p90")}


def _extract_obs_windows(df: pd.DataFrame, issue_dates: list[date], horizon: int) -> np.ndarray:
    n = len(issue_dates)
    y = np.full((n, horizon), np.nan, dtype=np.float64)
    flow = df["flow_m3s"]
    for i, issued in enumerate(issue_dates):
        fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=horizon, freq="D")
        y[i] = flow.reindex(fut_idx).to_numpy(dtype=np.float64)
    return y


def main() -> None:
    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    val_issues = protocol.val_issue_dates()
    test_issues = protocol.test_issue_dates()
    n_val = len(val_issues)
    n_test = len(test_issues)

    lstm_val = _load_stacked_by_sid(CACHE_DIR / "exp3_regional_lstm_val.npz", sids)
    lstm_nwp = _load_stacked_by_sid(CACHE_DIR / "exp3_regional_lstm_test_nwp.npz", sids)
    lstm_obs = _load_stacked_by_sid(CACHE_DIR / "exp3_regional_lstm_test_obs.npz", sids)

    ts2_val = _load_stacked_by_sid(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_val.npz", sids)
    ts2_nwp = _load_stacked_by_sid(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_nwp.npz", sids)
    ts2_obs = _load_stacked_by_sid(CACHE_DIR / "exp2_timestral_28m_seq_more_win_no_noise_test_observed.npz", sids)

    hyb_val = _load_stacked_by_sid(CACHE_DIR / "exp3_hybrid_gr6j_val.npz", sids)
    hyb_nwp = _load_stacked_by_sid(CACHE_DIR / "exp3_hybrid_gr6j_test_nwp.npz", sids)
    hyb_obs = _load_stacked_by_sid(CACHE_DIR / "exp3_hybrid_gr6j_test_obs.npz", sids)

    y_val = np.concatenate([_extract_obs_windows(frames[s], val_issues, protocol.HORIZON) for s in sids], axis=0)
    qm_val = np.concatenate([np.full(n_val, float(metas[s]["q_mean_train"])) for s in sids], axis=0)
    qm_test = np.concatenate([np.full(n_test, float(metas[s]["q_mean_train"])) for s in sids], axis=0)

    ens = QuantileEnsemble(coverage_target=0.80)
    ens_info = ens.fit(
        [_flatten(lstm_val, sids), _flatten(ts2_val, sids), _flatten(hyb_val, sids)],
        y_val,
        qm_val,
        per_regime=False,
    )
    ens_nwp_flat = ens.predict([_flatten(lstm_nwp, sids), _flatten(ts2_nwp, sids), _flatten(hyb_nwp, sids)], qm_test)
    ens_obs_flat = ens.predict([_flatten(lstm_obs, sids), _flatten(ts2_obs, sids), _flatten(hyb_obs, sids)], qm_test)

    ens_nwp = {s: {k: ens_nwp_flat[k][i * n_test : (i + 1) * n_test] for k in ("p10", "p50", "p90")} for i, s in enumerate(sids)}
    ens_obs = {s: {k: ens_obs_flat[k][i * n_test : (i + 1) * n_test] for k in ("p10", "p50", "p90")} for i, s in enumerate(sids)}

    # Update per_station.csv preserving the original 6 models verbatim.
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")
    base_csv = base_csv[base_csv["model"].isin(BASE_MODELS)].copy()

    new_rows: list[dict[str, Any]] = []
    model_maps = {
        "nwp": {"timestral_28m_seq_more_win_no_noise": ts2_nwp, "ensemble_3fam_global": ens_nwp},
        "observed": {"timestral_28m_seq_more_win_no_noise": ts2_obs, "ensemble_3fam_global": ens_obs},
    }
    for mode in ("nwp", "observed"):
        for m_name in PROMOTED_MODELS:
            for sid in sids:
                y_true = _extract_obs_windows(frames[sid], test_issues, protocol.HORIZON)
                pred = model_maps[mode][m_name][sid]
                sc = metrics.evaluate_forecasts(
                    y_true,
                    pred["p10"],
                    pred["p50"],
                    pred["p90"],
                    q20=float(metas[sid]["q20_train"]),
                    q90=float(metas[sid]["q90_train"]),
                )
                new_rows.append({
                    "weather_mode": mode,
                    "model": m_name,
                    "station_id": sid,
                    "regime": metas[sid]["regime"],
                    **sc,
                })

    full_df = pd.concat([base_csv, pd.DataFrame(new_rows)], ignore_index=True)
    full_df.to_csv(RESULTS_DIR / "per_station.csv", index=False)

    # Sanity check parity with exp3_ensemble.json.
    exp3_json = json.loads((RESULTS_DIR / "exp3_ensemble.json").read_text(encoding="utf-8"))
    kge_check = float(full_df[(full_df["weather_mode"] == "nwp") & (full_df["model"] == "ensemble_3fam_global")]["kge"].median())
    exp3_kge = float(exp3_json["overall"]["nwp"]["ensemble_3fam_global"]["kge_median"])
    assert abs(kge_check - exp3_kge) < 1e-3, f"Parity mismatch: {kge_check:.4f} vs {exp3_kge:.4f}"

    # Update summary.json with 8 models.
    old_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]
    rows_all = full_df.to_dict(orient="records")
    overall: dict[str, dict[str, Any]] = {}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in ("nwp", "observed"):
        overall[mode] = {}
        by_regime[mode] = {}
        for model_name in ALL_MODELS:
            subset = [r for r in rows_all if r["weather_mode"] == mode and r["model"] == model_name]
            overall[mode][model_name] = _aggregate(subset, metric_keys)
        for regime in sorted({m["regime"] for m in manifest}):
            by_regime[mode][regime] = {}
            for model_name in ALL_MODELS:
                subset = [
                    r for r in rows_all
                    if r["weather_mode"] == mode and r["model"] == model_name and r["regime"] == regime
                ]
                by_regime[mode][regime][model_name] = _aggregate(subset, metric_keys)

    gr6j_wins_nwp: dict[str, dict[str, int]] = {}
    gr6j_by_sid = {r["station_id"]: r["kge"] for r in rows_all if r["weather_mode"] == "nwp" and r["model"] == "gr6j_cemaneige"}
    for challenger in ALL_MODELS:
        if challenger == "gr6j_cemaneige":
            continue
        ch_by_sid = {r["station_id"]: r["kge"] for r in rows_all if r["weather_mode"] == "nwp" and r["model"] == challenger}
        ch_wins = sum(1 for sid in sids if np.isfinite(ch_by_sid[sid]) and np.isfinite(gr6j_by_sid[sid]) and ch_by_sid[sid] > gr6j_by_sid[sid])
        g_wins = sum(1 for sid in sids if np.isfinite(ch_by_sid[sid]) and np.isfinite(gr6j_by_sid[sid]) and gr6j_by_sid[sid] >= ch_by_sid[sid])
        gr6j_wins_nwp[challenger] = {"challenger_wins": ch_wins, "gr6j_wins": g_wins}

    summary = dict(old_summary)
    summary["models"] = ALL_MODELS
    summary["overall"] = overall
    summary["by_regime"] = by_regime
    summary["gr6j_wins_nwp"] = gr6j_wins_nwp
    summary["training"] = {
        **old_summary.get("training", {}),
        "ensemble_3fam_global": {
            "members": ["regional_lstm", "timestral_28m_seq_more_win_no_noise", "hybrid_gr6j_residual"],
            **ens_info,
        },
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "REPORT.md").write_text(_render_report(summary), encoding="utf-8")

    # Add promoted columns to backtest_hydrographs.csv.gz.
    hydro_path = RESULTS_DIR / "backtest_hydrographs.csv.gz"
    hydro_df = pd.read_csv(hydro_path)
    issue_idx_map = {d.isoformat(): i for i, d in enumerate(test_issues)}
    td_dates = pd.to_datetime(hydro_df["target_date"])
    is_dates = pd.to_datetime(hydro_df["issued_at"])
    leads = (td_dates - is_dates).dt.days.to_numpy(dtype=int) - 1
    s_arr = hydro_df["station_id"].to_numpy()
    i_arr = hydro_df["issued_at"].map(issue_idx_map).to_numpy(dtype=int)

    for m_name, m_map in (("timestral_28m_seq_more_win_no_noise", ts2_nwp), ("ensemble_3fam_global", ens_nwp)):
        for q in ("p10", "p50", "p90"):
            vals = np.array(
                [round(float(m_map[s][q][ii, h]), 3) for s, ii, h in zip(s_arr, i_arr, leads)],
                dtype=np.float64,
            )
            hydro_df[f"{m_name}_{q}"] = vals

    hydro_df.to_csv(hydro_path, index=False, compression="gzip")
    print(f"Updated summary.json, per_station.csv ({len(full_df)} rows), REPORT.md, and backtest_hydrographs.csv.gz ({hydro_path.stat().st_size / 1024:.1f} KB).")
    print(f"Promoted ensemble_3fam_global NWP KGE={kge_check:.4f}, weights={ens_info['global_weights']}.")


if __name__ == "__main__":
    main()
