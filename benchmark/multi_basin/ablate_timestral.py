"""Controlled 30 basin ablation for zero shot Timestral-28M improvements.

Tests two zero shot changes on the exact same CAMELS-FR protocol (2022-06-01 to
2025-11-30, 91 non overlapping 14 day windows per station, archived NWP +
observed oracle weather):
  1. timestral_28m_log_zs: log normalized flow + raw [precip_mm, temp_c]
  2. timestral_28m_hydro_zs: log normalized flow + 5 hydrological covariates
     [effective_precip_mm, snowmelt_mm, water_balance_mm, ema30, pet_mm]

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.ablate_timestral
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

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
RESULTS_DIR = Path(__file__).with_name("results")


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


def _load_or_run(
    variant: str,
    sid: str,
    df: pd.DataFrame,
    meta: dict[str, Any],
    issue_dates: list[date],
    weather_mode: str,
    log_transform: bool,
    hydro_covariates: bool,
    model: Any,
    device: str,
) -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(exist_ok=True)
    cache_path = CACHE_DIR / f"ablate_{variant}_{sid}_{weather_mode}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        if data["p50"].shape == (len(issue_dates), protocol.HORIZON):
            return {k: data[k] for k in ("p10", "p50", "p90")}

    try:
        preds = baselines.forecast_timestral_hydro_zeroshot(
            df,
            meta,
            issue_dates,
            protocol.HORIZON,
            weather_mode=weather_mode,
            context_days=1024,
            batch_size=16,
            device=device,
            log_transform=log_transform,
            hydro_covariates=hydro_covariates,
            model=model,
        )
    except RuntimeError as exc:
        if device != "cpu":
            print(f"  MPS fallback to CPU for {variant} {sid} {weather_mode}: {exc}")
            preds = baselines.forecast_timestral_hydro_zeroshot(
                df,
                meta,
                issue_dates,
                protocol.HORIZON,
                weather_mode=weather_mode,
                context_days=1024,
                batch_size=8,
                device="cpu",
                log_transform=log_transform,
                hydro_covariates=hydro_covariates,
            )
        else:
            raise
    np.savez_compressed(cache_path, **preds)
    return preds


def main() -> None:
    t0 = time.perf_counter()
    # Timestral's causal scaler converts inputs to torch.float64, which MPS rejects.
    device = "cpu"
    print(f"Running Timestral zero shot ablation on device={device}")

    manifest = json.loads((Path(__file__).with_name("stations_30.json")).read_text(encoding="utf-8"))
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}
    test_issues = protocol.test_issue_dates()

    from timestral import TimestralForecaster
    from model.features import MODEL_REVISION, checkpoint

    print(f"Loading Timestral-28M ({MODEL_REVISION}) once on {device}...")
    model = TimestralForecaster.from_pretrained(checkpoint(), device=device, revision=MODEL_REVISION)

    variants = (
        ("timestral_28m_log_zs", True, False),
        ("timestral_28m_hydro_zs", True, True),
    )
    metric_keys = [
        "kge", "nse", "log_nse", "mae", "rmse", "crps", "coverage_80",
        "peak_timing_mae_days", "low_kge", "low_mae", "high_kge", "high_mae",
    ]
    rows: list[dict[str, Any]] = []

    for variant, log_tf, hydro_cov in variants:
        print(f"[Variant] {variant} (log={log_tf}, hydro_cov={hydro_cov})")
        for idx, sid in enumerate(sids, start=1):
            y_true = _extract_obs_windows(frames[sid], test_issues, protocol.HORIZON)
            for mode in ("nwp", "observed"):
                preds = _load_or_run(
                    variant, sid, frames[sid], metas[sid], test_issues, mode, log_tf, hydro_cov, model, device
                )
                sc = metrics.evaluate_forecasts(
                    y_true,
                    preds["p10"],
                    preds["p50"],
                    preds["p90"],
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
            if idx % 5 == 0 or idx == len(sids):
                print(f"  {variant}: {idx}/{len(sids)} stations ({time.perf_counter() - t0:.1f}s)")

    base_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    base_csv = pd.read_csv(RESULTS_DIR / "per_station.csv")

    regimes = sorted({m["regime"] for m in manifest})
    overall: dict[str, dict[str, Any]] = {"nwp": {}, "observed": {}}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {"nwp": {}, "observed": {}}
    for mode in ("nwp", "observed"):
        for variant, _, _ in variants:
            subset = [r for r in rows if r["weather_mode"] == mode and r["model"] == variant]
            overall[mode][variant] = _aggregate(subset, metric_keys)
        for regime in regimes:
            by_regime[mode][regime] = {}
            for variant, _, _ in variants:
                subset = [
                    r for r in rows
                    if r["weather_mode"] == mode and r["model"] == variant and r["regime"] == regime
                ]
                by_regime[mode][regime][variant] = _aggregate(subset, metric_keys)

    # Head to head comparisons on archived NWP KGE.
    nwp_base = base_csv[base_csv["weather_mode"] == "nwp"]
    piv_base = nwp_base.pivot(index="station_id", columns="model", values="kge")
    wins: dict[str, dict[str, dict[str, int]]] = {}
    for variant, _, _ in variants:
        v_map = {r["station_id"]: r["kge"] for r in rows if r["weather_mode"] == "nwp" and r["model"] == variant}
        wins[variant] = {}
        for ref in ("timestral_28m_zs", "timestral_28m_adapted", "regional_lstm", "gr6j_cemaneige", "gr6j_assimilated"):
            if ref not in piv_base.columns:
                continue
            v_w = 0
            r_w = 0
            for sid in sids:
                a = v_map.get(sid, float("nan"))
                b = float(piv_base.loc[sid, ref]) if sid in piv_base.index else float("nan")
                if np.isfinite(a) and np.isfinite(b):
                    if a > b:
                        v_w += 1
                    else:
                        r_w += 1
            wins[variant][ref] = {"variant_wins": v_w, "ref_wins": r_w}

    out = {
        "stations": len(sids),
        "test_issue_dates": len(test_issues),
        "device": device,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "variants": [v[0] for v in variants],
        "overall": overall,
        "by_regime": by_regime,
        "wins_nwp_kge": wins,
        "baseline_overall_nwp": base_summary["overall"]["nwp"],
        "baseline_overall_observed": base_summary["overall"]["observed"],
        "per_station": rows,
    }
    out_path = RESULTS_DIR / "timestral_ablation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Archived NWP Median Comparison (30 stations) ===")
    all_models = [
        ("gr6j_cemaneige", base_summary["overall"]["nwp"]["gr6j_cemaneige"]),
        ("gr6j_assimilated", base_summary["overall"]["nwp"]["gr6j_assimilated"]),
        ("timestral_28m_zs", base_summary["overall"]["nwp"]["timestral_28m_zs"]),
        ("timestral_28m_log_zs", overall["nwp"]["timestral_28m_log_zs"]),
        ("timestral_28m_hydro_zs", overall["nwp"]["timestral_28m_hydro_zs"]),
        ("timestral_28m_adapted", base_summary["overall"]["nwp"]["timestral_28m_adapted"]),
        ("regional_lstm", base_summary["overall"]["nwp"]["regional_lstm"]),
        ("hybrid_gr6j_residual", base_summary["overall"]["nwp"]["hybrid_gr6j_residual"]),
    ]
    print(f"{'Model':<24} {'KGE':>6} {'NSE':>6} {'logNSE':>7} {'MAE':>6} {'CRPS':>6} {'Cov80':>6} {'LowKGE':>7} {'HighKGE':>8}")
    for name, m in all_models:
        print(
            f"{name:<24} {m['kge_median']:>6.3f} {m['nse_median']:>6.3f} {m['log_nse_median']:>7.3f} "
            f"{m['mae_median']:>6.3f} {m['crps_median']:>6.3f} {m['coverage_80_median']:>6.2f} "
            f"{m['low_kge_median']:>7.3f} {m['high_kge_median']:>8.3f}"
        )

    print("\n=== Observed Weather Median KGE ===")
    for name, m in [
        ("timestral_28m_zs", base_summary["overall"]["observed"]["timestral_28m_zs"]),
        ("timestral_28m_log_zs", overall["observed"]["timestral_28m_log_zs"]),
        ("timestral_28m_hydro_zs", overall["observed"]["timestral_28m_hydro_zs"]),
        ("timestral_28m_adapted", base_summary["overall"]["observed"]["timestral_28m_adapted"]),
        ("regional_lstm", base_summary["overall"]["observed"]["regional_lstm"]),
    ]:
        print(f"  {name:<24} KGE={m['kge_median']:.3f}  LowKGE={m['low_kge_median']:.3f}  CRPS={m['crps_median']:.3f}")

    print("\n=== Per Regime Median KGE (Archived NWP) ===")
    for regime in regimes:
        b = base_summary["by_regime"]["nwp"][regime]
        l_k = by_regime["nwp"][regime]["timestral_28m_log_zs"]["kge_median"]
        h_k = by_regime["nwp"][regime]["timestral_28m_hydro_zs"]["kge_median"]
        print(
            f"  {regime:<18} zs={b['timestral_28m_zs']['kge_median']:.3f} "
            f"log_zs={l_k:.3f} hydro_zs={h_k:.3f} "
            f"adapt={b['timestral_28m_adapted']['kge_median']:.3f} "
            f"lstm={b['regional_lstm']['kge_median']:.3f} "
            f"gr6j={b['gr6j_cemaneige']['kge_median']:.3f}"
        )

    print("\n=== Head to Head Wins (Archived NWP KGE) ===")
    for variant, refs in wins.items():
        print(f"  {variant}: {refs}")
    print(f"\nSaved ablation results to {out_path} in {out['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
