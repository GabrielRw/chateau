"""Compute INRAE hydrological diagnostics: Flow Duration Curves (FDC) & Drought Reliability / BSS.

Evaluates regional_lstm_200.pt on:
  - 30 benchmark stations (2022 to 2025, archived NWP), compared with GR6J CemaNeige
  - 40 cached unseen PUB stations (datasets/multi_basin_pub/, 2022 to 2025, observed weather)

Writes compact JSON to:
  benchmark/multi_basin/results/hydro_diagnostics.json

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.compute_diagnostics
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from benchmark.multi_basin import dataset, metrics, protocol
from benchmark.multi_basin.train_regional_200 import _extract_obs_windows
from model.hydro import RegionalLSTMForecaster

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
HYDRO_PATH = RESULTS_DIR / "backtest_hydrographs.csv.gz"
PUB_CACHE_DIR = REPO_ROOT / "datasets" / "multi_basin_pub"
PUB_EVAL_PATH = RESULTS_DIR / "zero_shot_pub_eval.json"
OUT_PATH = RESULTS_DIR / "hydro_diagnostics.json"

EXCEEDANCE_PCTS: tuple[int, ...] = (1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95, 99)
BIN_EDGES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
LOG_SHIFT = 0.01
Z_90 = 1.2815515655446004


def _split_normal_cdf_below(
    thresh: float,
    p10: float,
    p50: float,
    p90: float,
) -> float:
    """Compute P(Q <= thresh) via split normal CDF in log(Q + 0.01) space."""
    lt = math.log(max(thresh, 0.0) + LOG_SHIFT)
    l10 = math.log(max(p10, 0.0) + LOG_SHIFT)
    l50 = math.log(max(p50, 0.0) + LOG_SHIFT)
    l90 = math.log(max(p90, 0.0) + LOG_SHIFT)
    if lt <= l50:
        sig = max((l50 - l10) / Z_90, 1e-6)
        return float(norm.cdf((lt - l50) / sig))
    sig = max((l90 - l50) / Z_90, 1e-6)
    return float(norm.cdf((lt - l50) / sig))


def _compute_reliability_block(
    preds_by_sid: dict[str, dict[str, np.ndarray]],
    metas_by_sid: dict[str, dict[str, Any]],
    issue_dates: list,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level_name, q_idx in (("crise_q05", 0), ("ar_q10", 1)):
        level_out: dict[str, Any] = {}
        for lead_label, h_idx in (("+1d", 0), ("+7d", 6), ("+14d", 13)):
            probs_list: list[float] = []
            evts_list: list[float] = []
            for sid, arrs in preds_by_sid.items():
                mq = metas_by_sid[sid].get("monthly_q") or {}
                yt = arrs["y_true"]
                q10, q50, q90 = arrs["p10"], arrs["p50"], arrs["p90"]
                for i, issued in enumerate(issue_dates):
                    td = pd.Timestamp(issued) + pd.Timedelta(days=h_idx + 1)
                    mv = mq.get(str(td.month))
                    if not mv or len(mv) < 2:
                        continue
                    o = float(yt[i, h_idx])
                    p10 = float(q10[i, h_idx])
                    p50 = float(q50[i, h_idx])
                    p90 = float(q90[i, h_idx])
                    if not (math.isfinite(o) and math.isfinite(p10) and math.isfinite(p50) and math.isfinite(p90)):
                        continue
                    thresh = float(mv[q_idx])
                    probs_list.append(_split_normal_cdf_below(thresh, p10, p50, p90))
                    evts_list.append(1.0 if o <= thresh else 0.0)
            if not probs_list:
                continue
            p_arr = np.asarray(probs_list, dtype=np.float64)
            e_arr = np.asarray(evts_list, dtype=np.float64)
            bs = float(np.mean((p_arr - e_arr) ** 2))
            p_bar = float(np.mean(e_arr))
            bs_clim = p_bar * (1.0 - p_bar)
            bss = 1.0 - bs / bs_clim if bs_clim > 1e-8 else float("nan")
            bins: list[dict[str, Any]] = []
            for bi in range(len(BIN_EDGES) - 1):
                lo, hi = BIN_EDGES[bi], BIN_EDGES[bi + 1]
                if bi < len(BIN_EDGES) - 2:
                    mask = (p_arr >= lo) & (p_arr < hi)
                else:
                    mask = (p_arr >= lo) & (p_arr <= hi)
                cnt = int(mask.sum())
                bins.append(
                    {
                        "bin_label": f"{int(lo*100)} to {int(hi*100)}%",
                        "mean_pred": round(float(np.mean(p_arr[mask])), 4) if cnt > 0 else None,
                        "obs_freq": round(float(np.mean(e_arr[mask])), 4) if cnt > 0 else None,
                        "count": cnt,
                    }
                )
            level_out[lead_label] = {
                "brier_score": round(bs, 4),
                "brier_clim": round(bs_clim, 4),
                "bss": round(bss, 4) if math.isfinite(bss) else None,
                "n_samples": int(len(p_arr)),
                "event_rate": round(p_bar, 4),
                "bins": bins,
            }
        out[level_name] = level_out
    return out


def _kge_sqrt(obs: np.ndarray, sim: np.ndarray) -> float:
    o = np.asarray(obs, dtype=np.float64).ravel()
    s = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(o) & np.isfinite(s)
    if mask.sum() < 2:
        return float("nan")
    return float(metrics.kge(np.sqrt(np.maximum(o[mask], 0.0)), np.sqrt(np.maximum(s[mask], 0.0))))


def _fdc_values(arr: np.ndarray) -> list[float | None]:
    vals = np.asarray(arr, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals) & (vals >= 0.0)]
    if vals.size < 10:
        return [None] * len(EXCEEDANCE_PCTS)
    # Exceedance probability p% corresponds to the (100 - p) percentile
    q_levels = [100 - p for p in EXCEEDANCE_PCTS]
    qs = np.percentile(vals, q_levels)
    return [round(float(x), 3) for x in qs]


def main() -> None:
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    all_by_id = {s["station_id"]: s for s in json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))}
    manifest = dataset.load_manifest()
    test_issues = protocol.test_issue_dates()

    # Load full backtest_hydrographs.csv.gz for FDC, KGE(sqrt), and 2022 drought vs 2024 wet stress test
    hydro_models = (
        "gr6j_cemaneige",
        "gr6j_assimilated",
        "timestral_28m_seq_more_win_no_noise",
        "regional_lstm",
        "hybrid_gr6j_residual",
        "ensemble_3fam_global",
    )
    use_cols = ["station_id", "issued_at", "target_date", "observed"] + [f"{m}_p50" for m in hydro_models]
    hydro_df = pd.read_csv(HYDRO_PATH, usecols=use_cols)
    hydro_df["target_ts"] = pd.to_datetime(hydro_df["target_date"])

    b30_preds: dict[str, dict[str, np.ndarray]] = {}
    b30_metas: dict[str, dict[str, Any]] = {}
    fdc_by_station: dict[str, dict[str, list[float | None]]] = {}
    kge_sqrt_lists: dict[str, list[float]] = {m: [] for m in (*hydro_models, "regional_lstm_200")}
    stress_models = ("regional_lstm_200", "ensemble_3fam_global", "gr6j_assimilated", "gr6j_cemaneige")
    stress_raw: dict[str, dict[str, dict[str, list[float]]]] = {
        p: {m: {"kge": [], "kge_sqrt": [], "mae": []} for m in stress_models}
        for p in ("drought_2022", "wet_2024")
    }

    print(f"Computing FDC, reliability/BSS, KGE(sqrt), and stress test on 30 stations ({device})...", flush=True)
    for m in manifest:
        sid = str(m["station_id"])
        meta = dict(m)
        if not meta.get("monthly_q") and sid in all_by_id:
            meta["monthly_q"] = all_by_id[sid].get("monthly_q")
        b30_metas[sid] = meta
        df = dataset.load_station_data(sid)
        pred = model.predict(df, meta, test_issues, horizon=protocol.HORIZON, weather_mode="nwp", device=device)
        y_true = _extract_obs_windows(df, test_issues, protocol.HORIZON)
        b30_preds[sid] = {"y_true": y_true, "p10": pred["p10"], "p50": pred["p50"], "p90": pred["p90"]}

        sub_h = hydro_df[hydro_df["station_id"] == sid]
        fdc_entry: dict[str, list[float | None]] = {
            "obs": _fdc_values(y_true),
            "regional_lstm_200": _fdc_values(pred["p50"]),
        }
        for hm in hydro_models:
            fdc_entry[hm] = _fdc_values(sub_h[f"{hm}_p50"].to_numpy(dtype=np.float64))
        fdc_by_station[sid] = fdc_entry

        kge_sqrt_lists["regional_lstm_200"].append(_kge_sqrt(y_true, pred["p50"]))
        obs_h = sub_h["observed"].to_numpy(dtype=np.float64)
        for hm in hydro_models:
            kge_sqrt_lists[hm].append(_kge_sqrt(obs_h, sub_h[f"{hm}_p50"].to_numpy(dtype=np.float64)))

        # Build aligned DataFrame for regional_lstm_200 to slice drought_2022 and wet_2024 identically
        td_rows = []
        for i, iss in enumerate(test_issues):
            for h in range(protocol.HORIZON):
                td_rows.append(
                    (pd.Timestamp(iss) + pd.Timedelta(days=h + 1), float(y_true[i, h]), float(pred["p50"][i, h]))
                )
        l200_df = pd.DataFrame(td_rows, columns=["target_ts", "observed", "pred"])
        for pname, start_s, end_s in (
            ("drought_2022", "2022-06-01", "2022-10-31"),
            ("wet_2024", "2024-01-01", "2024-12-31"),
        ):
            s_l = l200_df[(l200_df["target_ts"] >= start_s) & (l200_df["target_ts"] <= end_s)]
            if len(s_l) >= 10:
                stress_raw[pname]["regional_lstm_200"]["kge"].append(metrics.kge(s_l["observed"], s_l["pred"]))
                stress_raw[pname]["regional_lstm_200"]["kge_sqrt"].append(_kge_sqrt(s_l["observed"].to_numpy(), s_l["pred"].to_numpy()))
                stress_raw[pname]["regional_lstm_200"]["mae"].append(metrics.mae(s_l["observed"], s_l["pred"]))
            s_h = sub_h[(sub_h["target_ts"] >= start_s) & (sub_h["target_ts"] <= end_s)]
            if len(s_h) >= 10:
                o_s = s_h["observed"].to_numpy(dtype=np.float64)
                for sm in ("ensemble_3fam_global", "gr6j_assimilated", "gr6j_cemaneige"):
                    p_s = s_h[f"{sm}_p50"].to_numpy(dtype=np.float64)
                    stress_raw[pname][sm]["kge"].append(metrics.kge(o_s, p_s))
                    stress_raw[pname][sm]["kge_sqrt"].append(_kge_sqrt(o_s, p_s))
                    stress_raw[pname][sm]["mae"].append(metrics.mae(o_s, p_s))

    def _med(vals: list[float]) -> float | None:
        fin = [v for v in vals if math.isfinite(v)]
        return round(float(np.median(fin)), 4) if fin else None

    kge_sqrt_by_model = {m: _med(v) for m, v in kge_sqrt_lists.items()}
    climate_stress_test = {
        pname: {
            sm: {
                "kge": _med(stress_raw[pname][sm]["kge"]),
                "kge_sqrt": _med(stress_raw[pname][sm]["kge_sqrt"]),
                "mae": _med(stress_raw[pname][sm]["mae"]),
            }
            for sm in stress_models
        }
        for pname in ("drought_2022", "wet_2024")
    }

    reliability: dict[str, Any] = {
        "bench30_nwp": _compute_reliability_block(b30_preds, b30_metas, test_issues),
    }

    # Optional PUB 40 reliability using cached local CSVs
    if PUB_EVAL_PATH.is_file() and PUB_CACHE_DIR.is_dir():
        pub_eval = json.loads(PUB_EVAL_PATH.read_text(encoding="utf-8"))
        pub_sids = [r["station_id"] for r in (pub_eval.get("per_station_regional_lstm_200") or [])]
        pub_preds: dict[str, dict[str, np.ndarray]] = {}
        pub_metas: dict[str, dict[str, Any]] = {}
        for sid in pub_sids:
            csv_p = PUB_CACHE_DIR / f"{sid}.csv"
            if not csv_p.is_file() or sid not in all_by_id:
                continue
            meta = all_by_id[sid]
            df = pd.read_csv(csv_p, index_col=0, parse_dates=True)
            pred = model.predict(df, meta, test_issues, horizon=protocol.HORIZON, weather_mode="observed", device=device)
            y_true = _extract_obs_windows(df, test_issues, protocol.HORIZON)
            pub_preds[sid] = {"y_true": y_true, "p10": pred["p10"], "p50": pred["p50"], "p90": pred["p90"]}
            pub_metas[sid] = meta
        if pub_preds:
            print(f"Computing reliability/BSS on {len(pub_preds)} unseen PUB stations...", flush=True)
            reliability["pub40_obs"] = _compute_reliability_block(pub_preds, pub_metas, test_issues)

    report = {
        "checkpoint": "regional_lstm_200.pt",
        "test_window": f"{protocol.TEST_START} to {protocol.TEST_END}",
        "exceedance_pcts": list(EXCEEDANCE_PCTS),
        "reliability": reliability,
        "kge_sqrt_by_model": kge_sqrt_by_model,
        "climate_stress_test": climate_stress_test,
        "fdc_by_station": fdc_by_station,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)
    print("  KGE(sqrt) 30 basins NWP:", kge_sqrt_by_model)
    print("  Climate stress test:", json.dumps(climate_stress_test))
    for cohort, cdata in reliability.items():
        print(f"  [{cohort}] Crise Q05 BSS:", {k: v["bss"] for k, v in cdata["crise_q05"].items()})
        print(f"  [{cohort}] AR+   Q10 BSS:", {k: v["bss"] for k, v in cdata["ar_q10"].items()})


if __name__ == "__main__":
    main()
