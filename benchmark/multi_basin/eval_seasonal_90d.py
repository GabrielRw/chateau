"""Evaluate 90 day seasonal ESP (11 historical climate years) vs DOY climatology.

Evaluates regional_lstm_200.pt across all 30 stratified CAMELS-FR benchmark
stations and 12 quarterly issue dates (2022-06-01 through 2025-03-01).
For days 1 to 14, uses actual weather (proxy for NWP); for days 15 to 90,
runs autoregressive batched ESP across 2011 to 2021 climate scenarios from
esp_climate_grid_11yr.npz.

Saves results to benchmark/multi_basin/results/seasonal_90d_eval.json.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.eval_seasonal_90d
"""

from __future__ import annotations

import gzip
import json
import math
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from benchmark.multi_basin import dataset, metrics
from benchmark.multi_basin.seasonal_90d import (
    ESP_GRID_PATH,
    ESP_YEARS,
    HORIZON_90D,
    NWP_DAYS,
    _prepare_station_esp_inputs,
    load_esp_climate_grid,
    rollout_90d_esp_batch,
)
from model.hydro import RegionalLSTMForecaster

BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
OUT_PATH = RESULTS_DIR / "seasonal_90d_eval.json"
BT_90D_PATH = RESULTS_DIR / "backtest_seasonal_90d.json.gz"

ISSUE_DATES: list[date] = [
    date(2022, 6, 1),
    date(2022, 9, 1),
    date(2022, 12, 1),
    date(2023, 3, 1),
    date(2023, 6, 1),
    date(2023, 9, 1),
    date(2023, 12, 1),
    date(2024, 3, 1),
    date(2024, 6, 1),
    date(2024, 9, 1),
    date(2024, 12, 1),
    date(2025, 3, 1),
]

LEAD_BUCKETS: tuple[tuple[str, slice], ...] = (
    ("1 to 14d", slice(0, 14)),
    ("15 to 30d", slice(14, 30)),
    ("31 to 60d", slice(30, 60)),
    ("61 to 90d", slice(60, 90)),
)


def main() -> None:
    t0 = time.perf_counter()
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    grid = load_esp_climate_grid(ESP_GRID_PATH)
    model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    manifest = dataset.load_manifest()

    items: list[tuple[str, dict[str, Any]]] = []
    meta_records: dict[str, dict[str, Any]] = {}
    doy_clims: dict[str, dict[str, pd.Series]] = {}

    for meta in manifest:
        sid = meta["station_id"]
        df = dataset.load_station_data(sid)
        train_flow = df.loc["2012-01-01":"2019-12-31", "flow_m3s"]
        doy_clims[sid] = {
            "p10": train_flow.groupby(train_flow.index.day_of_year).quantile(0.10),
            "p50": train_flow.groupby(train_flow.index.day_of_year).median(),
            "p90": train_flow.groupby(train_flow.index.day_of_year).quantile(0.90),
            "fallback": float(train_flow.median()),
        }

        for issued in ISSUE_DATES:
            fut_idx = pd.date_range(pd.Timestamp(issued) + pd.Timedelta(days=1), periods=HORIZON_90D, freq="D")
            y_true = df["flow_m3s"].reindex(fut_idx).to_numpy(dtype=np.float64)
            if np.isnan(y_true).mean() > 0.25:
                continue

            # Proxy days 1..14 NWP with observed weather in this diagnostic ESP evaluation
            w_df = df.copy()
            w_df["precip_nwp"] = w_df["precip_obs"]
            w_df["temp_nwp"] = w_df["temp_obs"]

            out_nwp = model.predict(w_df, meta, [issued], horizon=NWP_DAYS, weather_mode="observed", device=device)
            nwp_tuple = (out_nwp["p10"][0], out_nwp["p50"][0], out_nwp["p90"][0])
            item = _prepare_station_esp_inputs(
                model, w_df, meta, issued, grid, nwp_p10_p50_p90=nwp_tuple
            )
            if item is None:
                continue

            key = f"{sid}__{issued.isoformat()}"
            items.append((key, item))
            meta_records[key] = {
                "sid": sid,
                "regime": meta.get("regime", "unknown"),
                "y_true": y_true,
                "fut_idx": fut_idx,
            }

    print(f"Prepared {len(items)} station x issue date 90d ESP cases; rolling out on {device}...", flush=True)
    rollouts = rollout_90d_esp_batch(model, items, device=device, batch_size=512)

    by_station: dict[str, dict[str, list[np.ndarray]]] = {}
    windows_out: dict[str, dict[str, Any]] = {}

    def _r2(arr: np.ndarray) -> list[float | None]:
        out: list[float | None] = []
        for x in arr:
            fx = float(x)
            out.append(round(fx, 2) if math.isfinite(fx) else None)
        return out

    for key, rec in meta_records.items():
        if key not in rollouts:
            continue
        sid = rec["sid"]
        issued_iso = key.split("__", 1)[1]
        res = rollouts[key]
        cl = doy_clims[sid]
        fb = cl["fallback"]
        c10 = np.array([float(cl["p10"].get(d.day_of_year, fb)) for d in rec["fut_idx"]])
        c50 = np.array([float(cl["p50"].get(d.day_of_year, fb)) for d in rec["fut_idx"]])
        c90 = np.array([float(cl["p90"].get(d.day_of_year, fb)) for d in rec["fut_idx"]])

        w_entry = windows_out.setdefault(
            issued_iso,
            {
                "forecast_dates": [d.date().isoformat() for d in rec["fut_idx"]],
                "stations": {},
            },
        )
        w_entry["stations"][sid] = {
            "obs": _r2(rec["y_true"]),
            "p10": _r2(res["p10"]),
            "p50": _r2(res["p50"]),
            "p90": _r2(res["p90"]),
            "clim_p50": _r2(c50),
        }

        d = by_station.setdefault(
            sid,
            {"o": [], "e10": [], "e50": [], "e90": [], "c10": [], "c50": [], "c90": []},
        )
        d["o"].append(rec["y_true"])
        d["e10"].append(res["p10"])
        d["e50"].append(res["p50"])
        d["e90"].append(res["p90"])
        d["c10"].append(c10)
        d["c50"].append(c50)
        d["c90"].append(c90)

    overall_rows: list[dict[str, float]] = []
    lead_stats: dict[str, dict[str, list[float]]] = {
        b: {"esp_mae": [], "clim_mae": [], "esp_crps": [], "clim_crps": [], "esp_kge": [], "clim_kge": [], "esp_cov80": []}
        for b, _ in LEAD_BUCKETS
    }
    for sid, d in by_station.items():
        O = np.stack(d["o"])
        E10, E50, E90 = np.stack(d["e10"]), np.stack(d["e50"]), np.stack(d["e90"])
        C10, C50, C90 = np.stack(d["c10"]), np.stack(d["c50"]), np.stack(d["c90"])
        valid = np.isfinite(O) & np.isfinite(E50)
        bias = float(np.mean(E50[valid]) / np.mean(O[valid])) if np.any(valid) else float("nan")
        overall_rows.append(
            {
                "esp_kge": metrics.kge(O, E50),
                "clim_kge": metrics.kge(O, C50),
                "esp_mae": metrics.mae(O, E50),
                "clim_mae": metrics.mae(O, C50),
                "esp_crps": metrics.quantile_crps(O, E10, E50, E90),
                "clim_crps": metrics.quantile_crps(O, C10, C50, C90),
                "esp_cov80": metrics.coverage_80(O, E10, E90),
                "bias_ratio": bias,
            }
        )
        for label, sl in LEAD_BUCKETS:
            ls = lead_stats[label]
            ls["esp_mae"].append(metrics.mae(O[:, sl], E50[:, sl]))
            ls["clim_mae"].append(metrics.mae(O[:, sl], C50[:, sl]))
            ls["esp_crps"].append(metrics.quantile_crps(O[:, sl], E10[:, sl], E50[:, sl], E90[:, sl]))
            ls["clim_crps"].append(metrics.quantile_crps(O[:, sl], C10[:, sl], C50[:, sl], C90[:, sl]))
            ls["esp_kge"].append(metrics.kge(O[:, sl], E50[:, sl]))
            ls["clim_kge"].append(metrics.kge(O[:, sl], C50[:, sl]))
            ls["esp_cov80"].append(metrics.coverage_80(O[:, sl], E10[:, sl], E90[:, sl]))

    def _med(vals: list[float]) -> float:
        return round(float(np.nanmedian(vals)), 4)

    esp_crps_med = _med([r["esp_crps"] for r in overall_rows])
    clim_crps_med = _med([r["clim_crps"] for r in overall_rows])
    overall = {
        "esp_kge_median": _med([r["esp_kge"] for r in overall_rows]),
        "clim_kge_median": _med([r["clim_kge"] for r in overall_rows]),
        "esp_mae_median": _med([r["esp_mae"] for r in overall_rows]),
        "clim_mae_median": _med([r["clim_mae"] for r in overall_rows]),
        "esp_crps_median": esp_crps_med,
        "clim_crps_median": clim_crps_med,
        "crpss_vs_clim": round(1.0 - esp_crps_med / max(clim_crps_med, 1e-6), 4),
        "esp_coverage_80_median": _med([r["esp_cov80"] for r in overall_rows]),
        "esp_bias_ratio_median": _med([r["bias_ratio"] for r in overall_rows]),
    }
    by_lead: dict[str, dict[str, float]] = {}
    for label, _ in LEAD_BUCKETS:
        ls = lead_stats[label]
        ec = _med(ls["esp_crps"])
        cc = _med(ls["clim_crps"])
        by_lead[label] = {
            "esp_kge": _med(ls["esp_kge"]),
            "clim_kge": _med(ls["clim_kge"]),
            "esp_mae": _med(ls["esp_mae"]),
            "clim_mae": _med(ls["clim_mae"]),
            "esp_crps": ec,
            "clim_crps": cc,
            "crpss": round(1.0 - ec / max(cc, 1e-6), 4),
            "esp_coverage_80": _med(ls["esp_cov80"]),
        }

    report = {
        "n_stations": len(by_station),
        "n_issue_dates": len(ISSUE_DATES),
        "esp_years": list(ESP_YEARS),
        "checkpoint": "regional_lstm_200.pt",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "overall": overall,
        "by_lead_bucket": by_lead,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    bt_payload = {
        "horizon_days": HORIZON_90D,
        "nwp_days": NWP_DAYS,
        "esp_years": list(ESP_YEARS),
        "checkpoint": "regional_lstm_200.pt",
        "issue_dates": sorted(windows_out.keys()),
        "windows": {k: windows_out[k] for k in sorted(windows_out.keys())},
    }
    bt_raw = (json.dumps(bt_payload, separators=(",", ":")) + "\n").encode("utf-8")
    BT_90D_PATH.write_bytes(gzip.compress(bt_raw, compresslevel=9))
    print(
        f"Saved {BT_90D_PATH} ({BT_90D_PATH.stat().st_size / 1024:.1f} KB gz) | "
        f"{len(bt_payload['issue_dates'])} quarterly issue dates.",
        flush=True,
    )

    print("\n=== 90 DAY SEASONAL ESP BACKTEST (30 basins, 12 quarterly issues, 2022 to 2025) ===")
    print(json.dumps(overall, indent=2))
    print("\n=== BY LEAD BUCKET ===")
    for label, s in by_lead.items():
        print(
            f"  {label:10s} | KGE: {s['esp_kge']:.3f} vs clim {s['clim_kge']:.3f}"
            f" | CRPS: {s['esp_crps']:.3f} vs {s['clim_crps']:.3f} (CRPSS={s['crpss']:+.3f})"
            f" | cov80={s['esp_coverage_80']*100:.1f}%"
        )
    print(f"\nSaved {OUT_PATH} in {report['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
