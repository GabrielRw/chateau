"""Evaluate regional_lstm_200.pt on the 30 benchmark basins and append it to summary.json & per_station.csv.

Keeps all 8 existing models 100% untouched. Safe to re run (replaces any prior regional_lstm_200 rows).

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.promote_regional_200
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from benchmark.multi_basin import dataset, metrics, protocol
from benchmark.multi_basin.train_regional_200 import _extract_obs_windows
from model.hydro import RegionalLSTMForecaster

BENCHMARK_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
RESULTS_DIR = BENCHMARK_DIR / "results"
SUMMARY_PATH = RESULTS_DIR / "summary.json"
PER_STATION_PATH = RESULTS_DIR / "per_station.csv"

MODEL_KEY = "regional_lstm_200"
SUMMARY_METRICS = (
    "kge",
    "nse",
    "log_nse",
    "mae",
    "rmse",
    "crps",
    "coverage_80",
    "peak_timing_mae_days",
    "low_kge",
    "low_mae",
    "high_kge",
    "high_mae",
)


def _agg(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in SUMMARY_METRICS:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        if vals:
            out[f"{k}_median"] = round(float(np.median(vals)), 4)
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        else:
            out[f"{k}_median"] = None
            out[f"{k}_mean"] = None
    return out


def main() -> None:
    torch.backends.mkldnn.enabled = False
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = RegionalLSTMForecaster.load(ARTIFACTS_DIR / "regional_lstm_200.pt")
    manifest = dataset.load_manifest()
    test_issues = protocol.test_issue_dates()

    csv_df = pd.read_csv(PER_STATION_PATH)
    csv_cols = list(csv_df.columns)
    csv_df = csv_df[csv_df["model"] != MODEL_KEY].copy()

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    new_rows: list[dict[str, Any]] = []

    for mode in ("nwp", "observed"):
        mode_rows: list[dict[str, Any]] = []
        for meta in manifest:
            sid = str(meta["station_id"])
            df = dataset.load_station_data(sid)
            pred = model.predict(
                df, meta, test_issues, horizon=protocol.HORIZON, weather_mode=mode, device=device
            )
            y_true = _extract_obs_windows(df, test_issues, protocol.HORIZON)
            sc = metrics.evaluate_forecasts(
                y_true,
                pred["p10"],
                pred["p50"],
                pred["p90"],
                q20=float(meta["q20_train"]),
                q90=float(meta["q90_train"]),
            )
            row: dict[str, Any] = {
                "weather_mode": mode,
                "model": MODEL_KEY,
                "station_id": sid,
                "regime": meta.get("regime", "unknown"),
            }
            for col in csv_cols:
                if col not in row:
                    row[col] = sc.get(col)
            mode_rows.append(row)
            new_rows.append(row)

        summary["overall"][mode][MODEL_KEY] = _agg(mode_rows)
        by_reg: dict[str, list[dict[str, Any]]] = {}
        for r in mode_rows:
            by_reg.setdefault(str(r["regime"]), []).append(r)
        for reg, rlist in by_reg.items():
            summary["by_regime"][mode].setdefault(reg, {})[MODEL_KEY] = _agg(rlist)

    if MODEL_KEY not in summary.get("models", []):
        summary["models"].append(MODEL_KEY)

    updated_csv = pd.concat([csv_df, pd.DataFrame(new_rows)[csv_cols]], ignore_index=True)
    updated_csv.to_csv(PER_STATION_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Promoted {MODEL_KEY} -> NWP KGE={summary['overall']['nwp'][MODEL_KEY]['kge_median']}, "
        f"low_KGE={summary['overall']['nwp'][MODEL_KEY]['low_kge_median']}, "
        f"CRPS={summary['overall']['nwp'][MODEL_KEY]['crps_median']}, "
        f"Obs KGE={summary['overall']['observed'][MODEL_KEY]['kge_median']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
