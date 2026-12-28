"""Compute empirical 2012 to 2019 low flow percentile thresholds for stations_30.json.

Strictly uses observed daily flow_m3s inside 2012-01-01 to 2019-12-31 so no
validation or test period information leaks into the PREMHYCE style drought
status thresholds:
  - q05_train: Crise proxy (5th percentile)
  - q10_train: Alerte Renforcee proxy (10th percentile)
  - q15_train: Alerte proxy (15th percentile)
  - q25_train: Vigilance proxy (25th percentile)

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.compute_drought_thresholds
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.multi_basin import dataset, protocol

STATIONS_PATH = Path(__file__).with_name("stations_30.json")


def main() -> None:
    stations = json.loads(STATIONS_PATH.read_text(encoding="utf-8"))
    for entry in stations:
        sid = entry["station_id"]
        df = dataset.load_station_data(sid)
        train_slice = df.loc[protocol.TRAIN_START : protocol.TRAIN_END, "flow_m3s"]
        vals = train_slice.to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 100:
            raise ValueError(f"Insufficient training flow observations for {sid}: {len(vals)}")
        entry["q05_train"] = round(float(np.quantile(vals, 0.05)), 6)
        entry["q10_train"] = round(float(np.quantile(vals, 0.10)), 6)
        entry["q15_train"] = round(float(np.quantile(vals, 0.15)), 6)
        entry["q25_train"] = round(float(np.quantile(vals, 0.25)), 6)
        assert (
            0.0
            <= entry["q05_train"]
            <= entry["q10_train"]
            <= entry["q15_train"]
            <= float(entry["q20_train"])
            <= entry["q25_train"]
        ), f"Non monotonic thresholds for {sid}"

    STATIONS_PATH.write_text(json.dumps(stations, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {len(stations)} stations in {STATIONS_PATH} with q05/q10/q15/q25 thresholds.")


if __name__ == "__main__":
    main()
