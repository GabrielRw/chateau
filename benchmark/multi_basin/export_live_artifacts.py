"""Export compact live inference artifacts for the 30 basin daily forecast workflow.

Bundles:
  1. benchmark/multi_basin/artifacts/gr6j_params_30.json
  2. benchmark/multi_basin/artifacts/regional_lstm_30.pt
  3. benchmark/multi_basin/artifacts/hybrid_gr6j_30.pt

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.export_live_artifacts
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark.multi_basin import baselines, dataset, protocol
from benchmark.multi_basin.run_benchmark import (
    _concat_sample_dicts,
    _extract_tabular_inputs,
)
from model.hydro import (
    HybridResidualForecaster,
    RegionalLSTMForecaster,
    build_tabular_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"
ARTIFACTS_DIR = Path(__file__).with_name("artifacts")


def _load_gr6j_params_bundle(sids: list[str]) -> dict[str, dict[str, Any]]:
    bundle: dict[str, dict[str, Any]] = {}
    for sid in sids:
        path = CACHE_DIR / f"mb_gr6j_{sid}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing calibrated GR6J cache file: {path}. Run run_benchmark first."
            )
        bundle[sid] = json.loads(path.read_text(encoding="utf-8"))
    return bundle


def _load_or_compute_gr6j_val(
    sid: str,
    df,
    meta: dict[str, Any],
    pdict: dict[str, Any],
    val_issues: list,
) -> dict[str, np.ndarray]:
    cache_path = CACHE_DIR / f"mb_gr6j_preds_{sid}_val_observed.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        if "p50" in data and data["p50"].shape == (len(val_issues), protocol.HORIZON):
            p50 = data["p50"]
            return {
                "p10": data["p10"] if "p10" in data else p50,
                "p50": p50,
                "p90": data["p90"] if "p90" in data else p50,
            }
    return baselines.forecast_gr6j(
        df,
        meta,
        pdict,
        val_issues,
        protocol.HORIZON,
        weather_mode="observed",
        assimilate=False,
    )


def main() -> None:
    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = dataset.load_manifest()
    metas = {m["station_id"]: m for m in manifest}
    sids = [m["station_id"] for m in manifest]
    frames = {sid: dataset.load_station_data(sid) for sid in sids}

    # 1. Bundle all 30 calibrated GR6J-CemaNeige parameter dicts.
    gr6j_bundle = _load_gr6j_params_bundle(sids)
    gr6j_out = ARTIFACTS_DIR / "gr6j_params_30.json"
    gr6j_out.write_text(json.dumps(gr6j_bundle, indent=2) + "\n", encoding="utf-8")
    print(f"[1/3] Wrote {gr6j_out} ({gr6j_out.stat().st_size / 1024:.1f} KB)", flush=True)

    # 2. Train and save RegionalLSTMForecaster (exact benchmark hyperparameters).
    lstm_out = ARTIFACTS_DIR / "regional_lstm_30.pt"
    if lstm_out.is_file():
        print(f"[2/3] Reusing existing {lstm_out} ({lstm_out.stat().st_size / 1024:.1f} KB)", flush=True)
    else:
        print(f"[2/3] Training RegionalLSTMForecaster on {device} (epochs=20, seed=42)...", flush=True)
        lstm = RegionalLSTMForecaster(
            hidden_size=128,
            num_layers=2,
            dropout=0.15,
            seq_len=180,
            horizon=protocol.HORIZON,
        )
        lstm_hist = lstm.fit(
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
        lstm.save(lstm_out)
        print(
            f"  Saved {lstm_out} ({lstm_out.stat().st_size / 1024:.1f} KB) | {lstm_hist}",
            flush=True,
        )

    # 3. Train and save HybridResidualForecaster on GR6J + hydrological features.
    print(f"[3/3] Training HybridResidualForecaster on {device} (epochs=35, seed=42)...", flush=True)
    train_issues_gr6j = protocol.issue_dates("2012-06-01", protocol.TRAIN_END, step_days=21)
    val_issues = protocol.val_issue_dates()

    hyb_train_list: list[dict[str, np.ndarray]] = []
    hyb_val_list: list[dict[str, np.ndarray]] = []
    for sid in sids:
        df, meta, pdict = frames[sid], metas[sid], gr6j_bundle[sid]
        gr6j_train = baselines.forecast_gr6j(
            df, meta, pdict, train_issues_gr6j, protocol.HORIZON,
            weather_mode="observed", assimilate=False,
        )
        gr6j_val = _load_or_compute_gr6j_val(sid, df, meta, pdict, val_issues)

        ti = _extract_tabular_inputs(
            df, meta, gr6j_train, train_issues_gr6j, protocol.HORIZON,
            weather_mode="observed", include_y=True,
        )
        hyb_train_list.append(build_tabular_samples(
            gr6j_train["p50"], ti["base_at_t0"], ti["obs_at_t0"], ti["past7_residual"],
            ti["future_dyn"], ti["upstream_at_t0"], ti["static_vec"], ti["q_mean"], ti["y_true"],
        ))
        vi = _extract_tabular_inputs(
            df, meta, gr6j_val, val_issues, protocol.HORIZON,
            weather_mode="observed", include_y=True,
        )
        hyb_val_list.append(build_tabular_samples(
            gr6j_val["p50"], vi["base_at_t0"], vi["obs_at_t0"], vi["past7_residual"],
            vi["future_dyn"], vi["upstream_at_t0"], vi["static_vec"], vi["q_mean"], vi["y_true"],
        ))

    hybrid = HybridResidualForecaster()
    hyb_hist = hybrid.fit(
        _concat_sample_dicts(hyb_train_list),
        _concat_sample_dicts(hyb_val_list),
        epochs=35,
        batch_size=512,
        device=device,
        seed=42,
    )
    hyb_out = ARTIFACTS_DIR / "hybrid_gr6j_30.pt"
    hybrid.save(hyb_out)
    print(
        f"  Saved {hyb_out} ({hyb_out.stat().st_size / 1024:.1f} KB) | "
        f"best_val_loss={hyb_hist['best_val_loss']:.4f}, best_epoch={hyb_hist['best_epoch']}",
        flush=True,
    )

    total_kb = sum(p.stat().st_size for p in (gr6j_out, lstm_out, hyb_out)) / 1024.0
    print(
        f"Done in {time.perf_counter() - t0:.1f}s. Total artifact size: {total_kb:.1f} KB "
        f"({total_kb / 1024.0:.2f} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
