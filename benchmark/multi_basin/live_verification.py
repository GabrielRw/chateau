"""Rolling 45 day live operational forecast verification ledger.

Records issued +1d, +7d, and +14d Regional LSTM forecasts each day and scores
past forecasts automatically as real Hub'Eau QmnJ observations arrive.

Saves compact gzipped JSON to:
  benchmark/multi_basin/results/live_verification_ledger.json.gz

Usage (seed/update from live_forecasts_latest.json):
  .venv/bin/python -u -m benchmark.multi_basin.live_verification
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping

import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARK_DIR / "results"
STATIONS_ALL_PATH = BENCHMARK_DIR / "stations_all.json"
LIVE_14D_PATH = RESULTS_DIR / "live_forecasts_latest.json"
LEDGER_PATH = RESULTS_DIR / "live_verification_ledger.json.gz"

TRACKED_LEADS: tuple[int, ...] = (1, 7, 14)
RETENTION_DAYS = 45


def load_ledger(path: Path = LEDGER_PATH) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
        except (OSError, ValueError):
            pass
    return {
        "tracking_since": None,
        "last_updated": None,
        "stations_tracked": 0,
        "tracked_leads": list(TRACKED_LEADS),
        "issued_runs": {},
        "verified_summary": {},
    }


def _collect_recent_obs(live_payload: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Return {target_date_iso: {station_id: observed_flow_m3s}} from live history."""
    hist_dates = live_payload.get("history_dates") or []
    out: dict[str, dict[str, float]] = {}
    for sid, rec in (live_payload.get("stations") or {}).items():
        flows = (rec.get("history") or {}).get("flow_m3s") or []
        for d_str, val in zip(hist_dates, flows):
            if val is not None and math.isfinite(float(val)):
                out.setdefault(str(d_str), {})[str(sid)] = float(val)
    return out


def compute_verified_summary(
    ledger: Mapping[str, Any],
    obs_by_date: Mapping[str, Mapping[str, float]],
    stations_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Score all issued (+1d, +7d, +14d) runs against arrived Hub'Eau observations."""
    summary: dict[str, Any] = {}
    issued_runs = ledger.get("issued_runs") or {}
    for lead in TRACKED_LEADS:
        lead_key = f"lead_{lead}"
        abs_errs: list[float] = []
        days_scored: set[str] = set()
        crise_tp = crise_fn = crise_fp = 0
        for issued_str, run_data in issued_runs.items():
            preds = run_data.get(lead_key) or {}
            if not preds:
                continue
            target_iso = (date.fromisoformat(issued_str) + timedelta(days=lead)).isoformat()
            obs_map = obs_by_date.get(target_iso)
            if not obs_map:
                continue
            m_key = str(int(target_iso.split("-")[1]))
            scored_any = False
            for sid, pred_val in preds.items():
                if pred_val is None or sid not in obs_map:
                    continue
                obs_val = float(obs_map[sid])
                pv = float(pred_val)
                abs_errs.append(abs(pv - obs_val))
                scored_any = True
                mq = (stations_by_id.get(sid) or {}).get("monthly_q") or {}
                mv = mq.get(m_key)
                if mv and len(mv) >= 1:
                    q05 = float(mv[0])
                    o_evt = obs_val <= q05
                    p_evt = pv <= q05
                    if o_evt and p_evt:
                        crise_tp += 1
                    elif o_evt and not p_evt:
                        crise_fn += 1
                    elif not o_evt and p_evt:
                        crise_fp += 1
            if scored_any:
                days_scored.add(issued_str)

        n_pairs = len(abs_errs)
        summary[f"+{lead}d"] = {
            "n_verified_pairs": n_pairs,
            "n_days_scored": len(days_scored),
            "mae_m3s": round(float(np.mean(abs_errs)), 3) if n_pairs else None,
            "median_abs_err_m3s": round(float(np.median(abs_errs)), 3) if n_pairs else None,
            "crise_tp": crise_tp,
            "crise_fp": crise_fp,
            "crise_fn": crise_fn,
            "crise_hit_rate": (
                round(crise_tp / (crise_tp + crise_fn), 3)
                if (crise_tp + crise_fn) > 0
                else None
            ),
        }
    return summary


def update_live_verification_ledger(
    live_payload: Mapping[str, Any],
    *,
    ledger_path: Path = LEDGER_PATH,
    stations_all_path: Path = STATIONS_ALL_PATH,
    retention_days: int = RETENTION_DAYS,
) -> dict[str, Any]:
    """Append today's issued +1d/+7d/+14d forecasts and update rolling verification scores."""
    issued_str = str(live_payload.get("issued_at") or "")
    if not issued_str:
        raise ValueError("live_payload missing issued_at")
    issued_d = date.fromisoformat(issued_str)

    ledger = load_ledger(ledger_path)
    issued_runs: dict[str, Any] = dict(ledger.get("issued_runs") or {})

    # Record today's forecast p50 values at +1d, +7d, +14d
    run_entry: dict[str, dict[str, float]] = {}
    stations_map = live_payload.get("stations") or {}
    for lead in TRACKED_LEADS:
        idx = lead - 1
        vals: dict[str, float] = {}
        for sid, rec in stations_map.items():
            p50 = ((rec.get("forecasts") or {}).get("regional_lstm") or {}).get("p50") or []
            if idx < len(p50) and p50[idx] is not None and math.isfinite(float(p50[idx])):
                vals[str(sid)] = round(float(p50[idx]), 2)
        run_entry[f"lead_{lead}"] = vals
    issued_runs[issued_str] = run_entry

    # Retain only the last `retention_days` of runs
    cutoff = (issued_d - timedelta(days=retention_days)).isoformat()
    issued_runs = {k: v for k, v in sorted(issued_runs.items()) if k >= cutoff}

    tracking_since = ledger.get("tracking_since") or issued_str
    stations_by_id: dict[str, Any] = {}
    if stations_all_path.is_file():
        stations_by_id = {
            str(s["station_id"]): s
            for s in json.loads(stations_all_path.read_text(encoding="utf-8"))
        }

    ledger["tracking_since"] = min(str(tracking_since), issued_str)
    ledger["last_updated"] = issued_str
    ledger["stations_tracked"] = len(stations_map)
    ledger["tracked_leads"] = list(TRACKED_LEADS)
    ledger["issued_runs"] = issued_runs
    obs_by_date = _collect_recent_obs(live_payload)
    ledger["verified_summary"] = compute_verified_summary(ledger, obs_by_date, stations_by_id)

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(ledger, separators=(",", ":")) + "\n").encode("utf-8")
    ledger_path.write_bytes(gzip.compress(raw, compresslevel=9))
    print(
        f"Updated {ledger_path} ({ledger_path.stat().st_size / 1024:.1f} KB gz) | "
        f"runs={len(issued_runs)}, tracking_since={ledger['tracking_since']}",
        flush=True,
    )
    return ledger


def main() -> None:
    payload = json.loads(LIVE_14D_PATH.read_text(encoding="utf-8"))
    update_live_verification_ledger(payload)


if __name__ == "__main__":
    main()
