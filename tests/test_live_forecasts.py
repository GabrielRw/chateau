"""Offline unit and UI tests for the daily live 14 day forecast pipeline."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from benchmark.multi_basin import run_live_forecasts as rlf

REPO_ROOT = Path(__file__).resolve().parents[1]
STREAMLIT_APP = REPO_ROOT / "streamlit_app"
LIVE_JSON_PATH = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "live_forecasts_latest.json"
ARTIFACTS_DIR = REPO_ROOT / "benchmark" / "multi_basin" / "artifacts"


def test_fetch_hubeau_flow_parses_pagination_and_converts_units() -> None:
    pages = [
        {
            "data": [
                {"date_obs_elab": "2026-12-20", "resultat_obs_elab": 2500},
                {"date_obs_elab": "2026-12-21", "resultat_obs_elab": -10},
            ],
            "next": "https://example.test/page2",
        },
        {
            "data": [
                {"date_obs_elab": "2026-12-22", "resultat_obs_elab": 3250},
            ],
            "next": None,
        },
    ]

    with patch.object(rlf, "_get_json_with_retry", side_effect=pages) as mock_get:
        ser = rlf.fetch_hubeau_flow("W271000101", date(2026, 12, 1))

    assert mock_get.call_count == 2
    assert list(ser.index.strftime("%Y-%m-%d")) == ["2026-12-20", "2026-12-21", "2026-12-22"]
    assert np.isclose(ser.loc[pd.Timestamp("2026-12-20")], 2.5)
    assert np.isnan(ser.loc[pd.Timestamp("2026-12-21")])
    assert np.isclose(ser.loc[pd.Timestamp("2026-12-22")], 3.25)


def test_fetch_openmeteo_weather_prefers_forecast_on_overlap() -> None:
    arch = {
        "daily": {
            "time": ["2026-12-20", "2026-12-21"],
            "precipitation_sum": [1.0, 2.0],
            "temperature_2m_mean": [5.0, 6.0],
        }
    }
    fcst = {
        "daily": {
            "time": ["2026-12-21", "2026-12-22", "2026-12-23"],
            "precipitation_sum": [9.5, 4.0, 0.0],
            "temperature_2m_mean": [7.0, 8.0, 6.5],
        }
    }

    with patch.object(rlf, "_get_json_with_retry", side_effect=[arch, fcst]):
        df = rlf.fetch_openmeteo_weather(45.0, 6.0, date(2026, 12, 22), history_days=30, forecast_days=2)

    assert len(df) == 4
    assert np.isclose(df.loc[pd.Timestamp("2026-12-20"), "precip_mm"], 1.0)
    assert np.isclose(df.loc[pd.Timestamp("2026-12-21"), "precip_mm"], 9.5)
    assert np.isclose(df.loc[pd.Timestamp("2026-12-23"), "temp_c"], 6.5)


def test_build_station_live_frame_splits_history_and_future_and_handles_missing_flow() -> None:
    issued = date(2026, 12, 28)
    dates = pd.date_range(issued - timedelta(days=20), issued + timedelta(days=14), freq="D")
    weather = pd.DataFrame(
        {"precip_mm": np.full(len(dates), 2.5), "temp_c": np.full(len(dates), 8.0)},
        index=dates,
    )
    empty_flow = pd.Series(dtype=np.float64)

    frame = rlf.build_station_live_frame(empty_flow, weather, issued, history_days=20, horizon=14)
    assert len(frame) == 35
    assert frame["flow_m3s"].isna().all()
    assert frame.loc[: pd.Timestamp(issued), "precip_nwp"].isna().all()
    assert frame.loc[pd.Timestamp(issued) + pd.Timedelta(days=1) :, "precip_obs"].isna().all()
    assert frame.loc[pd.Timestamp(issued) + pd.Timedelta(days=1) :, "precip_nwp"].notna().all()


def test_live_artifacts_and_payload_schema() -> None:
    for name in ("gr6j_params_30.json", "regional_lstm_30.pt", "hybrid_gr6j_30.pt"):
        path = ARTIFACTS_DIR / name
        assert path.is_file(), f"Missing committed live artifact: {path}"
    total_mb = sum((ARTIFACTS_DIR / n).stat().st_size for n in (
        "gr6j_params_30.json", "regional_lstm_30.pt", "hybrid_gr6j_30.pt"
    )) / (1024 * 1024)
    assert total_mb < 5.0

    assert LIVE_JSON_PATH.is_file(), f"Missing live forecast payload: {LIVE_JSON_PATH}"
    payload = json.loads(LIVE_JSON_PATH.read_text(encoding="utf-8"))
    assert payload["horizon_days"] == 14
    assert payload["models"] == list(rlf.LIVE_MODELS)
    assert len(payload["stations"]) == 30
    for sid, entry in payload["stations"].items():
        assert len(entry["forecast_dates"]) == 14, sid
        for m in rlf.LIVE_MODELS:
            fcst = entry["forecasts"][m]
            for q in ("p10", "p50", "p90"):
                vals = fcst[q]
                assert len(vals) == 14, f"{sid}:{m}:{q}"
                assert all(v is not None and np.isfinite(v) and v >= 0.0 for v in vals), f"{sid}:{m}:{q}"


def test_benchmark_view_renders_live_and_historical_modes_offline() -> None:
    if str(STREAMLIT_APP) not in sys.path:
        sys.path.insert(0, str(STREAMLIT_APP))

    from views import benchmark as bview

    payload = json.loads(LIVE_JSON_PATH.read_text(encoding="utf-8"))
    snap, td = bview._build_live_drought_snapshot(payload, 3, "regional_lstm")
    assert len(snap) == 30
    assert td == next(iter(payload["stations"].values()))["forecast_dates"][2]

    def _app() -> None:
        from views.benchmark import RenderBenchmark
        RenderBenchmark()

    at = AppTest.from_function(_app, default_timeout=20).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.radio(key="benchmark_map_source").value == "Live forecast (today + 14d)"

    # Switching to Historical backtest still renders cleanly.
    at.radio(key="benchmark_map_source").set_value("Historical backtest (2024 to 2025)").run()
    assert not at.exception, [e.value for e in at.exception]
