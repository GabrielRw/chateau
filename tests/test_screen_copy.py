"""Tests ensuring UI screen copy matches verified evidence and caveats."""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "streamlit_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from views import outlook  # noqa: E402


def test_outlook_model_label_does_not_claim_storm_head_always_loaded():
    label = outlook.MODELS["chateau"]
    assert "when fitted" in label
    assert label != "Chat'eau (Timestral + storm head)"


def test_backtest_caption_explains_observed_vs_forecast_rain():
    sample = json.loads((APP_DIR / "data" / "samples" / "river.json").read_text(encoding="utf-8"))
    with (
        patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "",
                "CLICKHOUSE_HOST": "test",
                "CLICKHOUSE_PASSWORD": "test",
                "COPILOT_STATION_ID": "O001004003",
            },
        ),
        patch("live.configured", return_value=True),
        patch("live.forecast_stations", return_value=[{"station_id": "O001004003"}]),
        patch(
            "live.load",
            return_value={
                "observed": sample["observed"],
                "forecast": sample["forecast"],
                "backtest": sample["backtest"],
                "anomaly_score": -0.5,
                "model": "timestral-28m",
                "issued_at": "2025-08-07",
            },
        ),
        patch("live.benchmarks_available", return_value=True),
        patch("live.last_observed", return_value=date(2025, 8, 20)),
        patch("live.past_runs", return_value=[(date(2025, 8, 6), 14)]),
        patch(
            "live.window_runs",
            return_value={
                "observed": pd.DataFrame(columns=["date", "flow"]),
                "timestral": pd.DataFrame(columns=["model", "date", "p10", "estimate", "p90"]),
                "gr6j": pd.DataFrame(columns=["model", "date", "estimate", "calib_kge"]),
            },
        ),
    ):
        app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        app.segmented_control(key="source").set_value("ClickHouse").run()
        app.button(key="open_river_bulletin").click().run()
        assert not app.exception
        captions = [c.value for c in app.tabs[1].caption]
        assert any("not like for like" in text for text in captions)
        assert not any("10 years before that date" in text for text in captions)
        water_writes = [w.value for w in app.tabs[0].markdown]
        assert not any("Sample scenario" in text for text in water_writes)


def test_fluvial_labels_estimates_as_illustrative():
    sample = json.loads((APP_DIR / "data" / "samples" / "river.json").read_text(encoding="utf-8"))
    with (
        patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "",
                "CLICKHOUSE_HOST": "test",
                "CLICKHOUSE_PASSWORD": "test",
                "COPILOT_STATION_ID": "O001004003",
            },
        ),
        patch("live.configured", return_value=True),
        patch("live.forecast_stations", return_value=[{"station_id": "O001004003"}]),
        patch(
            "live.load",
            return_value={
                "observed": sample["observed"],
                "forecast": sample["forecast"],
                "backtest": sample["backtest"],
                "anomaly_score": -0.5,
                "model": "timestral-28m",
                "issued_at": "2025-08-07",
            },
        ),
        patch("live.benchmarks_available", return_value=False),
        patch("live.last_observed", return_value=None),
        patch("copilot.services.live", return_value=True),
        patch("copilot.services.decision", return_value=None),
        patch(
            "copilot.fluvial.run",
            side_effect=lambda station_id, vessel_key, vessel_label, q20_m3_s: {
                "run_id": "6f1c1b8e-8c55-4c3a-9b8b-3f0c6f1e2a12",
                "trace_id": "0" * 32,
                "station_id": station_id,
                "vessel_key": vessel_key,
                "forecast": {"issued_at": "2025-08-07", "steps": sample["forecast"][:2]},
                "summary": "Check the route before loading.",
                "days": [
                    {"date": sample["forecast"][0]["date"], "action": "check_depth", "advice": "Verify depth."},
                    {"date": sample["forecast"][1]["date"], "action": "check_depth", "advice": "Verify depth."},
                ],
            },
        ),
    ):
        app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        app.segmented_control(key="source").set_value("ClickHouse").run()
        app.button(key="open_river_bulletin").click().run()
        app.session_state["copilot_sector_mode"] = "Fluvial Transport (Barges)"
        app.run()
        app.button(key="draft_fluvial_plan").click().run()
        app.run()
        assert not app.exception
        assert any("Illustrative only" in c.value for c in app.caption)
