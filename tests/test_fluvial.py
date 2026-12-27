"""Unit tests for the Chat'eau PR #7–aligned fluvial transport planner and UI integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "streamlit_app"
sys.path.insert(0, str(APP_DIR))

from views.fluvial import VESSEL_CLASSES, build_fluvial_plan, day_label, default_vessel_for_river  # noqa: E402


def _rows(p10: float, est: float, p90: float, n: int = 7) -> list[dict]:
    return [
        {"date": f"2025-08-{13 + i:02d}", "p10": p10, "estimate": est, "p90": p90}
        for i in range(n)
    ]


def test_default_vessel_selection():
    assert default_vessel_for_river(0.8) == "freycinet"
    assert default_vessel_for_river(6.5) == "rhine_herne"
    assert default_vessel_for_river(35.0) == "grand_gabarit"


def test_day_label_matches_pr7_format():
    assert day_label("2025-08-13") == "Wednesday 13 Aug"
    assert day_label("2025-08-14") == "Thursday 14 Aug"


def test_normal_flow_retains_nominal_estimates():
    plan = build_fluvial_plan("La Meuse à Saint-Mihiel", _rows(8.5, 10.0, 12.0), q20_m3_s=5.31, vessel_key="rhine_herne")
    assert plan["min_load_pct"] == 100
    assert plan["grounding_days"] == 0
    assert plan["bridge_risk_days"] == 0
    assert len(plan["schedule"]) == 7
    assert plan["schedule"][0]["max_tonnes"] == VESSEL_CLASSES["rhine_herne"].max_tonnes
    assert plan["schedule"][0]["flow_range"] == "8.50 to 12.00"
    assert "p10" not in plan["summary"].lower()
    assert "p90" not in plan["summary"].lower()


def test_low_p10_triggers_grounding_cap():
    plan = build_fluvial_plan("La Meuse à Saint-Mihiel", _rows(1.1, 2.5, 3.8), q20_m3_s=5.31, vessel_key="rhine_herne")
    assert plan["grounding_days"] == 7
    assert plan["min_load_pct"] < 70
    assert plan["schedule"][0]["action"] == "Verify channel depth and load"


def test_high_p90_triggers_bridge_clearance_risk():
    plan = build_fluvial_plan("La Meuse à Saint-Mihiel", _rows(15.0, 25.0, 45.0), q20_m3_s=5.31, vessel_key="rhine_herne")
    assert plan["bridge_risk_days"] == 7
    assert plan["nav_status"] == "High-flow flag"
    assert plan["schedule"][0]["action"] == "Verify bridge headroom"


def test_app_does_not_expose_fluvial_or_mistral_recommendations(monkeypatch):
    sample = json.loads((APP_DIR / "data" / "samples" / "river.json").read_text())
    monkeypatch.setenv("COPILOT_STATION_ID", "A105003001")
    monkeypatch.setattr("live.configured", lambda: True)
    monkeypatch.setattr("live.forecast_stations", lambda: [{"station_id": "A105003001"}])
    monkeypatch.setattr("live.load", lambda _: {
        "observed": sample["observed"],
        "forecast": sample["forecast"],
        "backtest": sample["backtest"],
        "anomaly_score": None,
        "model": "timestral-28m",
        "issued_at": "2025-08-07",
    })
    monkeypatch.setattr("live.benchmarks_available", lambda: False)
    monkeypatch.setattr("live.last_observed", lambda _: None)
    fluvial_run = Mock()
    monkeypatch.setattr("copilot.fluvial.run", fluvial_run)
    app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
    app.segmented_control(key="source").set_value("ClickHouse").run()
    app.button(key="open_river_bulletin").click().run()
    assert not app.exception
    assert not any("Fluvial" in h.value for h in app.header)
    assert not any("Draft" in b.label for b in app.button)
    fluvial_run.assert_not_called()
