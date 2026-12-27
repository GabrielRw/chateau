"""Tests verifying the forecast to recommendation boundary, fakes, and import isolation."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "streamlit_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from copilot import fakes, records, rules, workflow  # noqa: E402
from copilot.ports import LLMResponse, ToolCall  # noqa: E402

FORBIDDEN_IMPORTS = (
    "clickhouse_connect",
    "streamlit",
    "mistralai",
    "langfuse",
    "requests",
    "httpx2",
    "timestral",
    "torch",
    "forecast_server",
    "model",
    "benchmark",
    "copilot.services",
    "copilot.tools",
)

CORE_FILES = (
    "records.py",
    "rules.py",
    "ports.py",
    "fakes.py",
    "workflow.py",
)

SAVED_PAYLOAD = {
    "issued_at": "2025-08-07",
    "horizon_days": 2,
    "model": "timestral-28m",
    "unit": "m3/s",
    "steps": [
        {"date": "2025-08-08", "p10": 2.9, "p50": 3.1, "p90": 3.4},
        {"date": "2025-08-09", "p10": 2.7, "p50": 3.0, "p90": 3.3},
    ],
}

IRRIGATION_PLAN = {
    "summary": "The river stays low. Keep your usual water.",
    "days": [
        {"date": "2025-08-08", "action": "water", "advice": "Water early. No rain."},
        {"date": "2025-08-09", "action": "skip", "advice": "Skip watering. Rain expected."},
    ],
    "evidence": [{"date": "2025-08-09", "p10": 2.7, "p90": 3.3}],
    "data_gaps": [],
    "extra_withdrawal_m3": 0,
}

FLUVIAL_PLAN = {
    "summary": "Verify depths before loading.",
    "days": [
        {"date": "2025-08-08", "action": "check_depth", "advice": "Check channel depth."},
        {"date": "2025-08-09", "action": "check_route", "advice": "Check route notices."},
    ],
}


def _irrigation_responses() -> list[LLMResponse]:
    return [
        LLMResponse(
            content=json.dumps({"specialists": ["data", "forecast_anomaly"], "focus": "Low flow."}),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(
            content="",
            tool_calls=(
                ToolCall("r1", "submit_report", json.dumps({"findings": "No ban. Rain day 2.", "risks": []})),
            ),
            prompt_tokens=12,
            completion_tokens=6,
        ),
        LLMResponse(
            content="",
            tool_calls=(
                ToolCall("r2", "submit_report", json.dumps({"findings": "Steady low flow.", "risks": []})),
            ),
            prompt_tokens=12,
            completion_tokens=6,
        ),
        LLMResponse(
            content=json.dumps({"concerns": ["Check rain timing."], "focus": "Stay within baseline."}),
            prompt_tokens=15,
            completion_tokens=8,
        ),
        LLMResponse(
            content=json.dumps(IRRIGATION_PLAN),
            prompt_tokens=20,
            completion_tokens=15,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("s1", "submit_plan", json.dumps(IRRIGATION_PLAN)),),
            prompt_tokens=25,
            completion_tokens=18,
        ),
        LLMResponse(
            content=json.dumps(
                {"groundedness": 1, "clarity": 0.9, "no_extra_withdrawal": 1, "reason": "Matches."}
            ),
            prompt_tokens=14,
            completion_tokens=7,
        ),
    ]


def _fluvial_responses() -> list[LLMResponse]:
    return [
        LLMResponse(
            content=json.dumps({"specialists": ["flow", "navigation"], "focus": "Low water."}),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r1", "submit_report", json.dumps({"findings": "Low flow bounds.", "risks": []})),),
            prompt_tokens=11,
            completion_tokens=5,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r2", "submit_report", json.dumps({"findings": "Check depth.", "risks": []})),),
            prompt_tokens=11,
            completion_tokens=5,
        ),
        LLMResponse(
            content=json.dumps({"concerns": ["Depth uncertain."], "focus": "Verify depths."}),
            prompt_tokens=12,
            completion_tokens=6,
        ),
        LLMResponse(content=json.dumps(FLUVIAL_PLAN), prompt_tokens=15, completion_tokens=10),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("s1", "submit_plan", json.dumps(FLUVIAL_PLAN)),),
            prompt_tokens=16,
            completion_tokens=10,
        ),
        LLMResponse(
            content=json.dumps({"groundedness": 1, "clarity": 0.9, "respects_limits": 1, "reason": "Safe."}),
            prompt_tokens=12,
            completion_tokens=6,
        ),
    ]


def _fake_connections(responses: list[LLMResponse], forecast: records.ForecastRecord):
    return fakes.make_fake_connections(
        responses,
        forecasts=forecast,
        observations={"unit": "m3/s", "days": [{"date": "2025-08-07", "flow_m3s": 3.2}]},
        anomaly_scores={"meaning": "0 inside p10-p90", "days": [{"date": "2025-08-07", "score": -0.2}]},
        rain={"source": "fake", "unit": "mm", "days": [{"date": "2025-08-08", "precipitation": 0.0}]},
        restrictions={"source": "VigiEau", "zones": []},
    )


def test_forecast_record_from_payload_preserves_unknown_metadata():
    record = records.forecast_record_from_payload("A105003001", SAVED_PAYLOAD)
    assert record.station_id == "A105003001"
    assert record.forecast_date == "2025-08-07"
    assert record.unit == "m3/s"
    assert record.model == "timestral-28m"
    assert record.last_observation_date == "unknown"
    assert record.rain_included == "unknown"
    assert record.horizon_days == 2
    assert record.to_tool_dict() == SAVED_PAYLOAD


def test_irrigation_workflow_runs_offline_from_saved_forecast_record():
    forecast = records.forecast_record_from_payload("A105003001", SAVED_PAYLOAD)
    conn = _fake_connections(_irrigation_responses(), forecast)
    draft = workflow.run_irrigation(
        "A105003001",
        {"crop": "Vegetables"},
        conn,
        forecast_record=forecast,
        retry_delay_s=0.0,
    )
    assert draft["plan_type"] == "water"
    assert draft["status"] == "draft"
    assert draft["forecast_issued_at"] == "2025-08-07"
    assert draft["forecast_model"] == "timestral-28m"
    assert draft["horizon_days"] == 2
    assert draft["forecast"][0] == {"date": "2025-08-08", "p10": 2.9, "estimate": 3.1, "p90": 3.4}
    assert set(draft["checks"].values()) == {1.0}
    assert set(draft["gates"].values()) == {1.0}
    assert len(conn.plans.rows) == 1
    assert conn.plans.rows[0]["kind"] == "plan"
    assert conn.plans.rows[0]["status"] == "draft"
    assert conn.hydrology.calls == [
        ("get_observations", ("A105003001", 14)),
        ("get_anomaly_scores", "A105003001"),
    ]
    assert conn.tracer.flushed == 1
    assert any(span["as_type"] == "generation" for span in conn.tracer.spans)
    assert any(span["as_type"] == "tool" for span in conn.tracer.spans)

    status = workflow.run_review(
        draft,
        True,
        "Alex",
        "pass",
        plans=conn.plans,
        tracer=conn.tracer,
        designated_reviewer="Alex",
        expected_passcode="pass",
    )
    assert status == "approved"
    assert conn.plans.decision(draft["run_id"]) == {"status": "approved", "reviewer": "Alex"}


def test_fluvial_workflow_runs_offline_from_saved_forecast_record():
    forecast = records.forecast_record_from_payload("A105003001", SAVED_PAYLOAD)
    conn = _fake_connections(_fluvial_responses(), forecast)
    draft = workflow.run_fluvial(
        "A105003001",
        "freycinet",
        "Freycinet (300 t)",
        1.0,
        conn,
        forecast_record=forecast,
        retry_delay_s=0.0,
    )
    assert draft["plan_type"] == "fluvial"
    assert draft["status"] == "draft"
    assert draft["vessel_key"] == "freycinet"
    assert draft["forecast"]["model"] == "timestral-28m"
    assert draft["evaluations"]["rule_fluvial_valid_draft"] == 1.0
    assert set(draft["gates"].values()) == {1.0}
    assert len(conn.plans.rows) == 1
    assert conn.hydrology.calls == [
        ("get_anomaly_scores", "A105003001"),
        ("get_observations", ("A105003001", 14)),
    ]
    assert conn.tracer.flushed == 1


def test_gr6j_forecast_record_runs_without_recommendation_code_changes():
    gr6j_record = records.forecast_record_from_payload(
        "A105003001", {**SAVED_PAYLOAD, "model": "gr6j-cemaneige"}
    )
    irr_conn = _fake_connections(_irrigation_responses(), gr6j_record)
    irr_draft = workflow.run_irrigation(
        "A105003001",
        {"crop": "Vegetables"},
        irr_conn,
        forecast_record=gr6j_record,
        retry_delay_s=0.0,
    )
    assert irr_draft["forecast_model"] == "gr6j-cemaneige"
    assert set(irr_draft["checks"].values()) == {1.0}

    fluv_conn = _fake_connections(_fluvial_responses(), gr6j_record)
    fluv_draft = workflow.run_fluvial(
        "A105003001",
        "freycinet",
        "Freycinet (300 t)",
        1.0,
        fluv_conn,
        forecast_record=gr6j_record,
        retry_delay_s=0.0,
    )
    assert fluv_draft["forecast"]["model"] == "gr6j-cemaneige"
    assert fluv_draft["gates"]["gate_flow_bounds"] == 1.0


def test_core_rules_pure_checks():
    forecast = records.forecast_record_from_payload("A105003001", SAVED_PAYLOAD)
    assert rules.validate_forecast_record(forecast)
    assert not rules.validate_forecast_record(None)
    assert rules.fluvial_dates_valid(FLUVIAL_PLAN, forecast)

    checks = rules.irrigation_rule_checks(
        IRRIGATION_PLAN, forecast, {"source": "VigiEau", "zones": []}
    )
    assert set(checks.values()) == {1.0}

    missing_restrictions = rules.irrigation_rule_checks(IRRIGATION_PLAN, forecast, None)
    assert missing_restrictions["rule_checked_restrictions"] == 0.0
    assert missing_restrictions["rule_reports_gaps"] == 0.0


def test_core_modules_do_not_import_forbidden_dependencies():
    copilot_dir = APP_DIR / "copilot"
    for filename in CORE_FILES:
        path = copilot_dir / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in FORBIDDEN_IMPORTS:
                        assert not alias.name.startswith(forbidden), f"{filename} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for forbidden in FORBIDDEN_IMPORTS:
                    assert not module.startswith(forbidden), f"{filename} imports from {module}"
                if module == "copilot":
                    for alias in node.names:
                        assert alias.name not in ("services", "tools"), (
                            f"{filename} imports copilot.{alias.name}"
                        )

    fluvial_tree = ast.parse((copilot_dir / "fluvial.py").read_text(encoding="utf-8"))
    for node in ast.walk(fluvial_tree):
        if isinstance(node, ast.ImportFrom) and node.module == "copilot":
            for alias in node.names:
                assert alias.name not in ("services", "tools")

    check_code = (
        "import sys; "
        f"sys.path.insert(0, {str(APP_DIR)!r}); "
        "import copilot.records, copilot.rules, copilot.ports, copilot.fakes, copilot.workflow; "
        f"bad = [m for m in {FORBIDDEN_IMPORTS!r} if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_app_shows_forecasts_with_recommendations_switched_off():
    with patch.dict(os.environ, {"CHATEAU_RECOMMENDATIONS": "0"}):
        sample_app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        sample_app.button(key="open_river_bulletin").click().run()
        assert not sample_app.exception
        assert len(sample_app.tabs[0].get("vega_lite_chart")) >= 1
        assert any("Recommendations are switched off." in c.value for c in sample_app.caption)
        assert not any("Draft" in b.label for b in sample_app.button)

        replay_app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        replay_app.segmented_control(key="source").set_value("Replay").run()
        assert not replay_app.exception
        assert len(replay_app.tabs[0].get("vega_lite_chart")) >= 1
        assert any("Recommendations are switched off." in c.value for c in replay_app.caption)
        assert not any("Orchestrator plan" in panel.label for panel in replay_app.expander)

    sample = json.loads((APP_DIR / "data" / "samples" / "river.json").read_text(encoding="utf-8"))
    with (
        patch.dict(
            os.environ,
            {
                "CHATEAU_RECOMMENDATIONS": "0",
                "MISTRAL_API_KEY": "test",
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
        patch("copilot.agent.run") as run_mock,
    ):
        live_app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        live_app.segmented_control(key="source").set_value("ClickHouse").run()
        live_app.button(key="open_river_bulletin").click().run()
        assert not live_app.exception
        assert len(live_app.tabs[0].get("vega_lite_chart")) >= 1
        assert any("Recommendations are switched off." in c.value for c in live_app.caption)
        run_mock.assert_not_called()
