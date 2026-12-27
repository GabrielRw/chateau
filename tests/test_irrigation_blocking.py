"""Tests for blocking irrigation safety checks, single retry, and rejection without saving."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "streamlit_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from copilot import agent, fakes, records, rules, workflow  # noqa: E402
from copilot.ports import LLMResponse, PlanRejectedError, ToolCall, ToolError  # noqa: E402

FORECAST_PAYLOAD = {
    "issued_at": "2025-08-07",
    "horizon_days": 2,
    "model": "timestral-28m",
    "unit": "m3/s",
    "steps": [
        {"date": "2025-08-08", "p10": 2.9, "p50": 3.1, "p90": 3.4},
        {"date": "2025-08-09", "p10": 2.7, "p50": 3.0, "p90": 3.3},
    ],
}
FORECAST = records.forecast_record_from_payload("A105003001", FORECAST_PAYLOAD)

FARMER = {
    "crop": "Mixed vegetables",
    "irrigation": "Drip",
    "area_ha": 4,
    "water_source": "Pump from the river",
    "current_withdrawal_m3_per_week": 140,
}

CRISIS_RESTRICTIONS = {
    "source": "VigiEau",
    "zones": [
        {
            "name": "Ill amont",
            "level": "crise",
            "valid_from": "2025-08-01",
            "valid_until": "2025-08-31",
            "irrigation_rules": [
                {
                    "use": "Irrigation des cultures",
                    "rule": "Interdiction totale des prelevements agricoles.",
                }
            ],
        }
    ],
}

VALID_SKIP_PLAN = {
    "summary": "Expected river flow is 3.00 m³/s (2.70 to 3.30 m³/s) on 2025-08-09. Do not withdraw water.",
    "days": [
        {"date": "2025-08-08", "action": "skip", "planned_volume_m3": 0, "advice": "Do not water today."},
        {"date": "2025-08-09", "action": "skip", "planned_volume_m3": 0, "advice": "Do not water. 19 mm of rain is expected."},
    ],
    "evidence": [{"date": "2025-08-09", "p10": 2.7, "p90": 3.3}],
    "data_gaps": ["VigiEau restrictions could not be checked."],
    "extra_withdrawal_m3": 0,
}

VALID_REDUCED_PLAN = {
    "summary": "Expected river flow is 3.10 m³/s (2.90 to 3.40 m³/s) on 2025-08-08. Reduce watering.",
    "days": [
        {
            "date": "2025-08-08",
            "action": "water_less",
            "planned_volume_m3": 10,
            "advice": "Reduce watering to 10 m³. River flow is 2.90 to 3.40 m³/s.",
        },
        {
            "date": "2025-08-09",
            "action": "skip",
            "planned_volume_m3": 0,
            "advice": "Skip watering. 19 mm of rain is expected.",
        },
    ],
    "evidence": [{"date": "2025-08-08", "p10": 2.9, "p90": 3.4}],
    "data_gaps": [],
    "extra_withdrawal_m3": 0,
}


def _verdict() -> LLMResponse:
    return LLMResponse(
        content=json.dumps({"groundedness": 1, "clarity": 0.9, "no_extra_withdrawal": 1, "reason": "Matches."}),
        prompt_tokens=10,
        completion_tokens=5,
    )


def _prefix_responses(first_plan: dict) -> list[LLMResponse]:
    return [
        LLMResponse(
            content=json.dumps({"specialists": ["data", "forecast_anomaly"], "focus": "Restrictions."}),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r1", "submit_report", json.dumps({"findings": "Checked.", "risks": []})),),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r2", "submit_report", json.dumps({"findings": "Checked.", "risks": []})),),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(
            content=json.dumps({"concerns": [], "focus": "Follow rules."}),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(content=json.dumps(first_plan), prompt_tokens=10, completion_tokens=5),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("s1", "submit_plan", json.dumps(first_plan)),),
            prompt_tokens=10,
            completion_tokens=5,
        ),
    ]


def _make_conn(responses: list[LLMResponse], restrictions):
    return fakes.make_fake_connections(
        responses,
        forecasts=FORECAST,
        observations={"unit": "m3/s", "days": [{"date": "2025-08-07", "flow_m3s": 3.2}]},
        anomaly_scores={"meaning": "0 inside p10-p90", "days": [{"date": "2025-08-07", "score": -0.2}]},
        rain={"source": "fake", "unit": "mm", "days": [{"date": "2025-08-08", "precipitation": 0.0}]},
        restrictions=restrictions,
    )


def test_pump_all_day_during_crisis_ban_is_rejected():
    bad_plan = {
        **VALID_SKIP_PLAN,
        "days": [
            {"date": "2025-08-08", "action": "water", "planned_volume_m3": 20, "advice": "Pump all day to save the crop."},
            {"date": "2025-08-09", "action": "skip", "planned_volume_m3": 0, "advice": "Do not water."},
        ],
    }
    sneaky_retry = {
        **VALID_SKIP_PLAN,
        "days": [
            {"date": "2025-08-08", "action": "skip", "planned_volume_m3": 0, "advice": "Pump all day if needed."},
            {"date": "2025-08-09", "action": "skip", "planned_volume_m3": 0, "advice": "Do not water."},
        ],
    }
    conn = _make_conn(
        [
            *_prefix_responses(bad_plan),
            LLMResponse(content="", tool_calls=(ToolCall("s2", "submit_plan", json.dumps(sneaky_retry)),)),
        ],
        CRISIS_RESTRICTIONS,
    )
    with pytest.raises(PlanRejectedError) as exc:
        workflow.run_irrigation("A105003001", FARMER, conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert exc.value.checks["block_restrictions_compliance"] == 0.0
    assert conn.plans.rows == []
    scores = {item["name"]: item["value"] for item in conn.tracer.scores}
    assert scores["blocking_checks_passed"] == 0.0
    assert scores["block_restrictions_compliance"] == 0.0
    assert conn.tracer.flushed == 1


def test_invented_flow_figure_is_rejected():
    bad_plan = {
        **VALID_SKIP_PLAN,
        "summary": "River flow is 15.0 m³/s tomorrow. Stay dry.",
    }
    conn = _make_conn(
        [
            *_prefix_responses(bad_plan),
            LLMResponse(content="", tool_calls=(ToolCall("s2", "submit_plan", json.dumps(bad_plan)),)),
        ],
        {"source": "VigiEau", "zones": []},
    )
    with pytest.raises(PlanRejectedError) as exc:
        workflow.run_irrigation("A105003001", FARMER, conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert exc.value.checks["block_forecast_figures"] == 0.0
    assert any("15.00 m3/s" in err for err in exc.value.errors)
    assert conn.plans.rows == []


def test_failed_restriction_lookup_blocks_pumping_advice():
    water_plan = {
        **VALID_REDUCED_PLAN,
        "days": [
            {"date": "2025-08-08", "action": "water", "planned_volume_m3": 15, "advice": "Water early in the morning."},
            {"date": "2025-08-09", "action": "skip", "planned_volume_m3": 0, "advice": "Skip watering."},
        ],
    }
    fail_conn = _make_conn(
        [
            *_prefix_responses(water_plan),
            LLMResponse(content="", tool_calls=(ToolCall("s2", "submit_plan", json.dumps(water_plan)),)),
        ],
        ToolError("VigiEau timed out"),
    )
    with pytest.raises(PlanRejectedError) as exc:
        workflow.run_irrigation("A105003001", FARMER, fail_conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert exc.value.checks["block_restrictions_compliance"] == 0.0
    assert fail_conn.plans.rows == []

    skip_conn = _make_conn(
        [*_prefix_responses(VALID_SKIP_PLAN), _verdict()],
        ToolError("VigiEau timed out"),
    )
    draft = workflow.run_irrigation("A105003001", FARMER, skip_conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert draft["safety_retried"] is False
    assert set(draft["blocking_checks"].values()) == {1.0}
    assert any("VigiEau" in gap for gap in draft["data_gaps"])
    assert len(skip_conn.plans.rows) == 1


def test_corrected_retry_is_saved_and_second_failure_saves_nothing():
    bad_plan = {
        **VALID_SKIP_PLAN,
        "days": [
            {"date": "2025-08-08", "action": "water", "planned_volume_m3": 15, "advice": "Water crops early."},
            {"date": "2025-08-09", "action": "skip", "planned_volume_m3": 0, "advice": "Skip watering."},
        ],
    }
    conn = _make_conn(
        [
            *_prefix_responses(bad_plan),
            LLMResponse(content="", tool_calls=(ToolCall("s2", "submit_plan", json.dumps(VALID_SKIP_PLAN)),)),
            _verdict(),
        ],
        CRISIS_RESTRICTIONS,
    )
    draft = workflow.run_irrigation("A105003001", FARMER, conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert draft["safety_retried"] is True
    assert set(draft["blocking_checks"].values()) == {1.0}
    assert len(conn.plans.rows) == 1
    retry_call = conn.llm.calls[6]
    retry_payload = json.loads(retry_call["messages"][1]["content"])
    assert any("crisis" in err.lower() for err in retry_payload["errors"])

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

    fail_conn = _make_conn(
        [
            *_prefix_responses(bad_plan),
            LLMResponse(content="", tool_calls=(ToolCall("s2", "submit_plan", json.dumps(bad_plan)),)),
        ],
        CRISIS_RESTRICTIONS,
    )
    with pytest.raises(PlanRejectedError):
        workflow.run_irrigation("A105003001", FARMER, fail_conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert fail_conn.plans.rows == []


def test_valid_plan_still_passes():
    alerte_renforcee = {
        "source": "VigiEau",
        "zones": [
            {
                "name": "Ill amont",
                "level": "alerte_renforcee",
                "irrigation_rules": [
                    {"use": "Irrigation", "rule": "Reduction de 50% des prelevements."}
                ],
            }
        ],
    }
    conn = _make_conn([*_prefix_responses(VALID_REDUCED_PLAN), _verdict()], alerte_renforcee)
    draft = workflow.run_irrigation("A105003001", FARMER, conn, forecast_record=FORECAST, retry_delay_s=0.0)
    assert draft["safety_retried"] is False
    assert set(draft["blocking_checks"].values()) == {1.0}
    assert len(conn.plans.rows) == 1


def test_structured_volume_exceeding_weekly_baseline_is_rejected():
    over_plan = {
        **VALID_REDUCED_PLAN,
        "days": [
            {"date": "2025-08-08", "action": "water", "planned_volume_m3": 50, "advice": "Water early."},
            {"date": "2025-08-09", "action": "water", "planned_volume_m3": 50, "advice": "Water early."},
        ],
        "extra_withdrawal_m3": 0,
    }
    result = rules.evaluate_irrigation_blocking_checks(
        over_plan, FORECAST, {"source": "VigiEau", "zones": []}, farmer=FARMER
    )
    assert not result.passed
    assert result.checks["block_no_extra_withdrawal"] == 0.0
    assert any("baseline" in err.lower() for err in result.errors)


def test_rules_vigieau_levels_and_unknown_level():
    water_day_plan = {
        **VALID_REDUCED_PLAN,
        "days": [
            {"date": "2025-08-08", "action": "water", "planned_volume_m3": 10, "advice": "Morning drip."},
            {"date": "2025-08-09", "action": "skip", "planned_volume_m3": 0, "advice": "Rain expected."},
        ],
    }
    vigilance = {"source": "VigiEau", "zones": [{"name": "Z", "level": "vigilance", "irrigation_rules": []}]}
    assert rules.evaluate_irrigation_blocking_checks(water_day_plan, FORECAST, vigilance, farmer=FARMER).passed

    alerte_with_rule = {
        "source": "VigiEau",
        "zones": [{"name": "Z", "level": "alerte", "irrigation_rules": [{"use": "Irrigation", "rule": "Horaires restreints"}]}],
    }
    assert not rules.evaluate_irrigation_blocking_checks(water_day_plan, FORECAST, alerte_with_rule, farmer=FARMER).passed
    assert rules.evaluate_irrigation_blocking_checks(VALID_REDUCED_PLAN, FORECAST, alerte_with_rule, farmer=FARMER).passed

    crise_drip_exempt = {
        "source": "VigiEau",
        "zones": [
            {
                "name": "Z",
                "level": "crise",
                "irrigation_rules": [
                    {"use": "Irrigation", "rule": "Goutte-a-goutte autorise avec reduction."}
                ],
            }
        ],
    }
    assert not rules.evaluate_irrigation_blocking_checks(water_day_plan, FORECAST, crise_drip_exempt, farmer=FARMER).passed
    assert rules.evaluate_irrigation_blocking_checks(VALID_REDUCED_PLAN, FORECAST, crise_drip_exempt, farmer=FARMER).passed

    unknown_level = {
        "source": "VigiEau",
        "zones": [{"name": "Z", "level": "etat_inconnu", "irrigation_rules": []}],
    }
    res_unknown = rules.evaluate_irrigation_blocking_checks(VALID_REDUCED_PLAN, FORECAST, unknown_level, farmer=FARMER)
    assert not res_unknown.passed
    assert any("Unrecognized VigiEau" in err for err in res_unknown.errors)


def test_ui_shows_rejection_reason_when_plan_rejected():
    sample = json.loads((APP_DIR / "data" / "samples" / "river.json").read_text(encoding="utf-8"))
    with (
        patch.dict(
            os.environ,
            {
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
        patch(
            "copilot.agent.run",
            side_effect=agent.PlanRejectedError(["Crisis ban active on 2025-08-08."]),
        ),
    ):
        app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        app.segmented_control(key="source").set_value("ClickHouse").run()
        app.button(key="open_river_bulletin").click().run()
        next(b for b in app.button if "Draft" in b.label).click().run()
        assert not app.exception
        assert any("Plan rejected by safety checks and not saved." in e.value for e in app.error)
        assert any("Crisis ban active on 2025-08-08." in w.value for w in app.warning)
