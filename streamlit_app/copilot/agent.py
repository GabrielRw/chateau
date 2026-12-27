"""Compatibility facade for irrigation recommendations wired to live service adapters."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import httpx2
from mistralai.client.errors import NoResponseError
from mistralai.client.errors.mistralerror import MistralError

from copilot import adapters, rules, services, specialists, telemetry, workflow
from copilot.ports import (
    Connections,
    CopilotError,
    PlanRejectedError,
    ReviewError,
    ToolError,
    parse_arguments,
)
from copilot.records import ForecastRecord, forecast_record_from_payload
from copilot.services import tracer
from copilot.tools import dispatch, specs

MODEL = os.environ.get("COPILOT_MODEL", workflow.DEFAULT_MODEL)
JUDGE_MODEL = os.environ.get("COPILOT_JUDGE_MODEL", workflow.DEFAULT_JUDGE_MODEL)
MAX_ROUNDS = workflow.MAX_ROUNDS
TIMEOUT_MS = workflow.TIMEOUT_MS
TOLERANCE = rules.TOLERANCE
SUBMIT = workflow.SUBMIT
SPECIALISTS = workflow.IRRIGATION_SPECIALISTS
PLAN_SCHEMA = workflow.IRRIGATION_PLAN_SCHEMA
PLANNER_SCHEMA = workflow.IRRIGATION_PLANNER_SCHEMA
VERDICT_SCHEMA = workflow.IRRIGATION_VERDICT_SCHEMA
CRITIC_SCHEMA = workflow.CRITIC_SCHEMA
SYSTEM_PROMPT = workflow.IRRIGATION_SYSTEM_PROMPT
PLANNER_PROMPT = workflow.IRRIGATION_PLANNER_PROMPT
CRITIC_PROMPT = workflow.IRRIGATION_CRITIC_PROMPT
JUDGE_PROMPT = workflow.IRRIGATION_JUDGE_PROMPT
REVIEW_LOCK = threading.Lock()
MODEL_ERRORS = (MistralError, NoResponseError, httpx2.HTTPError)


def submit_spec() -> dict[str, Any]:
    return workflow.submit_spec(PLAN_SCHEMA)


def usage(response: Any) -> dict[str, int]:
    return {
        "input": response.usage.prompt_tokens,
        "output": response.usage.completion_tokens,
    }


def message_text(content: Any) -> str:
    return adapters.message_text(content)


def structured_call(
    model: str,
    name: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    *,
    connections: Connections | None = None,
) -> dict[str, Any]:
    conn = connections or adapters.live_connections(tracer_override=tracer)
    return workflow.structured_call(conn, model, name, messages, schema)


def order_of(names: list[str]) -> list[str]:
    return workflow.order_of(names, SPECIALISTS)


def complete(
    messages: list[dict[str, Any]],
    tool_specs: list[dict[str, Any]] | None = None,
    *,
    reasoning_effort: str | None = None,
    connections: Connections | None = None,
) -> dict[str, Any]:
    conn = connections or adapters.live_connections(tracer_override=tracer)
    resolved_specs = tool_specs if tool_specs is not None else [*specs(), submit_spec()]
    return workflow.complete_chat(
        conn,
        MODEL,
        messages,
        resolved_specs,
        temperature=0.2,
        reasoning_effort=reasoning_effort,
    )


def call_tool(
    call: dict[str, Any], station_id: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    name = call["function"]["name"]
    arguments = call["function"]["arguments"]
    with tracer.start_as_current_observation(
        name=name, as_type="tool", input=arguments
    ) as span:
        plan = None
        if name == SUBMIT:
            try:
                plan = parse_arguments(arguments, PLAN_SCHEMA)
                result: dict[str, Any] = {"status": "received"}
            except ToolError as error:
                result = {"error": str(error)}
        else:
            result = dispatch(name, arguments, station_id)
        span.update(output=result)
        if "error" in result:
            span.update(level="WARNING", status_message=result["error"])
    return result, plan


def propose(
    prompt: str,
    inputs: dict[str, Any],
    schema: dict[str, Any],
    tracker: telemetry.RunTracker,
    *,
    connections: Connections | None = None,
) -> dict[str, Any] | None:
    conn = connections or adapters.live_connections(tracer_override=tracer)
    return workflow.run_propose(conn, JUDGE_MODEL, prompt, inputs, schema, tracker)


def draft_plan(
    station_id: str,
    farmer: dict[str, Any],
    reports: dict[str, dict[str, Any]] | None = None,
    critique: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
    proposal: dict[str, Any] | None = None,
    *,
    connections: Connections | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    conn = connections or adapters.live_connections(tracer_override=tracer)
    plan, results, _ = workflow.draft_irrigation_plan(
        station_id,
        farmer,
        conn,
        reports=reports,
        critique=critique,
        evidence=evidence,
        proposal=proposal,
        model=MODEL,
    )
    return plan, results


def missing_data(results: dict[str, dict[str, Any]]) -> list[str]:
    return rules.missing_data(results, results.get("get_water_restrictions"))


def _forecast_from_results(results: dict[str, dict[str, Any]]) -> ForecastRecord | None:
    payload = results.get("get_forecast")
    if isinstance(payload, dict) and payload.get("steps"):
        return forecast_record_from_payload("", payload)
    return None


def rule_checks(
    plan: dict[str, Any], results: dict[str, dict[str, Any]]
) -> dict[str, float]:
    return rules.irrigation_rule_checks(
        plan,
        _forecast_from_results(results),
        results.get("get_water_restrictions"),
        tool_results=results,
    )


def risk_gates(
    plan: dict[str, Any],
    results: dict[str, dict[str, Any]],
    planned: list[str],
    reported: dict[str, dict[str, Any]],
) -> dict[str, float]:
    return rules.irrigation_risk_gates(
        plan, _forecast_from_results(results), planned, reported
    )


def judge(
    plan: dict[str, Any],
    results: dict[str, dict[str, Any]],
    *,
    prompt: str = JUDGE_PROMPT,
    schema: dict[str, Any] = VERDICT_SCHEMA,
    scores: tuple[str, ...] = (
        "groundedness",
        "clarity",
        "no_extra_withdrawal",
    ),
    evidence: dict[str, Any] | None = None,
    connections: Connections | None = None,
) -> dict[str, Any] | None:
    conn = connections or adapters.live_connections(tracer_override=tracer)
    if evidence is None:
        evidence = {
            "plan": plan,
            "forecast": results.get("get_forecast"),
            "restrictions": results.get("get_water_restrictions"),
        }
    return workflow.run_judge(conn, JUDGE_MODEL, prompt, schema, scores, evidence)


def run(
    station_id: str,
    farmer: dict[str, Any],
    *,
    connections: Connections | None = None,
    forecast_record: ForecastRecord | None = None,
) -> dict[str, Any]:
    conn = connections or adapters.live_connections(tracer_override=tracer)
    runner = specialists.run if connections is None else None
    return workflow.run_irrigation(
        station_id,
        farmer,
        conn,
        forecast_record=forecast_record,
        model=MODEL,
        judge_model=JUDGE_MODEL,
        specialist_model=specialists.SPECIALIST_MODEL,
        specialist_runner=runner,
    )


def review(draft: dict[str, Any], approved: bool, reviewer: str, passcode: str) -> str:
    return workflow.run_review(
        draft,
        approved,
        reviewer,
        passcode,
        plans=adapters.ClickHousePlanStore(),
        tracer=adapters.LangfuseTracer(tracer),
        designated_reviewer=os.environ.get("COPILOT_REVIEWER", ""),
        expected_passcode=os.environ.get("COPILOT_REVIEWER_PASSCODE", ""),
        lock=REVIEW_LOCK,
        logger=logging.getLogger(__name__),
    )
