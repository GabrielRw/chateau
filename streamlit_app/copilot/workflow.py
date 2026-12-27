"""Pure orchestration workflows for irrigation and fluvial recommendations."""

from __future__ import annotations

import hmac
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from jsonschema import ValidationError, validate

from copilot import ports, rules, telemetry
from copilot.ports import (
    Connections,
    CopilotError,
    LLMResponse,
    PlanRejectedError,
    PlanStore,
    ReviewError,
    ToolError,
    Tracer,
    parse_arguments,
)
from copilot.records import ForecastRecord, forecast_record_from_payload

DEFAULT_MODEL = "mistral-large-4-0"
DEFAULT_JUDGE_MODEL = "mistral-small-latest"
DEFAULT_SPECIALIST_MODEL = "mistral-small-latest"
MAX_ROUNDS = 8
SPECIALIST_MAX_ROUNDS = 6
TIMEOUT_MS = 120_000
SUBMIT = "submit_plan"
REPORT_SUBMIT = "submit_report"
NO_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}
DEFAULT_REVIEW_LOCK = threading.Lock()

TOOL_SCHEMAS: dict[str, tuple[str, dict[str, Any]]] = {
    "get_forecast": (
        "Latest Timestral river flow forecast with daily p10, p50, and p90.",
        NO_ARGUMENTS,
    ),
    "get_observations": (
        "Observed daily river flow up to the forecast issue date.",
        {
            "type": "object",
            "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 90}},
            "required": ["days"],
            "additionalProperties": False,
        },
    ),
    "get_anomaly_scores": (
        "Latest Timestral anomaly scores for recent observed days.",
        NO_ARGUMENTS,
    ),
    "get_water_restrictions": (
        "Current VigiEau drought restrictions for farm withdrawals at the station.",
        NO_ARGUMENTS,
    ),
    "get_rain_forecast": (
        "Open-Meteo daily rain at the station for the Timestral forecast window.",
        NO_ARGUMENTS,
    ),
}

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {"type": "string", "maxLength": 600},
        "risks": {
            "type": "array",
            "items": {"type": "string", "maxLength": 200},
            "maxItems": 6,
        },
    },
    "required": ["findings", "risks"],
    "additionalProperties": False,
}

IRRIGATION_SPECIALISTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "data": (
        "You are the data specialist for a drought copilot in France. "
        "Read the current VigiEau restrictions and the daily rain forecast "
        "for the station. Summarise the irrigation rules that apply to farm "
        "withdrawals and the days with meaningful rain, in plain words. "
        "Name missing or unclear data as a risk. Never invent numbers or rules.",
        ("get_water_restrictions", "get_rain_forecast", "get_observations"),
    ),
    "forecast_anomaly": (
        "You are the forecast and anomaly specialist for a drought copilot "
        "in France. Read the Timestral forecast, the observed flow and the "
        "anomaly scores for the station. Describe the flow trend, the "
        "uncertainty and the unusual days in plain words. Report risks only "
        "when the data shows them. Never invent numbers.",
        ("get_forecast", "get_anomaly_scores"),
    ),
}

IRRIGATION_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 300},
        "days": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "action": {"enum": ["water", "water_less", "skip"]},
                    "advice": {"type": "string", "maxLength": 200},
                    "planned_volume_m3": {"type": "number", "minimum": 0},
                },
                "required": ["date", "action", "advice"],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 14,
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "p10": {"type": "number"},
                    "p90": {"type": "number"},
                },
                "required": ["date", "p10", "p90"],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 14,
        },
        "data_gaps": {
            "type": "array",
            "items": {"type": "string", "maxLength": 300},
            "maxItems": 6,
        },
        "extra_withdrawal_m3": {"type": "number", "minimum": 0},
    },
    "required": [
        "summary",
        "days",
        "evidence",
        "data_gaps",
        "extra_withdrawal_m3",
    ],
    "additionalProperties": False,
}

IRRIGATION_PLANNER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "specialists": {
            "type": "array",
            "items": {"type": "string", "enum": list(IRRIGATION_SPECIALISTS)},
            "minItems": 1,
            "maxItems": len(IRRIGATION_SPECIALISTS),
            "uniqueItems": True,
        },
        "focus": {"type": "string", "maxLength": 300},
    },
    "required": ["specialists", "focus"],
    "additionalProperties": False,
}

IRRIGATION_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "groundedness": {"type": "number", "minimum": 0, "maximum": 1},
        "clarity": {"type": "number", "minimum": 0, "maximum": 1},
        "no_extra_withdrawal": {"type": "number", "enum": [0, 1]},
        "reason": {"type": "string"},
    },
    "required": ["groundedness", "clarity", "no_extra_withdrawal", "reason"],
}

IRRIGATION_SYSTEM_PROMPT = """You are a drought copilot for a farmer in France.
Make a day-by-day watering plan for the Timestral forecast window. The plan must need no extra water withdrawal.
Specialist agent reports are attached in the user message. Use them. You may still call the tools yourself.

Rules:
1. Base every day on the reports and tool results. Never invent numbers.
2. Use the dates of the forecast window, as YYYY-MM-DD. Never move them to another date.
3. Follow the VigiEau restrictions. Never advise more water than the farmer withdraws today.
4. If a tool fails or data is missing, name the gap in data_gaps.
5. Write for a farmer, not an expert. Use short sentences and everyday words. Say "river flow", never "p10" or "p90".
6. summary: one or two sentences about the whole period. Include the expected median flow and low-to-high range on a key day.
7. days: one entry for each forecast day. action is water, water_less or skip. Include planned_volume_m3 (0 for skip, below daily baseline for water_less, within baseline for water). advice says what to do and why in one or two short sentences, for example "You can water early in the morning. No rain is expected." or "Do not water. 19 mm of rain is expected."
8. evidence: copy the p10 and p90 values from the forecast for the key days. Any river flow figure mentioned in summary or advice must match the forecast.
9. If VigiEau restrictions could not be checked, only use action skip with planned_volume_m3 0 and name the gap in data_gaps.
10. Finish by calling submit_plan."""

IRRIGATION_PLANNER_PROMPT = """You are the planning orchestrator of a drought copilot for a farmer in France.
Choose the specialist agents that must run before the final plan is drafted, in order.
Available specialists: data (VigiEau drought restrictions and rain), forecast_anomaly (Timestral flow forecast, observations, anomaly scores).
Return JSON with these keys:
- specialists: an ordered list of specialist names, data first.
- focus: one short sentence on what the final plan must pay attention to."""

CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "concerns": {
            "type": "array",
            "items": {"type": "string", "maxLength": 200},
            "maxItems": 6,
        },
        "focus": {"type": "string", "maxLength": 300},
    },
    "required": ["concerns", "focus"],
    "additionalProperties": False,
}

IRRIGATION_CRITIC_PROMPT = """You are the critic of a drought copilot for a farmer in France.
Review the specialist reports and the evidence below, before the plan is drafted.
Name the concerns the drafter must address, for example missing data, unclear restrictions, or days when flow or rain makes watering risky.
Return JSON with these keys:
- concerns: a short list of concerns. Empty if the evidence is sound.
- focus: one short sentence the drafter must keep in mind."""

IRRIGATION_JUDGE_PROMPT = """You check a drought irrigation plan for a farmer.
Compare the plan with the forecast and restrictions it received.
Return JSON with these keys:
- groundedness: 0 to 1. 1 means every claim matches the data.
- clarity: 0 to 1. 1 means a farmer can act on each day without help.
- no_extra_withdrawal: 1 if the plan needs no extra water withdrawal, else 0.
- reason: one short sentence."""

FLUVIAL_ACTIONS = {
    "check_route": "Check route notices",
    "check_depth": "Verify channel depth and load",
    "check_headroom": "Verify bridge headroom",
    "hold": "Hold until route checks are complete",
}
PLAIN_TEXT = {"type": "string", "pattern": r"^[A-Za-z][^\[\]<>\r\n]*$"}
FLUVIAL_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {**PLAIN_TEXT, "maxLength": 300},
        "days": {
            "type": "array",
            "minItems": 1,
            "maxItems": 14,
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "action": {"type": "string", "enum": list(FLUVIAL_ACTIONS)},
                    "advice": {**PLAIN_TEXT, "maxLength": 200},
                },
                "required": ["date", "action", "advice"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "days"],
    "additionalProperties": False,
}
FLUVIAL_SPECIALISTS: dict[str, str] = {
    "flow": (
        "You are a river flow specialist for inland shipping in France. "
        "You receive the Timestral flow forecast for a station. Identify "
        "the days with possible low water and the days with possible high "
        "water, using p10 and p90. Use plain words. Never invent numbers."
    ),
    "navigation": (
        "You are a navigation specialist for inland shipping in France. "
        "You receive the flow forecast, a vessel class and the Q20 low-flow "
        "reference. Say which dispatch checks matter each day: channel depth "
        "and load for low water, bridge headroom for high water, route "
        "notices otherwise. Flow alone cannot establish depth, a safe load "
        "or clearance. Never say a vessel can sail and never assign limits."
    ),
}
FLUVIAL_PLANNER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "specialists": {
            "type": "array",
            "items": {"type": "string", "enum": list(FLUVIAL_SPECIALISTS)},
            "minItems": 1,
            "maxItems": len(FLUVIAL_SPECIALISTS),
            "uniqueItems": True,
        },
        "focus": {"type": "string", "maxLength": 300},
    },
    "required": ["specialists", "focus"],
    "additionalProperties": False,
}
FLUVIAL_PLANNER_PROMPT = """You are the planning orchestrator for an inland shipping copilot in France.
Choose the specialist agents that must run before the dispatch draft is written, in order.
Available specialists: flow (river flow forecast bounds), navigation (dispatch checks for the vessel class).
Return JSON with these keys:
- specialists: an ordered list of specialist names, flow first.
- focus: one short sentence on what the draft must pay attention to."""
FLUVIAL_SYSTEM_PROMPT = """Draft a day-by-day inland shipping plan for a dispatcher in France.
Use the supplied Timestral flow forecast, vessel class and Q20 (the low-flow reference).
Specialist agent reports are attached. Use them.
Cover each supplied date exactly once. Explain how low flow or high flow affects what to check.
Use check_depth for possible low water, check_headroom for possible high water,
check_route for routine checks, or hold if checks should take priority over dispatch.
Flow alone cannot establish water depth, a safe load or draft, bridge clearance,
route navigability, or lock status. Never say a vessel can sail or assign operating limits.
Ask the dispatcher to verify channel depths, clearance and current navigation notices where relevant.
Include the expected median flow and low-to-high range for a key day in the summary.
Use short, plain English sentences. Start each text field with a letter. Use plain text on one line.
Finish with submit_plan."""
FLUVIAL_JUDGE_PROMPT = """You check an inland shipping dispatch plan for a dispatcher in France.
Compare the plan with the flow forecast and vessel information it received.
Return JSON with these keys:
- groundedness: 0 to 1. 1 means every claim matches the data.
- clarity: 0 to 1. 1 means a dispatcher can act on each day without help.
- respects_limits: 1 if the plan never says a vessel can sail and never assigns operating limits, else 0.
- reason: one short sentence."""
FLUVIAL_CRITIC_PROMPT = """You are the critic of an inland shipping copilot in France.
Review the specialist reports and the evidence below, before the dispatch draft is written.
Name the concerns the drafter must address, for example missing data, low-water days or high-water days.
Return JSON with these keys:
- concerns: a short list of concerns. Empty if the evidence is sound.
- focus: one short sentence the drafter must keep in mind."""
FLUVIAL_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "groundedness": {"type": "number", "minimum": 0, "maximum": 1},
        "clarity": {"type": "number", "minimum": 0, "maximum": 1},
        "respects_limits": {"type": "number", "enum": [0, 1]},
        "reason": {"type": "string"},
    },
    "required": ["groundedness", "clarity", "respects_limits", "reason"],
}


def tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": text, "parameters": schema},
        }
        for name, (text, schema) in TOOL_SCHEMAS.items()
    ]


def submit_spec(
    schema: dict[str, Any] = IRRIGATION_PLAN_SCHEMA,
    description: str = "Submit the final plan for human review.",
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": SUBMIT,
            "description": description,
            "parameters": schema,
        },
    }


def report_spec() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": REPORT_SUBMIT,
            "description": "Submit the specialist report.",
            "parameters": REPORT_SCHEMA,
        },
    }


def order_of(names: list[str], registry: dict[str, Any]) -> list[str]:
    order: list[str] = []
    for name in names:
        if name in registry and name not in order:
            order.append(name)
    return order + [name for name in registry if name not in order]


def _usage_dict(response: LLMResponse) -> dict[str, int]:
    return {"input": response.prompt_tokens, "output": response.completion_tokens}


def _response_to_reply(response: LLMResponse) -> dict[str, Any]:
    reply: dict[str, Any] = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        reply["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in response.tool_calls
        ]
    return reply


def dispatch_tool(
    name: str,
    arguments: str | dict[str, Any],
    station_id: str,
    connections: Connections,
    *,
    forecast_record: ForecastRecord | None = None,
) -> tuple[dict[str, Any], ForecastRecord | None]:
    if name not in TOOL_SCHEMAS:
        return {"error": f"Unknown tool: {name}"}, forecast_record
    _, schema = TOOL_SCHEMAS[name]
    try:
        parsed = parse_arguments(arguments, schema)
        if name == "get_forecast":
            record = forecast_record or connections.hydrology.get_forecast(station_id)
            return record.to_tool_dict(), record
        if name == "get_observations":
            return connections.hydrology.get_observations(station_id, **parsed), forecast_record
        if name == "get_anomaly_scores":
            return connections.hydrology.get_anomaly_scores(station_id), forecast_record
        if name == "get_water_restrictions":
            return connections.restrictions.get_water_restrictions(station_id), forecast_record
        if name == "get_rain_forecast":
            return connections.weather.get_rain_forecast(station_id, forecast_record), forecast_record
    except ToolError as error:
        return {"error": str(error)}, forecast_record
    except (
        *connections.hydrology.error_types,
        *connections.weather.error_types,
        *connections.restrictions.error_types,
        KeyError,
        ValueError,
    ) as error:
        return {"error": f"{name} failed: {type(error).__name__}"}, forecast_record
    return {"error": f"Unknown tool: {name}"}, forecast_record


def structured_call(
    connections: Connections,
    model: str,
    name: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    *,
    timeout_ms: int = TIMEOUT_MS,
) -> dict[str, Any]:
    with connections.tracer.start_observation(
        name=name, as_type="generation", model=model, input=messages
    ) as span:
        try:
            effort = "low" if model == "mistral-large-4-0" else None
            response = connections.llm.complete(
                model,
                messages,
                response_format={"type": "json_object"},
                reasoning_effort=effort,
                temperature=0,
                timeout_ms=timeout_ms,
            )
            telemetry.record_usage(
                model, response.prompt_tokens, response.completion_tokens
            )
            tokens = _usage_dict(response)
            span.update(
                output=response.content,
                usage_details=tokens,
                cost_details=telemetry.cost(model, tokens),
            )
            parsed = json.loads(response.content)
            validate(parsed, schema)
        except (TypeError, ValueError, ValidationError) as error:
            span.update(level="ERROR", status_message=f"Invalid output: {error}")
            raise CopilotError(f"{name} returned invalid output.") from error
    return parsed


def complete_chat(
    connections: Connections,
    model: str,
    messages: list[dict[str, Any]],
    specs: list[dict[str, Any]],
    *,
    temperature: float = 0.2,
    reasoning_effort: str | None = None,
    span_name: str = "mistral-large",
    timeout_ms: int = TIMEOUT_MS,
) -> dict[str, Any]:
    with connections.tracer.start_observation(
        name=span_name,
        as_type="generation",
        model=model,
        input=messages,
        model_parameters={
            "temperature": temperature,
            "tool_choice": "any",
            "reasoning_effort": reasoning_effort,
        },
    ) as generation:
        response = connections.llm.complete(
            model,
            messages,
            tools=specs,
            tool_choice="any",
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            timeout_ms=timeout_ms,
        )
        reply = _response_to_reply(response)
        telemetry.record_usage(
            model, response.prompt_tokens, response.completion_tokens
        )
        tokens = _usage_dict(response)
        generation.update(
            output=reply,
            usage_details=tokens,
            cost_details=telemetry.cost(model, tokens),
        )
    return reply


def complete_with_retry(
    connections: Connections,
    model: str,
    messages: list[dict[str, Any]],
    specs: list[dict[str, Any]],
    *,
    reasoning_effort: str | None = None,
    retry_delay_s: float = 2.0,
) -> dict[str, Any]:
    try:
        return complete_chat(
            connections,
            model,
            messages,
            specs,
            temperature=0.2,
            reasoning_effort=reasoning_effort,
        )
    except connections.llm.error_types as error:
        if getattr(error, "status_code", None) != 520:
            raise
        if retry_delay_s > 0:
            time.sleep(retry_delay_s)
        return complete_chat(
            connections,
            model,
            messages,
            specs,
            temperature=0.2,
            reasoning_effort=reasoning_effort,
        )


def _specialist_fallback(name: str, reason: str) -> dict[str, Any]:
    return {"findings": "", "risks": [f"The {name} specialist did not report: {reason}"]}


def _specialist_user_message(station_id: str, evidence: dict[str, Any] | None) -> str:
    payload: dict[str, Any] = {"station_id": station_id}
    if evidence:
        payload["evidence"] = evidence
    return json.dumps(payload)


def run_specialist(
    name: str,
    prompt: str,
    tool_names: tuple[str, ...],
    station_id: str,
    tracker: telemetry.RunTracker,
    connections: Connections,
    *,
    model: str = DEFAULT_SPECIALIST_MODEL,
    evidence: dict[str, Any] | None = None,
    forecast_record: ForecastRecord | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], ForecastRecord | None]:
    with connections.tracer.start_observation(
        name=f"specialist:{name}", as_type="agent", input={"tools": list(tool_names)}
    ) as span:
        with tracker.step(f"{name} specialist", model) as entry:
            results: dict[str, dict[str, Any]] = {}
            resolved = forecast_record
            for tool_name in tool_names:
                arguments = {"days": 14} if tool_name == "get_observations" else {}
                with connections.tracer.start_observation(
                    name=tool_name, as_type="tool", input=arguments
                ) as tool_span:
                    result, resolved = dispatch_tool(
                        tool_name,
                        arguments,
                        station_id,
                        connections,
                        forecast_record=resolved,
                    )
                    results[tool_name] = result
                    tool_span.update(output=result)
            messages = [
                {
                    "role": "system",
                    "content": prompt + " Use the supplied tool results, then submit your report.",
                },
                {
                    "role": "user",
                    "content": _specialist_user_message(
                        station_id, {**(evidence or {}), "tool_results": results}
                    ),
                },
            ]
            specs = [report_spec()]
            for _ in range(SPECIALIST_MAX_ROUNDS):
                try:
                    reply = complete_chat(
                        connections,
                        model,
                        messages,
                        specs,
                        temperature=0,
                        reasoning_effort=None,
                        span_name="specialist-model",
                    )
                except connections.llm.error_types as error:
                    span.update(level="WARNING", status_message=type(error).__name__)
                    report = _specialist_fallback(name, type(error).__name__)
                    span.update(output={"report": report, "tools": sorted(results)})
                    entry["status"] = "fallback"
                    entry["detail"] = report["risks"][0]
                    return report, results, resolved
                messages.append(reply)
                calls = reply.get("tool_calls") or []
                if not calls:
                    messages.append(
                        {"role": "user", "content": f"Use the tools, then call {REPORT_SUBMIT}."}
                    )
                    continue
                report = None
                for call in calls:
                    tool_name = call["function"]["name"]
                    arguments = call["function"]["arguments"]
                    with connections.tracer.start_observation(
                        name=tool_name, as_type="tool", input=arguments
                    ) as tool_span:
                        if tool_name == REPORT_SUBMIT:
                            try:
                                report = parse_arguments(arguments, REPORT_SCHEMA)
                                result = {"status": "received"}
                            except ToolError as error:
                                result = {"error": str(error)}
                        else:
                            result = {"error": f"Tool not allowed: {tool_name}"}
                        tool_span.update(output=result)
                        if "error" in result:
                            tool_span.update(
                                level="WARNING", status_message=result["error"]
                            )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": tool_name,
                            "content": json.dumps(result),
                        }
                    )
                if report is not None:
                    span.update(output={"report": report, "tools": sorted(results)})
                    entry["detail"] = report["findings"][:200]
                    return report, results, resolved
            span.update(level="WARNING", status_message="No report submitted")
            report = _specialist_fallback(name, "no report was submitted")
            span.update(output={"report": report, "tools": sorted(results)})
            entry["status"] = "fallback"
            entry["detail"] = report["risks"][0]
            return report, results, resolved


def run_planner(
    connections: Connections,
    model: str,
    span_name: str,
    prompt: str,
    payload: dict[str, Any],
    schema: dict[str, Any],
    default_specialists: list[str],
    tracker: telemetry.RunTracker,
) -> dict[str, Any]:
    with tracker.step("Planner", model, "Mistral Large 4 execution plan") as entry:
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload)},
        ]
        try:
            handoff = structured_call(connections, model, span_name, messages, schema)
        except (CopilotError, *connections.llm.error_types):
            entry["status"] = "fallback"
            entry["detail"] = "Planner fallback: every specialist runs in order."
            return {"specialists": default_specialists, "focus": ""}
        entry["detail"] = handoff["focus"]
    return handoff


def run_critic(
    connections: Connections,
    model: str,
    span_name: str,
    prompt: str,
    payload: dict[str, Any],
    tracker: telemetry.RunTracker,
) -> dict[str, Any]:
    with tracker.step("Critic", model, "Critic review before the draft") as entry:
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload)},
        ]
        try:
            review = structured_call(connections, model, span_name, messages, CRITIC_SCHEMA)
        except (CopilotError, *connections.llm.error_types):
            entry["status"] = "fallback"
            entry["detail"] = "Critic unavailable. The reviewer must check risks."
            return {"concerns": [entry["detail"]], "focus": ""}
        entry["detail"] = review["focus"]
        return review


def run_propose(
    connections: Connections,
    model: str,
    prompt: str,
    inputs: dict[str, Any],
    schema: dict[str, Any],
    tracker: telemetry.RunTracker,
) -> dict[str, Any] | None:
    with tracker.step("Drafter", model, "Prepare a daily draft using the critic review") as entry:
        instructions = prompt.partition("10. Finish")[0].partition("9. Finish")[0].partition("Finish with submit_plan")[0].rstrip()
        messages = [
            {
                "role": "system",
                "content": instructions + " Return exactly one JSON object. Use only keys in the supplied schema.",
            },
            {"role": "user", "content": json.dumps({"inputs": inputs, "draft_schema": schema})},
        ]
        try:
            return structured_call(connections, model, "draft-proposal", messages, schema)
        except (CopilotError, *connections.llm.error_types):
            entry["status"] = "fallback"
            entry["detail"] = "The orchestrator will draft from the source evidence."
            return None


def run_judge(
    connections: Connections,
    model: str,
    prompt: str,
    schema: dict[str, Any],
    scores: tuple[str, ...],
    evidence: dict[str, Any],
    *,
    timeout_ms: int = TIMEOUT_MS,
) -> dict[str, Any] | None:
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(evidence)},
    ]
    with connections.tracer.start_observation(
        name="judge", as_type="generation", model=model, input=messages
    ) as generation:
        try:
            response = connections.llm.complete(
                model,
                messages,
                response_format={"type": "json_object"},
                temperature=0,
                timeout_ms=timeout_ms,
            )
            telemetry.record_usage(
                model, response.prompt_tokens, response.completion_tokens
            )
            tokens = _usage_dict(response)
            generation.update(
                output=response.content,
                usage_details=tokens,
                cost_details=telemetry.cost(model, tokens),
            )
            verdict = json.loads(response.content)
            validate(verdict, schema)
        except connections.llm.error_types as error:
            generation.update(level="ERROR", status_message=type(error).__name__)
            return None
        except (TypeError, ValueError, ValidationError):
            generation.update(level="ERROR", status_message="Invalid verdict")
            return None
    return {name: verdict[name] for name in scores} | {"reason": verdict["reason"]}


def draft_irrigation_plan(
    station_id: str,
    farmer: dict[str, Any],
    connections: Connections,
    *,
    reports: dict[str, dict[str, Any]] | None = None,
    critique: dict[str, Any] | None = None,
    evidence: dict[str, dict[str, Any]] | None = None,
    proposal: dict[str, Any] | None = None,
    forecast_record: ForecastRecord | None = None,
    model: str = DEFAULT_MODEL,
    retry_delay_s: float = 2.0,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], ForecastRecord | None]:
    user: dict[str, Any] = {"Farmer profile": farmer}
    if reports:
        user["Specialist reports"] = reports
    if critique:
        user["Critic review"] = critique
    if evidence:
        user["Tool results"] = evidence
    if proposal:
        user["Drafter proposal"] = proposal
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": IRRIGATION_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user)},
    ]
    results: dict[str, dict[str, Any]] = {}
    resolved = forecast_record
    specs = [submit_spec()] if evidence else [*tool_specs(), submit_spec()]
    effort = "low" if model == "mistral-large-4-0" else None
    for _ in range(MAX_ROUNDS):
        reply = complete_with_retry(
            connections,
            model,
            messages,
            specs,
            reasoning_effort=effort,
            retry_delay_s=retry_delay_s,
        )
        messages.append(reply)
        if "tool_calls" not in reply:
            messages.append(
                {"role": "user", "content": "Use the tools, then call submit_plan."}
            )
            continue
        plan = None
        for call in reply["tool_calls"]:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            with connections.tracer.start_observation(
                name=name, as_type="tool", input=arguments
            ) as span:
                if name == SUBMIT:
                    try:
                        plan = parse_arguments(arguments, IRRIGATION_PLAN_SCHEMA)
                        result: dict[str, Any] = {"status": "received"}
                    except ToolError as error:
                        result = {"error": str(error)}
                else:
                    result, resolved = dispatch_tool(
                        name,
                        arguments,
                        station_id,
                        connections,
                        forecast_record=resolved,
                    )
                    results[name] = result
                span.update(output=result)
                if "error" in result:
                    span.update(level="WARNING", status_message=result["error"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(result),
                }
            )
        if plan is not None:
            return plan, results, resolved
    raise CopilotError(f"The model did not submit a plan in {MAX_ROUNDS} rounds.")


def _retry_irrigation_plan(
    connections: Connections,
    model: str,
    farmer: dict[str, Any],
    forecast: ForecastRecord,
    restrictions: dict[str, Any] | None,
    previous_plan: dict[str, Any],
    errors: tuple[str, ...],
    *,
    retry_delay_s: float = 2.0,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": IRRIGATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "Your previous plan failed blocking safety checks. Fix every listed error and call submit_plan.",
                    "errors": list(errors),
                    "previous_plan": previous_plan,
                    "farmer": farmer,
                    "forecast": forecast.to_tool_dict(),
                    "restrictions": restrictions,
                }
            ),
        },
    ]
    effort = "low" if model == "mistral-large-4-0" else None
    reply = complete_with_retry(
        connections,
        model,
        messages,
        [submit_spec()],
        reasoning_effort=effort,
        retry_delay_s=retry_delay_s,
    )
    calls = reply.get("tool_calls") or []
    for call in calls:
        if call["function"]["name"] == SUBMIT:
            return parse_arguments(call["function"]["arguments"], IRRIGATION_PLAN_SCHEMA)
    raise ToolError("Model did not resubmit a valid plan.")


def _resolve_forecast_record(
    station_id: str,
    supplied: ForecastRecord | None,
    results: dict[str, dict[str, Any]],
) -> ForecastRecord | None:
    if supplied is not None:
        return supplied
    payload = results.get("get_forecast")
    if isinstance(payload, dict) and payload.get("steps"):
        return forecast_record_from_payload(station_id, payload)
    return None


def run_irrigation(
    station_id: str,
    farmer: dict[str, Any],
    connections: Connections,
    *,
    forecast_record: ForecastRecord | None = None,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    specialist_model: str = DEFAULT_SPECIALIST_MODEL,
    specialist_runner: Callable[..., tuple[dict[str, Any], dict[str, dict[str, Any]]]] | None = None,
    retry_delay_s: float = 2.0,
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    tracker = telemetry.RunTracker()
    token = telemetry.bind(tracker)
    try:
        with connections.tracer.start_observation(
            name="orchestrator",
            as_type="agent",
            input={"farmer": farmer},
            metadata={"run_id": run_id, "station_id": station_id},
        ) as root:
            handoff = run_planner(
                connections,
                model,
                "planner",
                IRRIGATION_PLANNER_PROMPT,
                {
                    "farmer": farmer,
                    "specialists": [
                        {"name": name, "tools": list(tools)}
                        for name, (_, tools) in IRRIGATION_SPECIALISTS.items()
                    ],
                },
                IRRIGATION_PLANNER_SCHEMA,
                list(IRRIGATION_SPECIALISTS),
                tracker,
            )
            results: dict[str, dict[str, Any]] = {}
            resolved = forecast_record
            if resolved is not None:
                results["get_forecast"] = resolved.to_tool_dict()
            reports: dict[str, dict[str, Any]] = {}
            planned = order_of(handoff["specialists"], IRRIGATION_SPECIALISTS)
            for name in planned:
                prompt, tool_names = IRRIGATION_SPECIALISTS[name]
                label = "Data" if name == "data" else "Forecast & Anomaly"
                if specialist_runner is not None:
                    report, tool_results = specialist_runner(
                        label, prompt, tool_names, station_id, tracker
                    )
                else:
                    report, tool_results, resolved = run_specialist(
                        label,
                        prompt,
                        tool_names,
                        station_id,
                        tracker,
                        connections,
                        model=specialist_model,
                        forecast_record=resolved,
                    )
                results.update(tool_results)
                reports[name] = report
            review = run_critic(
                connections,
                judge_model,
                "critic",
                IRRIGATION_CRITIC_PROMPT,
                {
                    "farmer": farmer,
                    "specialist_reports": reports,
                    "forecast": results.get("get_forecast"),
                    "forecast_last_observation_date": resolved.last_observation_date if resolved else "unknown",
                    "forecast_rain_included": resolved.rain_included if resolved else "unknown",
                    "restrictions": results.get("get_water_restrictions"),
                },
                tracker,
            )
            proposal = run_propose(
                connections,
                judge_model,
                IRRIGATION_SYSTEM_PROMPT,
                {"farm": farmer, "results": results, "critic": review},
                IRRIGATION_PLAN_SCHEMA,
                tracker,
            )
            with tracker.step("Final decision", model, "Check the proposal and submit it for human review"):
                plan, decision_results, resolved = draft_irrigation_plan(
                    station_id,
                    farmer,
                    connections,
                    reports=reports,
                    critique=review,
                    evidence=results,
                    proposal=proposal,
                    forecast_record=resolved,
                    model=model,
                    retry_delay_s=retry_delay_s,
                )
            for name, result in decision_results.items():
                results.setdefault(name, result)
            resolved = _resolve_forecast_record(station_id, resolved, results)
            if resolved is None or not resolved.days:
                raise CopilotError("A stored forecast is required to draft a plan.")
            restrictions = results.get("get_water_restrictions")
            blocking = rules.evaluate_irrigation_blocking_checks(
                plan, resolved, restrictions, farmer=farmer
            )
            with connections.tracer.start_observation(
                name="blocking-checks", input={"attempt": 1}
            ) as check_span:
                check_span.update(
                    output={
                        "passed": blocking.passed,
                        "checks": blocking.checks,
                        "errors": list(blocking.errors),
                    },
                    **({} if blocking.passed else {"level": "WARNING", "status_message": "; ".join(blocking.errors)}),
                )

            retried = False
            if not blocking.passed:
                retried = True
                with tracker.step(
                    "Safety retry", model, "Fix blocking safety check errors and resubmit"
                ) as retry_entry:
                    try:
                        plan = _retry_irrigation_plan(
                            connections,
                            model,
                            farmer,
                            resolved,
                            restrictions,
                            plan,
                            blocking.errors,
                            retry_delay_s=retry_delay_s,
                        )
                    except (ToolError, *connections.llm.error_types) as error:
                        retry_entry["status"] = "error"
                        retry_entry["detail"] = str(error)
                        blocking = rules.BlockingCheckResult(
                            passed=False,
                            checks=blocking.checks,
                            errors=(*blocking.errors, f"Retry failed: {error}"),
                        )
                    else:
                        blocking = rules.evaluate_irrigation_blocking_checks(
                            plan, resolved, restrictions, farmer=farmer
                        )
                with connections.tracer.start_observation(
                    name="blocking-checks", input={"attempt": 2}
                ) as retry_span:
                    retry_span.update(
                        output={
                            "passed": blocking.passed,
                            "checks": blocking.checks,
                            "errors": list(blocking.errors),
                        },
                        **({} if blocking.passed else {"level": "ERROR", "status_message": "; ".join(blocking.errors)}),
                    )

            for name, value in blocking.checks.items():
                root.score_trace(name=name, value=value)
            root.score_trace(
                name="blocking_checks_passed",
                value=float(blocking.passed),
                comment="; ".join(blocking.errors) if blocking.errors else None,
            )

            if not blocking.passed:
                trace_url = connections.tracer.get_trace_url(root.trace_id)
                message = "; ".join(blocking.errors)
                root.update(
                    level="ERROR",
                    status_message=message,
                    output={
                        "status": "rejected",
                        "errors": list(blocking.errors),
                        "blocking_checks": blocking.checks,
                    },
                )
                raise PlanRejectedError(
                    blocking.errors,
                    checks=blocking.checks,
                    trace_id=root.trace_id,
                    trace_url=trace_url,
                )

            checks = rules.irrigation_rule_checks(
                plan, resolved, restrictions, tool_results=results
            )
            gates = rules.irrigation_risk_gates(plan, resolved, planned, reports)
            for name, value in {**checks, **gates}.items():
                root.score_trace(name=name, value=value)
            with tracker.step("Judge", judge_model, "Rule gates and judge scores"):
                verdict = run_judge(
                    connections,
                    judge_model,
                    IRRIGATION_JUDGE_PROMPT,
                    IRRIGATION_VERDICT_SCHEMA,
                    ("groundedness", "clarity", "no_extra_withdrawal"),
                    {
                        "plan": plan,
                        "forecast": resolved.to_tool_dict(),
                        "restrictions": restrictions,
                    },
                )
            if verdict:
                for name in ("groundedness", "clarity", "no_extra_withdrawal"):
                    root.score_trace(
                        name=f"judge_{name}",
                        value=float(verdict[name]),
                        comment=verdict["reason"],
                    )
            evaluations = {**blocking.checks, **checks, **gates}
            if verdict:
                evaluations.update(
                    {
                        f"judge_{name}": float(verdict[name])
                        for name in ("groundedness", "clarity", "no_extra_withdrawal")
                    }
                )
            record = {
                "plan_type": "water",
                "status": "draft",
                "execution_plan": handoff,
                "orchestrator_span_id": root.id,
                "forecast": resolved.to_chart_rows(),
                "observed": [
                    {"date": day["date"], "observed": day["flow_m3s"]}
                    for day in results.get("get_observations", {}).get("days", [])
                ],
                "rain": results.get("get_rain_forecast", {}).get("days", []),
                **plan,
                "data_gaps": plan["data_gaps"] + rules.missing_data(results, restrictions),
                "forecast_issued_at": resolved.forecast_date,
                "forecast_model": resolved.model,
                "forecast_last_observation_date": resolved.last_observation_date,
                "forecast_rain_included": resolved.rain_included,
                "incident": farmer.get("incident"),
                "horizon_days": resolved.horizon_days,
                "specialist_reports": reports,
                "critic": review,
                "blocking_checks": blocking.checks,
                "safety_retried": retried,
                "checks": checks,
                "gates": gates,
                "judge": verdict,
                "workflow": tracker.workflow,
                "metrics": tracker.metrics(),
                "trace_url": connections.tracer.get_trace_url(root.trace_id),
                "queries": tracker.queries,
                "evaluations": evaluations,
            }
            connections.plans.save_output(
                run_id, station_id, "plan", json.dumps(record), "draft", root.trace_id
            )
            root.update(output=record, metadata={"metrics": record["metrics"]})
        return {
            "run_id": run_id,
            "station_id": station_id,
            "trace_id": root.trace_id,
            **record,
        }
    finally:
        telemetry.unbind(token)
        connections.tracer.flush()


def run_fluvial(
    station_id: str,
    vessel_key: str,
    vessel_label: str,
    q20_m3_s: float,
    connections: Connections,
    *,
    incident: dict[str, Any] | None = None,
    forecast_record: ForecastRecord | None = None,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    specialist_model: str = DEFAULT_SPECIALIST_MODEL,
    specialist_runner: Callable[..., tuple[dict[str, Any], dict[str, dict[str, Any]]]] | None = None,
    retry_delay_s: float = 2.0,
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    tracker = telemetry.RunTracker()
    token = telemetry.bind(tracker)
    try:
        with connections.tracer.start_observation(
            name="orchestrator",
            as_type="agent",
            metadata={"run_id": run_id, "station_id": station_id, "vessel": vessel_key},
        ) as root:
            with tracker.step(
                "Forecast gate", "server", "Forecast read and validation"
            ) as entry:
                if forecast_record is not None:
                    resolved = forecast_record
                else:
                    with connections.tracer.start_observation(
                        name="get_forecast", as_type="tool", input={"station_id": station_id}
                    ) as span:
                        resolved = connections.hydrology.get_forecast(station_id)
                        span.update(output=resolved.to_tool_dict())

                if not rules.validate_forecast_record(resolved):
                    entry["status"] = "failed"
                    root.score_trace(name="gate_flow_bounds", value=0.0)
                    raise ToolError(
                        "The station's forecast is incomplete or invalid."
                    )
                root.score_trace(name="gate_flow_bounds", value=1.0)

            steps = resolved.days[:14]
            trimmed = ForecastRecord(
                station_id=resolved.station_id,
                forecast_date=resolved.forecast_date,
                unit=resolved.unit,
                model=resolved.model,
                days=steps,
                last_observation_date=resolved.last_observation_date,
                rain_included=resolved.rain_included,
            )
            evidence: dict[str, Any] = {
                "forecast": trimmed.to_tool_dict(),
                "forecast_last_observation_date": trimmed.last_observation_date,
                "forecast_rain_included": trimmed.rain_included,
                "vessel": vessel_label,
                "q20_m3_s": q20_m3_s,
                "incident": incident,
            }
            handoff = run_planner(
                connections,
                model,
                "fluvial-planner",
                FLUVIAL_PLANNER_PROMPT,
                {
                    "vessel": vessel_label,
                    "q20_m3_s": q20_m3_s,
                    "specialists": list(FLUVIAL_SPECIALISTS),
                },
                FLUVIAL_PLANNER_SCHEMA,
                list(FLUVIAL_SPECIALISTS),
                tracker,
            )
            reports: dict[str, dict[str, Any]] = {}
            evidence["tool_results"] = {}
            planned = order_of(handoff["specialists"], FLUVIAL_SPECIALISTS)
            for name in planned:
                tool_names = ("get_anomaly_scores",) if name == "flow" else (
                    "get_observations", "get_rain_forecast",
                )
                label = "Forecast & Anomaly" if name == "flow" else "Data"
                if specialist_runner is not None:
                    report, readings = specialist_runner(
                        label,
                        FLUVIAL_SPECIALISTS[name],
                        tool_names,
                        station_id,
                        tracker,
                        evidence=evidence,
                    )
                else:
                    report, readings, _ = run_specialist(
                        label,
                        FLUVIAL_SPECIALISTS[name],
                        tool_names,
                        station_id,
                        tracker,
                        connections,
                        model=specialist_model,
                        evidence=evidence,
                        forecast_record=trimmed,
                    )
                reports[name] = report
                evidence["tool_results"].update(readings)
            review = run_critic(
                connections,
                judge_model,
                "fluvial-critic",
                FLUVIAL_CRITIC_PROMPT,
                {"evidence": evidence, "specialist_reports": reports},
                tracker,
            )

            proposal = run_propose(
                connections,
                judge_model,
                FLUVIAL_SYSTEM_PROMPT,
                {**evidence, "critic": review},
                FLUVIAL_PLAN_SCHEMA,
                tracker,
            )
            messages = [
                {"role": "system", "content": FLUVIAL_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            **evidence,
                            "specialist_reports": reports,
                            "critic": review,
                            "drafter_proposal": proposal,
                        }
                    ),
                },
            ]
            submit = submit_spec(
                FLUVIAL_PLAN_SCHEMA,
                "Submit a navigation planning draft for human review.",
            )
            effort = "low" if model == "mistral-large-4-0" else None
            with tracker.step("Final decision", model, "Check the proposal and submit it for human review"):
                reply = complete_with_retry(
                    connections,
                    model,
                    messages,
                    [submit],
                    reasoning_effort=effort,
                    retry_delay_s=retry_delay_s,
                )
                with connections.tracer.start_observation(
                    name=SUBMIT, as_type="tool", input=reply
                ) as span:
                    try:
                        calls = reply.get("tool_calls", [])
                        if len(calls) != 1 or calls[0]["function"]["name"] != SUBMIT:
                            raise ToolError("Mistral did not submit a transport draft.")
                        try:
                            plan = parse_arguments(calls[0]["function"]["arguments"], FLUVIAL_PLAN_SCHEMA)
                        except ToolError as error:
                            raise ToolError("Mistral returned an invalid transport draft.") from error
                        if not rules.fluvial_dates_valid(plan, trimmed):
                            raise ToolError("The draft must cover every forecast date exactly once.")
                    except ToolError:
                        root.score_trace(name="rule_fluvial_valid_draft", value=0.0)
                        raise
                    span.update(output={"status": "received"})
            root.score_trace(name="rule_fluvial_valid_draft", value=1.0)

            with tracker.step("Judge", judge_model, "Judge scores the final decision"):
                verdict = run_judge(
                    connections,
                    judge_model,
                    FLUVIAL_JUDGE_PROMPT,
                    FLUVIAL_VERDICT_SCHEMA,
                    ("groundedness", "clarity", "respects_limits"),
                    {**evidence, "specialist_reports": reports, "plan": plan},
                )
            gates = rules.fluvial_risk_gates(trimmed, planned, reports)
            if verdict:
                for name in ("groundedness", "clarity", "respects_limits"):
                    root.score_trace(
                        name=f"judge_{name}",
                        value=float(verdict[name]),
                        comment=verdict["reason"],
                    )
            evaluations = {"rule_fluvial_valid_draft": 1.0, **gates}
            if verdict:
                evaluations.update(
                    {
                        f"judge_{name}": float(verdict[name])
                        for name in ("groundedness", "clarity", "respects_limits")
                    }
                )

            record = {
                **plan,
                **evidence,
                "plan_type": "fluvial",
                "execution_plan": handoff,
                "orchestrator_span_id": root.id,
                "station_id": station_id,
                "vessel_key": vessel_key,
                "status": "draft",
                "specialist_reports": reports,
                "critic": review,
                "gates": gates,
                "judge": verdict,
                "workflow": tracker.workflow,
                "metrics": tracker.metrics(),
                "trace_url": connections.tracer.get_trace_url(root.trace_id),
                "queries": tracker.queries,
                "evaluations": evaluations,
            }
            connections.plans.save_output(
                run_id, station_id, "plan", json.dumps(record), "draft", root.trace_id
            )
            root.update(output=record, metadata={"metrics": record["metrics"]})
            return {**record, "run_id": run_id, "trace_id": root.trace_id}
    finally:
        telemetry.unbind(token)
        connections.tracer.flush()


def run_review(
    draft: dict[str, Any],
    approved: bool,
    reviewer: str,
    passcode: str,
    *,
    plans: PlanStore,
    tracer: Tracer,
    designated_reviewer: str,
    expected_passcode: str,
    lock: threading.Lock | None = None,
    logger: logging.Logger | None = None,
) -> str:
    designated = designated_reviewer.strip()
    if not designated or not expected_passcode:
        raise ReviewError(
            "Set COPILOT_REVIEWER and COPILOT_REVIEWER_PASSCODE to enable review."
        )
    if reviewer.strip().casefold() != designated.casefold() or not hmac.compare_digest(
        passcode.encode(), expected_passcode.encode()
    ):
        raise ReviewError("Only the designated reviewer can approve or reject.")
    status = "approved" if approved else "rejected"
    trace_context = {"trace_id": draft["trace_id"]}
    if draft.get("orchestrator_span_id"):
        trace_context["parent_span_id"] = draft["orchestrator_span_id"]
    guard = lock if lock is not None else DEFAULT_REVIEW_LOCK
    with (
        guard,
        tracer.start_observation(
            trace_context=trace_context,
            name="review",
            input={"run_id": draft["run_id"], "status": status},
        ),
    ):
        if plans.decision(draft["run_id"]):
            raise ReviewError("This draft already has a decision.")
        plans.save_output(
            draft["run_id"],
            draft["station_id"],
            "decision",
            status,
            status,
            draft["trace_id"],
            reviewer=designated,
        )
    try:
        tracer.create_score(
            name="reviewer_decision", value=float(approved), trace_id=draft["trace_id"]
        )
        tracer.flush()
    except Exception as error:
        (logger or logging.getLogger(__name__)).warning(
            "Could not trace the saved review: %s", type(error).__name__
        )
    return status


# Keep reference to ports module clean for static inspection.
_ = ports.Connections
