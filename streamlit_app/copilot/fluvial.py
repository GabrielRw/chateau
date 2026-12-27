"""Compatibility facade for fluvial transport recommendations using the shared workflow."""

from __future__ import annotations

from typing import Any

from copilot import adapters, agent, specialists, workflow
from copilot.ports import Connections
from copilot.records import ForecastRecord

ACTIONS = workflow.FLUVIAL_ACTIONS
PLAN_SCHEMA = workflow.FLUVIAL_PLAN_SCHEMA
SPECIALISTS = workflow.FLUVIAL_SPECIALISTS
PLANNER_SCHEMA = workflow.FLUVIAL_PLANNER_SCHEMA
PLANNER_PROMPT = workflow.FLUVIAL_PLANNER_PROMPT
SYSTEM_PROMPT = workflow.FLUVIAL_SYSTEM_PROMPT
JUDGE_PROMPT = workflow.FLUVIAL_JUDGE_PROMPT
CRITIC_PROMPT = workflow.FLUVIAL_CRITIC_PROMPT
VERDICT_SCHEMA = workflow.FLUVIAL_VERDICT_SCHEMA


def order_of(names: list[str]) -> list[str]:
    return workflow.order_of(names, SPECIALISTS)


def run(
    station_id: str,
    vessel_key: str,
    vessel_label: str,
    q20_m3_s: float,
    *,
    incident: dict[str, Any] | None = None,
    connections: Connections | None = None,
    forecast_record: ForecastRecord | None = None,
) -> dict[str, Any]:
    conn = connections or adapters.live_connections(tracer_override=agent.tracer)
    runner = specialists.run if connections is None else None
    return workflow.run_fluvial(
        station_id,
        vessel_key,
        vessel_label,
        q20_m3_s,
        conn,
        incident=incident,
        forecast_record=forecast_record,
        model=agent.MODEL,
        judge_model=agent.JUDGE_MODEL,
        specialist_model=specialists.SPECIALIST_MODEL,
        specialist_runner=runner,
    )
