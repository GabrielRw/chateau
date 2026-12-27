"""Connection protocols and shared types for recommendation workflows."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from jsonschema import ValidationError, validate

from copilot.records import ForecastRecord


class ToolError(Exception):
    pass


class CopilotError(Exception):
    pass


class PlanRejectedError(CopilotError):
    def __init__(
        self,
        errors: tuple[str, ...] | list[str],
        *,
        checks: dict[str, float] | None = None,
        trace_id: str = "",
        trace_url: str = "",
    ) -> None:
        self.errors = tuple(errors)
        self.checks = dict(checks or {})
        self.trace_id = trace_id
        self.trace_url = trace_url
        summary = "; ".join(self.errors) if self.errors else "Plan failed blocking safety checks."
        super().__init__(f"Plan rejected by safety checks: {summary}")


class ReviewError(Exception):
    pass


def parse_arguments(
    arguments: str | dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        validate(parsed, schema)
    except (ValueError, ValidationError) as error:
        message = error.message if isinstance(error, ValidationError) else str(error)
        raise ToolError(f"Invalid arguments: {message}") from error
    return parsed


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    error_types: tuple[type[Exception], ...]

    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        timeout_ms: int = 120_000,
    ) -> LLMResponse: ...


class HydrologyStore(Protocol):
    error_types: tuple[type[Exception], ...]

    def get_forecast(self, station_id: str) -> ForecastRecord: ...

    def get_observations(self, station_id: str, days: int) -> dict[str, Any]: ...

    def get_anomaly_scores(self, station_id: str) -> dict[str, Any]: ...


class WeatherSource(Protocol):
    error_types: tuple[type[Exception], ...]

    def get_rain_forecast(
        self, station_id: str, forecast: ForecastRecord | None = None
    ) -> dict[str, Any]: ...


class RestrictionsSource(Protocol):
    error_types: tuple[type[Exception], ...]

    def get_water_restrictions(self, station_id: str) -> dict[str, Any]: ...


class PlanStore(Protocol):
    def save_output(
        self,
        run_id: str,
        station_id: str,
        kind: str,
        content: str,
        status: str,
        trace_id: str,
        reviewer: str = "",
    ) -> None: ...

    def latest_draft(
        self, station_id: str, vessel_key: str = ""
    ) -> dict[str, Any] | None: ...

    def decision(self, run_id: str) -> dict[str, Any] | None: ...


class TraceSpan(Protocol):
    id: str
    trace_id: str

    def update(self, **kwargs: Any) -> Any: ...

    def score_trace(
        self, *, name: str, value: float, comment: str | None = None
    ) -> Any: ...


class Tracer(Protocol):
    def start_observation(
        self,
        *,
        name: str,
        as_type: str | None = None,
        model: str | None = None,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        model_parameters: Mapping[str, Any] | None = None,
        trace_context: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[TraceSpan]: ...

    def create_score(
        self, *, name: str, value: float, trace_id: str, comment: str | None = None
    ) -> Any: ...

    def get_trace_url(self, trace_id: str) -> str: ...

    def flush(self) -> None: ...


@dataclass(frozen=True)
class Connections:
    llm: LLMClient
    hydrology: HydrologyStore
    weather: WeatherSource
    restrictions: RestrictionsSource
    plans: PlanStore
    tracer: Tracer
