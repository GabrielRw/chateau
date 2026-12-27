"""Live service adapters connecting recommendation workflows to Mistral, ClickHouse, HTTP APIs, and Langfuse."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import httpx2
import requests
from clickhouse_connect.driver.exceptions import ClickHouseError
from mistralai.client.errors import NoResponseError
from mistralai.client.errors.mistralerror import MistralError
from mistralai.client.types import UNSET

from copilot import services, tools
from copilot.ports import Connections, LLMResponse, ToolCall
from copilot.records import ForecastRecord, forecast_record_from_payload


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content or () if part.type == "text")


class MistralLLM:
    error_types: tuple[type[Exception], ...] = (MistralError, NoResponseError, httpx2.HTTPError)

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
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort if reasoning_effort is not None else UNSET,
            "timeout_ms": timeout_ms,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format
        response = services.mistral().chat.complete(**kwargs)
        message = response.choices[0].message
        calls = tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments
                if isinstance(call.function.arguments, str)
                else json.dumps(call.function.arguments),
            )
            for call in (message.tool_calls or ())
        )
        return LLMResponse(
            content=message_text(message.content),
            tool_calls=calls,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )


class ClickHouseHydrology:
    error_types: tuple[type[Exception], ...] = (ClickHouseError,)

    def get_forecast(self, station_id: str) -> ForecastRecord:
        payload = tools.get_forecast(station_id)
        return forecast_record_from_payload(station_id, payload)

    def get_observations(self, station_id: str, days: int) -> dict[str, Any]:
        return tools.get_observations(station_id, days)

    def get_anomaly_scores(self, station_id: str) -> dict[str, Any]:
        return tools.get_anomaly_scores(station_id)


class OpenMeteoWeather:
    error_types: tuple[type[Exception], ...] = (ClickHouseError, requests.RequestException)

    def get_rain_forecast(
        self, station_id: str, forecast: ForecastRecord | None = None
    ) -> dict[str, Any]:
        return tools.get_rain_forecast(station_id)


class VigiEauRestrictions:
    error_types: tuple[type[Exception], ...] = (ClickHouseError, requests.RequestException)

    def get_water_restrictions(self, station_id: str) -> dict[str, Any]:
        return tools.get_water_restrictions(station_id)


class ClickHousePlanStore:
    def save_output(
        self,
        run_id: str,
        station_id: str,
        kind: str,
        content: str,
        status: str,
        trace_id: str,
        reviewer: str = "",
    ) -> None:
        services.save_output(run_id, station_id, kind, content, status, trace_id, reviewer=reviewer)

    def latest_draft(
        self, station_id: str, vessel_key: str = ""
    ) -> dict[str, Any] | None:
        return services.latest_draft(station_id, vessel_key)

    def decision(self, run_id: str) -> dict[str, Any] | None:
        return services.decision(run_id)


class LangfuseTracer:
    def __init__(self, client: Any = None) -> None:
        self._client = client if client is not None else services.tracer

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
    ):
        kwargs: dict[str, Any] = {"name": name}
        if as_type is not None:
            kwargs["as_type"] = as_type
        if model is not None:
            kwargs["model"] = model
        if input is not None:
            kwargs["input"] = input
        if metadata is not None:
            kwargs["metadata"] = dict(metadata)
        if model_parameters is not None:
            kwargs["model_parameters"] = dict(model_parameters)
        if trace_context is not None:
            kwargs["trace_context"] = dict(trace_context)
        return self._client.start_as_current_observation(**kwargs)

    def create_score(
        self, *, name: str, value: float, trace_id: str, comment: str | None = None
    ) -> Any:
        kwargs: dict[str, Any] = {"name": name, "value": value, "trace_id": trace_id}
        if comment is not None:
            kwargs["comment"] = comment
        return self._client.create_score(**kwargs)

    def get_trace_url(self, trace_id: str) -> str:
        try:
            return self._client.get_trace_url(trace_id=trace_id) or ""
        except Exception:
            return ""

    def flush(self) -> None:
        self._client.flush()


def live_connections(*, tracer_override: Any = None) -> Connections:
    return Connections(
        llm=MistralLLM(),
        hydrology=ClickHouseHydrology(),
        weather=OpenMeteoWeather(),
        restrictions=VigiEauRestrictions(),
        plans=ClickHousePlanStore(),
        tracer=LangfuseTracer(tracer_override),
    )
