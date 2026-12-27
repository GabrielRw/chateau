"""In memory fake connections for offline recommendation workflow tests."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from typing import Any

from copilot.ports import Connections, LLMResponse, ToolError
from copilot.records import ForecastRecord


class FakeModelError(Exception):
    def __init__(self, message: str = "fake model error", *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeLLM:
    error_types: tuple[type[Exception], ...] = (FakeModelError,)

    def __init__(self, responses: Iterable[LLMResponse | Exception] = ()) -> None:
        self._queue: list[LLMResponse | Exception] = list(responses)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
                "response_format": response_format,
                "temperature": temperature,
                "reasoning_effort": reasoning_effort,
                "timeout_ms": timeout_ms,
            }
        )
        if not self._queue:
            raise AssertionError(f"FakeLLM ran out of responses on call {len(self.calls)} ({model}).")
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeHydrology:
    error_types: tuple[type[Exception], ...] = ()

    def __init__(
        self,
        forecasts: dict[str, ForecastRecord] | ForecastRecord | None = None,
        observations: dict[str, Any] | None = None,
        anomaly_scores: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(forecasts, ForecastRecord):
            self._forecasts = {forecasts.station_id: forecasts}
        else:
            self._forecasts = dict(forecasts or {})
        self._observations = observations
        self._anomaly_scores = anomaly_scores
        self.calls: list[tuple[str, Any]] = []

    def get_forecast(self, station_id: str) -> ForecastRecord:
        self.calls.append(("get_forecast", station_id))
        record = self._forecasts.get(station_id)
        if record is None:
            raise ToolError("No Timestral forecast is stored for this station.")
        return record

    def get_observations(self, station_id: str, days: int) -> dict[str, Any]:
        self.calls.append(("get_observations", (station_id, days)))
        if self._observations is None:
            raise ToolError("No observed flow is stored up to the forecast date.")
        return self._observations

    def get_anomaly_scores(self, station_id: str) -> dict[str, Any]:
        self.calls.append(("get_anomaly_scores", station_id))
        if self._anomaly_scores is None:
            raise ToolError("No Timestral anomaly score is stored for this station.")
        return self._anomaly_scores


class FakeWeather:
    error_types: tuple[type[Exception], ...] = ()

    def __init__(self, payload: dict[str, Any] | Exception | None = None) -> None:
        self._payload = payload
        self.calls: list[tuple[str, str | None]] = []

    def get_rain_forecast(
        self, station_id: str, forecast: ForecastRecord | None = None
    ) -> dict[str, Any]:
        self.calls.append((station_id, forecast.forecast_date if forecast else None))
        if isinstance(self._payload, Exception):
            raise self._payload
        if self._payload is None:
            raise ToolError("No rain forecast is stored.")
        return self._payload


class FakeRestrictions:
    error_types: tuple[type[Exception], ...] = ()

    def __init__(self, payload: dict[str, Any] | Exception | None = None) -> None:
        self._payload = payload
        self.calls: list[str] = []

    def get_water_restrictions(self, station_id: str) -> dict[str, Any]:
        self.calls.append(station_id)
        if isinstance(self._payload, Exception):
            raise self._payload
        if self._payload is None:
            return {"source": "VigiEau", "zones": []}
        return self._payload


class FakePlanStore:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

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
        self.rows.append(
            {
                "run_id": run_id,
                "station_id": station_id,
                "kind": kind,
                "content": content,
                "status": status,
                "trace_id": trace_id,
                "reviewer": reviewer,
            }
        )

    def latest_draft(
        self, station_id: str, vessel_key: str = ""
    ) -> dict[str, Any] | None:
        plan_type = "fluvial" if vessel_key else "water"
        for row in reversed(self.rows):
            if row["station_id"] != station_id or row["kind"] != "plan" or row["status"] != "draft":
                continue
            content = json.loads(row["content"])
            row_type = content.get("plan_type") or "water"
            if row_type != plan_type:
                continue
            if plan_type == "fluvial" and content.get("vessel_key") != vessel_key:
                continue
            return {
                **content,
                "run_id": row["run_id"],
                "station_id": row["station_id"],
                "trace_id": row["trace_id"],
            }
        return None

    def decision(self, run_id: str) -> dict[str, Any] | None:
        for row in self.rows:
            if row["run_id"] == run_id and row["kind"] == "decision":
                return {"status": row["status"], "reviewer": row["reviewer"]}
        return None


class FakeSpan:
    def __init__(
        self,
        tracer: "FakeTracer",
        *,
        name: str,
        as_type: str | None,
        model: str | None,
        input_data: Any,
        metadata: Mapping[str, Any] | None,
        model_parameters: Mapping[str, Any] | None,
        trace_id: str,
        span_id: str,
    ) -> None:
        self._tracer = tracer
        self.id = span_id
        self.trace_id = trace_id
        self.record: dict[str, Any] = {
            "id": span_id,
            "trace_id": trace_id,
            "name": name,
            "as_type": as_type,
            "model": model,
            "input": input_data,
            "metadata": dict(metadata) if metadata else None,
            "model_parameters": dict(model_parameters) if model_parameters else None,
            "updates": [],
        }
        self._tracer.spans.append(self.record)

    def update(self, **kwargs: Any) -> None:
        self.record["updates"].append(kwargs)

    def score_trace(
        self, *, name: str, value: float, comment: str | None = None
    ) -> None:
        self._tracer.scores.append(
            {
                "trace_id": self.trace_id,
                "name": name,
                "value": value,
                "comment": comment,
            }
        )


class FakeTracer:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.flushed = 0

    @contextmanager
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
        trace_id = (
            str(trace_context["trace_id"])
            if trace_context and trace_context.get("trace_id")
            else uuid.uuid4().hex
        )
        span_id = uuid.uuid4().hex[:16]
        span = FakeSpan(
            self,
            name=name,
            as_type=as_type,
            model=model,
            input_data=input,
            metadata=metadata,
            model_parameters=model_parameters,
            trace_id=trace_id,
            span_id=span_id,
        )
        yield span

    def create_score(
        self, *, name: str, value: float, trace_id: str, comment: str | None = None
    ) -> None:
        self.scores.append(
            {
                "trace_id": trace_id,
                "name": name,
                "value": value,
                "comment": comment,
            }
        )

    def get_trace_url(self, trace_id: str) -> str:
        return f"https://fake.langfuse.local/traces/{trace_id}"

    def flush(self) -> None:
        self.flushed += 1


def make_fake_connections(
    responses: Iterable[LLMResponse | Exception] = (),
    *,
    forecasts: dict[str, ForecastRecord] | ForecastRecord | None = None,
    observations: dict[str, Any] | None = None,
    anomaly_scores: dict[str, Any] | None = None,
    rain: dict[str, Any] | Exception | None = None,
    restrictions: dict[str, Any] | Exception | None = None,
    plans: FakePlanStore | None = None,
    tracer: FakeTracer | None = None,
) -> Connections:
    return Connections(
        llm=FakeLLM(responses),
        hydrology=FakeHydrology(
            forecasts=forecasts,
            observations=observations,
            anomaly_scores=anomaly_scores,
        ),
        weather=FakeWeather(rain),
        restrictions=FakeRestrictions(restrictions),
        plans=plans if plans is not None else FakePlanStore(),
        tracer=tracer if tracer is not None else FakeTracer(),
    )
