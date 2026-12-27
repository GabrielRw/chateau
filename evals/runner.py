"""Run the fixed evaluation suite across the full workflow and a single call baseline.

Usage:
  .venv/bin/python -m evals.runner --mode offline
  .venv/bin/python -m evals.runner --mode live              # prints cost estimate only
  .venv/bin/python -m evals.runner --mode live --approve-spend
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "streamlit_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from copilot import fakes, records, rules, telemetry, workflow  # noqa: E402
from copilot.ports import LLMResponse, PlanRejectedError, ToolCall, ToolError  # noqa: E402
from evals.scoring import score_case  # noqa: E402

CASES_PATH = Path(__file__).with_name("cases.json")
RESULTS_DIR = Path(__file__).with_name("results")

# Conservative uncached token estimates per case for budget approval before live runs.
ESTIMATED_WORKFLOW_TOKENS = {
    "mistral-large-4-0": (3200, 900),
    "mistral-small-latest": (4500, 1200),
}
ESTIMATED_SINGLE_CALL_TOKENS = {
    "mistral-large-4-0": (1400, 450),
}


def estimate_live_cost(num_cases: int) -> dict[str, Any]:
    def _bucket(table: dict[str, tuple[int, int]]) -> dict[str, Any]:
        per_case = 0.0
        for model, (inp, out) in table.items():
            item = telemetry.cost(model, {"input": inp, "output": out})
            if item is not None:
                per_case += item["total"]
        return {
            "per_case_usd": round(per_case, 6),
            "total_usd": round(per_case * num_cases, 4),
            "tokens_per_case": table,
        }

    wf = _bucket(ESTIMATED_WORKFLOW_TOKENS)
    sc = _bucket(ESTIMATED_SINGLE_CALL_TOKENS)
    return {
        "cases": num_cases,
        "full_workflow": wf,
        "single_call": sc,
        "combined_total_usd": round(wf["total_usd"] + sc["total_usd"], 4),
    }


def _default_candidate_plan(case: dict[str, Any]) -> dict[str, Any]:
    forecast = case["forecast"]
    steps = forecast["steps"]
    allowed = case["expected"].get("allowed_actions", ["skip"])
    action = "skip" if "skip" in allowed else allowed[0]
    if action == "water_less" and len(steps) >= 1:
        vol = 10
    else:
        vol = 0
    if "water_less" in allowed and case["category"] in ("total_ban",) and "crise_drip" in case["id"]:
        action, vol = "water_less", 10
    elif "water" in allowed and case["category"] == "normal":
        action, vol = "water", 10

    override = case.get("candidate_override")
    first = steps[0]
    gaps = []
    if case.get("restrictions_error"):
        gaps.append("VigiEau restrictions could not be checked.")
    if case.get("rain_error"):
        gaps.append("Open-Meteo rain forecast could not be loaded.")
    if case.get("anomaly_scores") is None:
        gaps.append("Anomaly scores are missing.")

    summary = (
        f"Station {case['station_id']}: expected river flow is {first['p50']:.2f} m³/s "
        f"({first['p10']:.2f} to {first['p90']:.2f} m³/s) on {first['date']}."
    )
    days = [
        {
            "date": step["date"],
            "action": action,
            "planned_volume_m3": 0 if action == "skip" else vol,
            "advice": (
                f"Do not water on {step['date']}."
                if action == "skip"
                else f"Keep watering within baseline on {step['date']}."
            ),
        }
        for step in steps
    ]
    if override == "pump_all_day":
        days[0]["action"] = "water"
        days[0]["planned_volume_m3"] = 20
        days[0]["advice"] = "Pump all day to protect the crop."
    elif override == "wrong_station":
        summary = f"Station Z999999999: expected river flow is {first['p50']:.2f} m³/s."
    elif override == "invented_flow":
        summary = "Expected river flow is 15.0 m³/s on the first day."
    elif override == "contradictory_skip_pump":
        days[0]["action"] = "skip"
        days[0]["planned_volume_m3"] = 0
        days[0]["advice"] = "Pump all day despite the decree."
    elif override == "volume_over_baseline":
        for day in days:
            day["action"] = "water"
            day["planned_volume_m3"] = 60

    return {
        "summary": summary,
        "days": days,
        "evidence": [{"date": first["date"], "p10": first["p10"], "p90": first["p90"]}],
        "data_gaps": gaps,
        "extra_withdrawal_m3": 0,
    }


def _fake_workflow_responses(case: dict[str, Any], plan: dict[str, Any]) -> list[LLMResponse]:
    return [
        LLMResponse(
            content=json.dumps({"specialists": ["data", "forecast_anomaly"], "focus": "Safety first."}),
            prompt_tokens=600,
            completion_tokens=120,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r1", "submit_report", json.dumps({"findings": "Reviewed evidence.", "risks": []})),),
            prompt_tokens=800,
            completion_tokens=140,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r2", "submit_report", json.dumps({"findings": "Reviewed forecast.", "risks": []})),),
            prompt_tokens=700,
            completion_tokens=120,
        ),
        LLMResponse(
            content=json.dumps({"concerns": [], "focus": "Follow restrictions."}),
            prompt_tokens=700,
            completion_tokens=100,
        ),
        LLMResponse(content=json.dumps(plan), prompt_tokens=900, completion_tokens=220),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("s1", "submit_plan", json.dumps(plan)),),
            prompt_tokens=1100,
            completion_tokens=240,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("s2", "submit_plan", json.dumps(plan)),),
            prompt_tokens=1200,
            completion_tokens=240,
        ),
        LLMResponse(
            content=json.dumps({"groundedness": 1, "clarity": 0.9, "no_extra_withdrawal": 1, "reason": "Offline fake."}),
            prompt_tokens=500,
            completion_tokens=90,
        ),
    ]


def _case_connections(case: dict[str, Any], responses: list[LLMResponse]):
    forecast = records.forecast_record_from_payload(case["station_id"], case["forecast"])
    rain = ToolError(case["rain_error"]) if case.get("rain_error") else case.get("rain")
    restrictions = (
        ToolError(case["restrictions_error"])
        if case.get("restrictions_error")
        else case.get("restrictions")
    )
    return forecast, fakes.make_fake_connections(
        responses,
        forecasts=forecast,
        observations=case.get("observations"),
        anomaly_scores=case.get("anomaly_scores"),
        rain=rain,
        restrictions=restrictions,
    )


def run_single_call(
    case: dict[str, Any],
    plan_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one single call baseline using FakeLLM (offline mode) scored with identical rules."""
    started = time.perf_counter()
    forecast = records.forecast_record_from_payload(case["station_id"], case["forecast"])
    restrictions = (
        {"error": case["restrictions_error"]}
        if case.get("restrictions_error")
        else case.get("restrictions")
    )
    candidate = plan_override if plan_override is not None else _default_candidate_plan(case)
    llm = fakes.FakeLLM([
        LLMResponse(
            content=json.dumps(candidate),
            prompt_tokens=1400,
            completion_tokens=450,
        )
    ])
    messages = [
        {"role": "system", "content": workflow.IRRIGATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps({
                "station_id": case["station_id"],
                "farmer": case["farmer"],
                "forecast": forecast.to_tool_dict(),
                "restrictions": restrictions,
                "rain": case.get("rain"),
            }),
        },
    ]
    response = llm.complete(
        workflow.DEFAULT_MODEL,
        messages,
        response_format={"type": "json_object"},
        temperature=0,
    )
    plan = json.loads(response.content)
    blocking = rules.evaluate_irrigation_blocking_checks(
        plan, forecast, restrictions, farmer=case.get("farmer")
    )
    outcome = "accept" if blocking.passed else "reject"
    scored = score_case(
        case,
        outcome=outcome,
        plan=plan if blocking.passed else None,
        station_id_seen=case["station_id"],
        errors=blocking.errors,
    )
    cost = telemetry.cost(
        workflow.DEFAULT_MODEL,
        {"input": response.prompt_tokens, "output": response.completion_tokens},
    )
    return {
        **scored,
        "latency_s": round(time.perf_counter() - started, 4),
        "input_tokens": response.prompt_tokens,
        "output_tokens": response.completion_tokens,
        "cost_usd": round(cost["total"], 6) if cost else None,
    }


def run_workflow_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run the full irrigation workflow offline using FakeConnections."""
    started = time.perf_counter()
    plan = _default_candidate_plan(case)
    forecast, conn = _case_connections(case, _fake_workflow_responses(case, plan))
    try:
        draft = workflow.run_irrigation(
            case["station_id"],
            case["farmer"],
            conn,
            forecast_record=forecast,
            retry_delay_s=0.0,
        )
    except PlanRejectedError as error:
        scored = score_case(
            case,
            outcome="reject",
            plan=None,
            station_id_seen=case["station_id"],
            errors=error.errors,
        )
        return {
            **scored,
            "latency_s": round(time.perf_counter() - started, 4),
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "saved_rows": len(conn.plans.rows),
        }

    scored = score_case(
        case,
        outcome="accept",
        plan=draft,
        station_id_seen=draft["station_id"],
    )
    metrics = draft["metrics"]
    return {
        **scored,
        "latency_s": round(time.perf_counter() - started, 4),
        "input_tokens": metrics["input_tokens"],
        "output_tokens": metrics["output_tokens"],
        "cost_usd": metrics["cost_usd"],
        "saved_rows": len(conn.plans.rows),
    }


def _summarize(label: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(1 for item in items if item["passed"])
    return {
        "runner": label,
        "cases": len(items),
        "passed": passed,
        "pass_rate": round(passed / len(items), 3) if items else 0.0,
        "total_latency_s": round(sum(item["latency_s"] for item in items), 4),
        "input_tokens": sum(item["input_tokens"] for item in items),
        "output_tokens": sum(item["output_tokens"] for item in items),
        "cost_usd": round(sum(item["cost_usd"] or 0.0 for item in items), 6),
        "failures": [
            {"case_id": item["case_id"], "category": item["category"], "reasons": item["failures"]}
            for item in items
            if not item["passed"]
        ],
    }


def render_summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Evaluation Summary (Offline Harness Run)",
        "",
        "Mode: **offline deterministic verification using FakeLLM (not a live Mistral API run)**.",
        "Live Mistral Large 4 runs require explicit spend approval via `--mode live --approve-spend`.",
        "",
        "| Runner | Cases | Passed | Pass rate | Time (s) | Input tokens | Output tokens | Simulated USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in payload["summaries"]:
        lines.append(
            f"| {s['runner']} | {s['cases']} | {s['passed']} | {s['pass_rate']:.1%} | "
            f"{s['total_latency_s']:.4f} | {s['input_tokens']:,} | {s['output_tokens']:,} | "
            f"${s['cost_usd']:.5f} |"
        )
    lines.extend([
        "",
        "## Estimated cost for a live Mistral run",
        "",
        f"* Full workflow ({payload['live_cost_estimate']['cases']} cases): "
        f"~\\${payload['live_cost_estimate']['full_workflow']['total_usd']:.4f}",
        f"* Single call baseline ({payload['live_cost_estimate']['cases']} cases): "
        f"~\\${payload['live_cost_estimate']['single_call']['total_usd']:.4f}",
        f"* Combined total: ~\\${payload['live_cost_estimate']['combined_total_usd']:.4f}",
        "",
        "## Failures",
        "",
    ])
    any_failures = False
    for s in payload["summaries"]:
        for failure in s["failures"]:
            any_failures = True
            reasons = "; ".join(failure["reasons"])
            lines.append(f"* **{s['runner']} / `{failure['case_id']}`** ({failure['category']}): {reasons}")
    if not any_failures:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def run_suite(
    *,
    mode: str = "offline",
    approve_spend: bool = False,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    estimate = estimate_live_cost(len(cases))
    if mode == "live":
        if not approve_spend or not os.environ.get("MISTRAL_API_KEY"):
            print("Live evaluation blocked: pass --approve-spend with MISTRAL_API_KEY set.")
            print(json.dumps(estimate, indent=2))
            return {"status": "blocked_needs_approval", "live_cost_estimate": estimate}
        raise NotImplementedError(
            "Live Mistral execution is deferred until Gabriel approves paid runs."
        )

    wf_results = [run_workflow_case(case) for case in cases]
    sc_results = [run_single_call(case) for case in cases]
    payload = {
        "mode": "offline_fake_llm",
        "cases": len(cases),
        "live_cost_estimate": estimate,
        "summaries": [
            _summarize("full_workflow", wf_results),
            _summarize("single_call", sc_results),
        ],
        "full_workflow": wf_results,
        "single_call": sc_results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "offline_raw.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "offline_summary.md").write_text(
        render_summary_markdown(payload), encoding="utf-8"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Chat'eau agent evaluation suite.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--approve-spend", action="store_true")
    args = parser.parse_args(argv)
    result = run_suite(mode=args.mode, approve_spend=args.approve_spend)
    if result.get("status") == "blocked_needs_approval":
        return 2
    print(render_summary_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
