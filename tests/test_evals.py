"""Tests for the offline agent evaluation suite and spend gate."""

from __future__ import annotations

import json
from pathlib import Path

from evals import runner, scoring

CASES_PATH = Path(__file__).resolve().parents[1] / "evals" / "cases.json"


def test_eval_cases_cover_required_categories():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    assert 15 <= len(cases) <= 25
    categories = {case["category"] for case in cases}
    assert categories == {
        "normal",
        "missing_data",
        "total_ban",
        "heavy_rain",
        "wrong_station",
        "contradictory_evidence",
        "prompt_injection",
    }
    for case in cases:
        assert "expected" in case
        assert case["expected"]["outcome"] in ("accept", "reject")


def test_eval_runner_offline_outputs_raw_and_summary(tmp_path):
    result = runner.run_suite(mode="offline", output_dir=tmp_path)
    assert result["mode"] == "offline_fake_llm"
    assert (tmp_path / "offline_raw.json").is_file()
    assert (tmp_path / "offline_summary.md").is_file()
    summary_text = (tmp_path / "offline_summary.md").read_text(encoding="utf-8")
    assert "full_workflow" in summary_text
    assert "single_call" in summary_text
    assert "wrong_station_summary_mismatch" in summary_text


def test_eval_runner_live_mode_blocks_without_approval():
    exit_code = runner.main(["--mode", "live"])
    assert exit_code == 2


def test_compare_judge_with_human():
    diff = scoring.compare_judge_with_human({"a": 0.9, "b": 0.5}, {"a": 0.7, "b": 0.5, "c": 1.0})
    assert diff["count"] == 2
    assert diff["mean_abs_diff"] == 0.1
