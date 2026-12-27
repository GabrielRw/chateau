"""Chronological split constants and forecast issue date generators."""

from __future__ import annotations

from datetime import date, timedelta

WARMUP_START = "2011-01-01"
TRAIN_START = "2012-01-01"
TRAIN_END = "2019-12-31"
VAL_START = "2020-01-01"
VAL_END = "2021-12-31"
TEST_START = "2022-06-01"
TEST_END = "2025-11-30"

HORIZON = 14
ISSUE_FREQ_DAYS = 14


def issue_dates(
    start: str,
    end: str,
    *,
    horizon: int = HORIZON,
    step_days: int = ISSUE_FREQ_DAYS,
) -> list[date]:
    """Return forecast issue dates whose target windows stay inside [start, end].

    Each forecast issued on date d predicts target days (d + 1, d + horizon].
    When step_days >= horizon, consecutive target windows do not overlap.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if step_days < 1:
        raise ValueError("step_days must be at least 1")

    start_d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)
    last_issue = end_d - timedelta(days=horizon)

    dates: list[date] = []
    current = start_d
    while current <= last_issue:
        dates.append(current)
        current += timedelta(days=step_days)
    return dates


def val_issue_dates() -> list[date]:
    """Return validation period forecast issue dates."""
    return issue_dates(VAL_START, VAL_END)


def test_issue_dates() -> list[date]:
    """Return test period forecast issue dates."""
    return issue_dates(TEST_START, TEST_END)
