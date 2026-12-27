"""Tests for incremental weather refresh in ingest/load_openmeteo.py."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

from ingest import load_openmeteo


def _fake_frames(stations, url, params, kind):
    today = date.today()
    rows = []
    for s in stations:
        for offset in (-2, -1, 0, 1):
            rows.append({
                "station_id": s["station_id"],
                "date": today + timedelta(days=offset),
                "kind": kind,
                "precip_mm": 1.0,
                "temp_c": 10.0,
                "et0_mm": 2.0,
                "issued_at": today,
            })
    return pd.DataFrame(rows)


def test_refresh_recent_skips_archive_for_already_loaded_stations():
    ch = MagicMock()
    ch.query.return_value.result_rows = [("DONE_1",)]
    stations = [
        {"station_id": "DONE_1", "lat": 46.0, "lon": 5.0},
        {"station_id": "NEW_1", "lat": 47.0, "lon": 6.0},
    ]
    calls = []

    def fake_frames_spy(batch, url, params, kind):
        calls.append(([s["station_id"] for s in batch], url, kind))
        return _fake_frames(batch, url, params, kind)

    with (
        patch.object(load_openmeteo, "station_args", return_value=stations),
        patch.object(load_openmeteo, "client", return_value=ch),
        patch.object(load_openmeteo, "frames", side_effect=fake_frames_spy),
    ):
        load_openmeteo.main()

    archive_stations = [sid for batch, url, _ in calls if url == load_openmeteo.ARCHIVE for sid in batch]
    forecast_stations = [sid for batch, url, _ in calls if url == load_openmeteo.FORECAST for sid in batch]
    assert archive_stations == ["NEW_1"]
    assert sorted(forecast_stations) == ["DONE_1", "NEW_1"]
    assert ch.insert_df.call_count == 2
