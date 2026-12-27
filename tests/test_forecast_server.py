import json
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from forecast_server import app as server


def predictions(_context, horizon, _known):
    return {name: np.full(horizon, value) for name, value in (("p10", 1), ("p50", 2), ("p90", 3))}


def history(_station, cutoff):
    return pd.Series(2.0, index=pd.date_range(end=cutoff, periods=5))


def test_forecast_does_not_fall_back_to_future_observed_weather():
    client = TestClient(server.app)
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", side_effect=history),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "covariates", return_value=None) as weather,
    ):
        result = client.get(
            "/forecast", params={"station_id": "pilot", "issued_at": "2026-11-20", "horizon": 2},
            headers={"X-Token": "test-token"},
        )
    assert result.status_code == 200
    assert [call.args[-1] for call in weather.call_args_list] == ["forecast"]
    rows = [json.loads(row) for row in result.text.splitlines()]
    assert [row["target_date"] for row in rows] == ["2026-11-21", "2026-11-22"]
    assert all(row["model"] == "timestral-28m" and row["model_size_m"] == 28 for row in rows)


def test_anomaly_records_the_comparison_issue_date():
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", side_effect=history),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "covariates", return_value=None),
    ):
        result = server.anomaly("pilot", date(2026, 12, 4), 2, "test-token")
    rows = [json.loads(row) for row in result.body.splitlines()]
    assert [row["date"] for row in rows] == ["2026-12-03", "2026-12-04"]
    assert all(row["issued_at"] == "2026-12-02" for row in rows)
    assert all(row["score"] == 0 and row["model"] == "timestral-28m" for row in rows)


def test_forecasters_pass_pinned_model_revision():
    from model import features

    server.forecaster.cache_clear()
    features.forecaster.cache_clear()
    try:
        with patch("timestral.TimestralForecaster.from_pretrained") as load:
            server.forecaster()
            features.forecaster()
        assert load.call_count == 2
        for call in load.call_args_list:
            assert call.kwargs["revision"] == features.MODEL_REVISION
    finally:
        server.forecaster.cache_clear()
        features.forecaster.cache_clear()


def _wx_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_flow_ending_yesterday_accepts_weather_fetched_today():
    # Context ends 2026-12-05 (forecast origin), last observed flow is 2026-12-04.
    context = pd.Series(
        [2.0, 2.1, 1.9, np.nan],
        index=pd.date_range("2026-12-02", "2026-12-05", freq="D"),
    )
    wx = _wx_frame([
        {"date": "2026-12-02", "precip_mm": 1.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-03", "precip_mm": 0.0, "temp_c": 5.0, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-04", "precip_mm": 2.0, "temp_c": 5.5, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-05", "precip_mm": 3.0, "temp_c": 6.0, "rank": 2, "issued_at": "2026-12-05"},
        {"date": "2026-12-06", "precip_mm": 4.0, "temp_c": 7.0, "rank": 2, "issued_at": "2026-12-05"},
        {"date": "2026-12-07", "precip_mm": 0.0, "temp_c": 6.5, "rank": 2, "issued_at": "2026-12-05"},
    ])
    with patch.object(server, "weather", return_value=wx) as mock_weather:
        cov = server.covariates("pilot", context, 2, "forecast", as_of=date(2026, 12, 5))
    assert cov is not None
    assert cov.shape == (1, 2, 6)
    assert mock_weather.call_args.args[-1] == date(2026, 12, 5)

    client = TestClient(server.app)
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", return_value=context),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "weather", return_value=wx),
    ):
        result = client.get(
            "/forecast",
            params={
                "station_id": "pilot",
                "issued_at": "2026-12-05",
                "horizon": 2,
                "as_of": "2026-12-05",
            },
            headers={"X-Token": "test-token"},
        )
    assert result.status_code == 200
    rows = [json.loads(row) for row in result.text.splitlines()]
    assert all(row["model"] == "timestral-28m+meteo" for row in rows)


def test_flow_ending_yesterday_with_explicit_as_of_today():
    context = pd.Series(
        [2.0, 2.1, 1.9],
        index=pd.date_range("2026-12-02", "2026-12-04", freq="D"),
    )
    wx = _wx_frame([
        {"date": "2026-12-02", "precip_mm": 1.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-03", "precip_mm": 0.0, "temp_c": 5.0, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-04", "precip_mm": 2.0, "temp_c": 5.5, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-05", "precip_mm": 3.0, "temp_c": 6.0, "rank": 2, "issued_at": "2026-12-05"},
        {"date": "2026-12-06", "precip_mm": 4.0, "temp_c": 7.0, "rank": 2, "issued_at": "2026-12-05"},
    ])
    client = TestClient(server.app)
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", return_value=context),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "weather", return_value=wx),
    ):
        result = client.get(
            "/forecast",
            params={
                "station_id": "pilot",
                "issued_at": "2026-12-04",
                "horizon": 2,
                "as_of": "2026-12-05",
            },
            headers={"X-Token": "test-token"},
        )
    assert result.status_code == 200
    rows = [json.loads(row) for row in result.text.splitlines()]
    assert all(row["model"] == "timestral-28m+meteo" for row in rows)


def test_backtest_rejects_weather_issued_after_forecast_date():
    context = pd.Series(
        [2.0, 2.1, 1.9],
        index=pd.date_range("2026-11-18", "2026-11-20", freq="D"),
    )
    leaked_wx = _wx_frame([
        {"date": "2026-11-18", "precip_mm": 0.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-11-20"},
        {"date": "2026-11-19", "precip_mm": 0.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-11-20"},
        {"date": "2026-11-20", "precip_mm": 0.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-11-20"},
        {"date": "2026-11-21", "precip_mm": 8.0, "temp_c": 7.0, "rank": 2, "issued_at": "2026-11-21"},
        {"date": "2026-11-22", "precip_mm": 5.0, "temp_c": 7.0, "rank": 2, "issued_at": "2026-11-21"},
    ])
    with patch.object(server, "weather", return_value=leaked_wx):
        assert server.covariates("pilot", context, 2, "forecast") is None

    client = TestClient(server.app)
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", return_value=context),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "weather", return_value=leaked_wx),
    ):
        result = client.get(
            "/forecast",
            params={"station_id": "pilot", "issued_at": "2026-11-20", "horizon": 2},
            headers={"X-Token": "test-token"},
        )
    assert result.status_code == 200
    rows = [json.loads(row) for row in result.text.splitlines()]
    assert all(row["model"] == "timestral-28m" for row in rows)


def test_missing_weather_and_missing_gap_day_fall_back_to_flow_only():
    context = pd.Series(
        [2.0, 2.1, np.nan],
        index=pd.date_range("2026-12-03", "2026-12-05", freq="D"),
    )
    missing_gap = _wx_frame([
        {"date": "2026-12-03", "precip_mm": 0.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-04", "precip_mm": 0.0, "temp_c": 6.0, "rank": 1, "issued_at": "2026-12-05"},
        {"date": "2026-12-06", "precip_mm": 1.0, "temp_c": 6.0, "rank": 2, "issued_at": "2026-12-05"},
        {"date": "2026-12-07", "precip_mm": 2.0, "temp_c": 6.0, "rank": 2, "issued_at": "2026-12-05"},
    ])
    with patch.object(server, "weather", return_value=missing_gap):
        assert server.covariates("pilot", context, 2, "forecast", as_of=date(2026, 12, 5)) is None

    with patch.object(server, "weather", return_value=None):
        assert server.covariates("pilot", context, 2, "forecast", as_of=date(2026, 12, 5)) is None


def test_tools_get_forecast_fills_last_observation_and_rain_status():
    import sys
    from pathlib import Path

    app_dir = str(Path(__file__).resolve().parents[1] / "streamlit_app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from copilot import records, tools

    meteo_rows = [{
        "issued_at": "2026-12-05",
        "date": "2026-12-06",
        "p10": 1.0,
        "p50": 1.5,
        "p90": 2.0,
        "model": "timestral-28m+meteo",
        "last_observation_date": "2026-12-04",
    }]
    with patch.object(tools, "query", return_value=meteo_rows):
        rec_meteo = records.forecast_record_from_payload("pilot", tools.get_forecast("pilot"))
    assert rec_meteo.rain_included is True
    assert rec_meteo.last_observation_date == "2026-12-04"

    flow_only_rows = [{**meteo_rows[0], "model": "timestral-28m", "last_observation_date": ""}]
    with patch.object(tools, "query", return_value=flow_only_rows):
        rec_flow = records.forecast_record_from_payload("pilot", tools.get_forecast("pilot"))
    assert rec_flow.rain_included is False
    assert rec_flow.last_observation_date == "unknown"


def test_ui_shows_flow_only_notice_when_weather_missing():
    import json
    import os
    from pathlib import Path
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest

    app_dir = Path(__file__).resolve().parents[1] / "streamlit_app"
    sample = json.loads((app_dir / "data" / "samples" / "river.json").read_text(encoding="utf-8"))
    with (
        patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "",
                "CLICKHOUSE_HOST": "test",
                "CLICKHOUSE_PASSWORD": "test",
                "COPILOT_STATION_ID": "O001004003",
            },
        ),
        patch("live.configured", return_value=True),
        patch("live.forecast_stations", return_value=[{"station_id": "O001004003"}]),
        patch(
            "live.load",
            return_value={
                "observed": sample["observed"],
                "forecast": sample["forecast"],
                "backtest": sample["backtest"],
                "anomaly_score": -0.5,
                "model": "timestral-28m",
                "issued_at": "2025-08-07",
            },
        ),
        patch("live.benchmarks_available", return_value=False),
        patch("live.last_observed", return_value=None),
    ):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        app.segmented_control(key="source").set_value("ClickHouse").run()
        app.button(key="open_river_bulletin").click().run()
        assert not app.exception
        assert any("Flow only, no rain included." in item.value for item in app.info)
