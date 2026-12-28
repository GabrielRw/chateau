"""Offline unit and UI tests for the daily live 14 day forecast pipeline."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from benchmark.multi_basin import run_live_forecasts as rlf

REPO_ROOT = Path(__file__).resolve().parents[1]
STREAMLIT_APP = REPO_ROOT / "streamlit_app"
STATIONS_30_PATH = REPO_ROOT / "benchmark" / "multi_basin" / "stations_30.json"
STATIONS_ALL_PATH = REPO_ROOT / "benchmark" / "multi_basin" / "stations_all.json"
LIVE_JSON_PATH = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "live_forecasts_latest.json"
ARTIFACTS_DIR = REPO_ROOT / "benchmark" / "multi_basin" / "artifacts"


def test_fetch_hubeau_flow_parses_pagination_and_converts_units() -> None:
    pages = [
        {
            "data": [
                {"date_obs_elab": "2026-12-20", "resultat_obs_elab": 2500},
                {"date_obs_elab": "2026-12-21", "resultat_obs_elab": -10},
            ],
            "next": "https://example.test/page2",
        },
        {
            "data": [
                {"date_obs_elab": "2026-12-22", "resultat_obs_elab": 3250},
            ],
            "next": None,
        },
    ]

    with patch.object(rlf, "_get_json_with_retry", side_effect=pages) as mock_get:
        ser = rlf.fetch_hubeau_flow("W271000101", date(2026, 12, 1))

    assert mock_get.call_count == 2
    assert list(ser.index.strftime("%Y-%m-%d")) == ["2026-12-20", "2026-12-21", "2026-12-22"]
    assert np.isclose(ser.loc[pd.Timestamp("2026-12-20")], 2.5)
    assert np.isnan(ser.loc[pd.Timestamp("2026-12-21")])
    assert np.isclose(ser.loc[pd.Timestamp("2026-12-22")], 3.25)


def test_fetch_openmeteo_weather_prefers_forecast_on_overlap() -> None:
    arch = {
        "daily": {
            "time": ["2026-12-20", "2026-12-21"],
            "precipitation_sum": [1.0, 2.0],
            "temperature_2m_mean": [5.0, 6.0],
        }
    }
    fcst = {
        "daily": {
            "time": ["2026-12-21", "2026-12-22", "2026-12-23"],
            "precipitation_sum": [9.5, 4.0, 0.0],
            "temperature_2m_mean": [7.0, 8.0, 6.5],
        }
    }

    with patch.object(rlf, "_get_json_with_retry", side_effect=[arch, fcst]):
        df = rlf.fetch_openmeteo_weather(45.0, 6.0, date(2026, 12, 22), history_days=30, forecast_days=2)

    assert len(df) == 4
    assert np.isclose(df.loc[pd.Timestamp("2026-12-20"), "precip_mm"], 1.0)
    assert np.isclose(df.loc[pd.Timestamp("2026-12-21"), "precip_mm"], 9.5)
    assert np.isclose(df.loc[pd.Timestamp("2026-12-23"), "temp_c"], 6.5)


def test_fetch_openmeteo_weather_batch_handles_multi_and_single() -> None:
    stations = [
        {"station_id": "S1", "lat": 45.0, "lon": 6.0},
        {"station_id": "S2", "lat": 48.0, "lon": 2.0},
    ]
    arch_list = [
        {"daily": {"time": ["2026-12-20"], "precipitation_sum": [1.0], "temperature_2m_mean": [4.0]}},
        {"daily": {"time": ["2026-12-20"], "precipitation_sum": [3.0], "temperature_2m_mean": [7.0]}},
    ]
    fcst_list = [
        {"daily": {"time": ["2026-12-21"], "precipitation_sum": [2.0], "temperature_2m_mean": [5.0]}},
        {"daily": {"time": ["2026-12-21"], "precipitation_sum": [6.0], "temperature_2m_mean": [8.0]}},
    ]
    with patch.object(rlf, "_get_json_with_retry", side_effect=[arch_list, fcst_list]):
        out = rlf.fetch_openmeteo_weather_batch(stations, date(2026, 12, 21), history_days=10, forecast_days=2)

    assert set(out.keys()) == {"S1", "S2"}
    assert np.isclose(out["S1"].loc[pd.Timestamp("2026-12-21"), "precip_mm"], 2.0)
    assert np.isclose(out["S2"].loc[pd.Timestamp("2026-12-20"), "temp_c"], 7.0)

    # Single dict response for batch size 1.
    with patch.object(rlf, "_get_json_with_retry", side_effect=[arch_list[0], fcst_list[0]]):
        single = rlf.fetch_openmeteo_weather_batch(stations[:1], date(2026, 12, 21), history_days=10, forecast_days=2)
    assert list(single.keys()) == ["S1"]
    assert len(single["S1"]) == 2


def test_fetch_vigieau_status_picks_highest_severity_and_handles_empty() -> None:
    sample = [
        {"nom": "Zone A", "niveauGravite": "vigilance"},
        {"nom": "Craie de Champagne", "niveauGravite": "alerte_renforcee"},
        {"nom": "Zone C", "niveauGravite": "alerte"},
    ]
    with patch.object(rlf, "_get_json_with_retry", return_value=sample):
        out = rlf.fetch_vigieau_status(49.0, 3.9)
    assert out == {"level": "Alerte Renforcée", "zone": "Craie de Champagne"}

    with patch.object(rlf, "_get_json_with_retry", return_value=[]):
        assert rlf.fetch_vigieau_status(49.0, 3.9) is None


def test_build_station_live_frame_splits_history_and_future_and_handles_missing_flow() -> None:
    issued = date(2026, 12, 28)
    dates = pd.date_range(issued - timedelta(days=20), issued + timedelta(days=14), freq="D")
    weather = pd.DataFrame(
        {"precip_mm": np.full(len(dates), 2.5), "temp_c": np.full(len(dates), 8.0)},
        index=dates,
    )
    empty_flow = pd.Series(dtype=np.float64)

    frame = rlf.build_station_live_frame(empty_flow, weather, issued, history_days=20, horizon=14)
    assert len(frame) == 35
    assert frame["flow_m3s"].isna().all()
    assert frame.loc[: pd.Timestamp(issued), "precip_nwp"].isna().all()
    assert frame.loc[pd.Timestamp(issued) + pd.Timedelta(days=1) :, "precip_obs"].isna().all()
    assert frame.loc[pd.Timestamp(issued) + pd.Timedelta(days=1) :, "precip_nwp"].notna().all()


def test_stations_all_catalog_and_monotonic_thresholds() -> None:
    assert STATIONS_ALL_PATH.is_file(), f"Missing full station catalog: {STATIONS_ALL_PATH}"
    all_st = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    bench_ids = {s["station_id"] for s in bench30}

    assert len(all_st) > 600
    assert STATIONS_ALL_PATH.stat().st_size < 1024 * 1024
    assert bench_ids.issubset({s["station_id"] for s in all_st})
    for s in all_st:
        assert np.isfinite(float(s["lat"])) and np.isfinite(float(s["lon"]))
        if s.get("q25_train") is not None:
            vals = [
                float(s["q05_train"]),
                float(s["q10_train"]),
                float(s["q15_train"]),
                float(s["q20_train"]),
                float(s["q25_train"]),
            ]
            assert vals[0] >= 0.0
            assert vals == sorted(vals), f"Non monotonic thresholds for {s['station_id']}: {vals}"


def test_live_artifacts_and_payload_schema() -> None:
    artifact_names = (
        "gr6j_params_30.json",
        "regional_lstm_30.pt",
        "regional_lstm_200.pt",
        "hybrid_gr6j_30.pt",
    )
    for name in artifact_names:
        path = ARTIFACTS_DIR / name
        assert path.is_file(), f"Missing committed live artifact: {path}"
    total_mb = sum((ARTIFACTS_DIR / n).stat().st_size for n in artifact_names) / (1024 * 1024)
    assert total_mb < 5.0

    assert LIVE_JSON_PATH.is_file(), f"Missing live forecast payload: {LIVE_JSON_PATH}"
    payload = json.loads(LIVE_JSON_PATH.read_text(encoding="utf-8"))
    assert payload["horizon_days"] == 14
    assert payload["models"] == list(rlf.LIVE_MODELS)
    assert "vigieau" in payload["sources"]
    assert "stations_with_vigieau_decree" in payload["coverage"]
    assert len(payload["forecast_dates"]) == 14
    assert len(payload["history_dates"]) == 30
    assert len(payload["stations"]) > 600
    assert LIVE_JSON_PATH.stat().st_size < 3 * 1024 * 1024

    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    bench_ids = {s["station_id"] for s in bench30}
    for sid, entry in payload["stations"].items():
        fcsts = entry["forecasts"]
        if sid in bench_ids:
            for m in rlf.LIVE_MODELS:
                assert m in fcsts, f"{sid} missing {m}"
                for q in ("p10", "p50", "p90"):
                    vals = fcsts[m][q]
                    assert len(vals) == 14, f"{sid}:{m}:{q}"
                    assert all(v is not None and np.isfinite(v) and v >= 0.0 for v in vals), f"{sid}:{m}:{q}"
        elif "regional_lstm" in fcsts:
            for q in ("p10", "p50", "p90"):
                vals = fcsts["regional_lstm"][q]
                assert len(vals) == 14, f"{sid}:regional_lstm:{q}"
                assert all(v is not None and np.isfinite(v) and v >= 0.0 for v in vals), f"{sid}:regional_lstm:{q}"


def test_benchmark_view_renders_live_and_historical_modes_offline() -> None:
    if str(STREAMLIT_APP) not in sys.path:
        sys.path.insert(0, str(STREAMLIT_APP))

    from views import benchmark as bview

    payload = json.loads(LIVE_JSON_PATH.read_text(encoding="utf-8"))
    snap, td = bview._build_live_drought_snapshot(payload, 3, "regional_lstm")
    assert len(snap) > 600
    assert td == payload["forecast_dates"][2]

    def _app() -> None:
        from views.benchmark import RenderBenchmark
        RenderBenchmark()

    at = AppTest.from_function(_app, default_timeout=25).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.radio(key="benchmark_map_source").value == "Live forecast (today + 90d)"

    # Switching to Historical backtest still renders cleanly.
    at.radio(key="benchmark_map_source").set_value("Historical backtest (2022 to 2025)").run()
    assert not at.exception, [e.value for e in at.exception]


def test_simplify_vigieau_geojson_filters_sup_and_simplifies() -> None:
    from benchmark.multi_basin.vigieau_zones import simplify_vigieau_geojson

    ring = [[2.0, 48.0], [2.05, 48.0005], [2.1, 48.0], [2.1, 48.1], [2.0, 48.1], [2.0, 48.0]]
    raw_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "type": "SUP",
                    "niveauGravite": "alerte_renforcee",
                    "nom": "Zone Test SUP",
                    "departement": {"nom": "Marne"},
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "type": "AEP",
                    "niveauGravite": "crise",
                    "nom": "Ignored AEP",
                },
            },
        ],
    }
    out = simplify_vigieau_geojson(raw_fc, water_type="SUP", tolerance=0.01)
    assert out["type"] == "FeatureCollection"
    assert len(out["features"]) == 1
    feat = out["features"][0]
    assert feat["properties"]["level"] == "Alerte Renforcée"
    assert feat["properties"]["departement"] == "Marne"
    coords = feat["geometry"]["coordinates"][0]
    assert coords[0] == coords[-1]
    assert len(coords) == 5  # collinear midpoint removed


def test_vigieau_zones_file_schema_and_size() -> None:
    import gzip

    path = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "vigieau_zones_latest.geojson.gz"
    assert path.is_file(), f"Missing VigiEau zones file: {path}"
    assert path.stat().st_size < 500 * 1024
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        fc = json.load(fh)
    assert fc["type"] == "FeatureCollection"
    assert fc["water_type"] == "SUP"
    assert len(fc["features"]) > 0
    for feat in fc["features"][:10]:
        assert feat["properties"]["niveau"] in ("vigilance", "alerte", "alerte_renforcee", "crise")
        assert len(feat["properties"]["fill_color"]) == 4


def test_monthly_thresholds_schema_and_seasonal_classification() -> None:
    if str(STREAMLIT_APP) not in sys.path:
        sys.path.insert(0, str(STREAMLIT_APP))

    from views import benchmark as bview

    all_st = json.loads(STATIONS_ALL_PATH.read_text(encoding="utf-8"))
    bench30 = json.loads(STATIONS_30_PATH.read_text(encoding="utf-8"))
    assert sum(1 for s in all_st if s.get("monthly_q")) > 600
    assert all(s.get("monthly_q") for s in bench30)

    for s in all_st:
        mq = s.get("monthly_q") or {}
        for m_key, vals in mq.items():
            assert 1 <= int(m_key) <= 12
            assert len(vals) == 4
            assert vals[0] >= 0.0
            assert vals == sorted(vals), f"Non monotonic monthly_q for {s['station_id']} m={m_key}: {vals}"

    sample = {
        "q05_train": 0.1,
        "q10_train": 0.15,
        "q15_train": 0.2,
        "q25_train": 0.3,
        "monthly_q": {"12": [0.5, 0.7, 0.9, 1.2]},
    }
    assert bview.classify_drought_level(0.4, sample, target_date="2026-12-29", threshold_mode="annual") == "Bon"
    assert bview.classify_drought_level(0.4, sample, target_date="2026-12-29", threshold_mode="seasonal") == "Crise"
    probs = bview.compute_drought_probabilities(
        0.6, 0.4, 1.0, sample, target_date="2026-12-29", threshold_mode="seasonal"
    )
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert probs.get("Crise", 0.0) > 0.0 and probs.get("Alerte Renforcée", 0.0) > 0.0


def test_esp_climate_grid_and_leap_year_scenarios():
    from benchmark.multi_basin.seasonal_90d import (
        ESP_GRID_PATH,
        ESP_YEARS,
        extract_esp_weather_scenarios,
        load_esp_climate_grid,
        nearest_grid_cell,
    )

    assert ESP_GRID_PATH.is_file()
    grid = load_esp_climate_grid(ESP_GRID_PATH)
    assert grid["precip_mm"].ndim == 2
    assert grid["precip_mm"].shape == grid["temp_c"].shape
    assert grid["lats"].shape[0] >= 50

    idx = nearest_grid_cell(48.85, 2.35, grid["lats"], grid["lons"])
    leap_dates = pd.date_range("2024-02-26", periods=6, freq="D")
    p_scen, t_scen = extract_esp_weather_scenarios(grid, idx, leap_dates, years=ESP_YEARS)
    assert p_scen.shape == (len(ESP_YEARS), 6)
    assert t_scen.shape == (len(ESP_YEARS), 6)
    assert np.all(np.isfinite(p_scen)) and np.all(np.isfinite(t_scen))
    assert np.all(p_scen >= 0.0)


def test_live_forecasts_90d_schema_and_monotonicity():
    import gzip

    path = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "live_forecasts_90d.json.gz"
    assert path.is_file()
    assert path.stat().st_size < 1_000_000
    payload = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    assert payload["horizon_days"] == 90
    assert payload["nwp_days"] == 14
    assert payload["weather_source"] == "ecmwf_seas5"
    assert payload["ensemble_members"] == 51
    assert len(payload["forecast_dates"]) == 90
    stations = payload["stations"]
    assert len(stations) >= 600
    sample_sid, rec = next(iter(stations.items()))
    assert sample_sid
    p10 = np.asarray(rec["p10"], dtype=np.float64)
    p50 = np.asarray(rec["p50"], dtype=np.float64)
    p90 = np.asarray(rec["p90"], dtype=np.float64)
    assert p10.shape == (90,) and p50.shape == (90,) and p90.shape == (90,)
    assert np.all(np.isfinite(p50))
    assert np.all(p10 <= p50 + 1e-6)
    assert np.all(p50 <= p90 + 1e-6)


def test_rollout_90d_esp_batch_monotonic():
    from model.hydro.regional_lstm import RegionalLSTMForecaster
    from benchmark.multi_basin.seasonal_90d import (
        ESP_GRID_PATH,
        _prepare_station_esp_inputs,
        load_esp_climate_grid,
        rollout_90d_esp_batch,
    )

    grid = load_esp_climate_grid(ESP_GRID_PATH)
    model = RegionalLSTMForecaster.load(
        REPO_ROOT / "benchmark" / "multi_basin" / "artifacts" / "regional_lstm_200.pt"
    )
    meta = json.loads((REPO_ROOT / "benchmark" / "multi_basin" / "stations_all.json").read_text())[0]
    issued = date(2026, 12, 28)
    idx = pd.date_range(pd.Timestamp(issued) - pd.Timedelta(days=365), pd.Timestamp(issued) + pd.Timedelta(days=14), freq="D")
    df = pd.DataFrame(
        {
            "flow_m3s": np.full(len(idx), float(meta["q_mean_train"])),
            "precip_obs": np.full(len(idx), 2.0),
            "temp_obs": np.full(len(idx), 10.0),
            "precip_nwp": np.full(len(idx), 3.0),
            "temp_nwp": np.full(len(idx), 8.0),
        },
        index=idx,
    )
    nwp_vals = np.full(14, float(meta["q_mean_train"]))
    item = _prepare_station_esp_inputs(
        model, df, meta, issued, grid, nwp_p10_p50_p90=(nwp_vals * 0.85, nwp_vals, nwp_vals * 1.15)
    )
    assert item is not None
    out = rollout_90d_esp_batch(model, [(meta["station_id"], item)], device="cpu", batch_size=16)
    res = out[meta["station_id"]]
    assert res["p50"].shape == (90,)
    assert np.all(res["p10"] <= res["p50"] + 1e-6)
    assert np.all(res["p50"] <= res["p90"] + 1e-6)
    assert np.all(np.isfinite(res["p50"]))


def test_extract_seas5_weather_scenarios_and_tail_fill():
    from benchmark.multi_basin.seasonal_90d import extract_seas5_weather_scenarios

    dates = pd.date_range("2026-12-28", periods=10, freq="D")
    dates_i32 = np.array([int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int32)
    seas5 = {
        "dates": dates_i32,
        "date_to_idx": {int(d): i for i, d in enumerate(dates_i32.tolist())},
        "precip_mm": np.full((1, 51, 10), 3.0, dtype=np.float32),
        "temp_c": np.full((1, 51, 10), 7.5, dtype=np.float32),
        "n_members": 51,
    }
    # Query 4 days beyond the end of SEAS5 range to verify tail fill produces zero NaNs
    fut = pd.date_range("2026-12-28", periods=14, freq="D")
    p, t = extract_seas5_weather_scenarios(seas5, 0, fut)
    assert p.shape == (51, 14) and t.shape == (51, 14)
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(t))
    assert np.allclose(p, 3.0) and np.allclose(t, 7.5)


def test_empirical_drought_probs_and_day15_spread():
    from benchmark.multi_basin.seasonal_90d import _empirical_drought_probs

    # 10 members across the 5 classes: 2 crise, 2 ar, 1 al, 2 vig, 3 bon -> [30, 20, 10, 20, 20]
    members = np.array([[0.5], [1.0], [1.5], [2.0], [2.5], [3.5], [4.0], [5.0], [6.0], [7.0]])
    res = _empirical_drought_probs(members, [(1.0, 2.0, 3.0, 4.0)])
    assert res == [[30, 20, 10, 20, 20]]
    assert sum(res[0]) == 100

    # Verify live 90d snapshot contains empirical probs for days 15..90
    import gzip

    path = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "live_forecasts_90d.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    has_emp = sum(1 for r in payload["stations"].values() if r.get("probs_seasonal"))
    assert has_emp >= 600
    sample = next(r for r in payload["stations"].values() if r.get("probs_seasonal"))
    assert len(sample["probs_seasonal"]) == 76
    assert sum(sample["probs_seasonal"][0]) == 100


def test_backtest_seasonal_90d_snapshot_and_helper():
    import gzip
    from views.benchmark import _build_backtest_90d_drought_snapshot

    path = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "backtest_seasonal_90d.json.gz"
    assert path.is_file()
    assert path.stat().st_size < 500_000
    payload = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    assert payload["horizon_days"] == 90
    assert len(payload["issue_dates"]) == 12
    assert "2022-06-01" in payload["windows"]
    w = payload["windows"]["2022-06-01"]
    assert len(w["stations"]) >= 28

    snap, td = _build_backtest_90d_drought_snapshot(payload, "2022-06-01", 60)
    assert td == w["forecast_dates"][59]
    assert len(snap) == len(w["stations"])
    sample = next(iter(snap.values()))
    assert sample["flow"] is not None and sample["p10"] <= sample["flow"] <= sample["p90"]
    assert sample["is_live"] is False


def test_only_station_layer_is_pickable_on_map():
    from views.benchmark import build_benchmark_map_deck, load_benchmark_data

    _, per_station, stations = load_benchmark_data()
    piv_kge = per_station[per_station["weather_mode"] == "nwp"].pivot(
        index="station_id", columns="model", values="kge"
    )
    deck = build_benchmark_map_deck(stations, piv_kge, selected_id=stations[0]["station_id"])
    for layer in deck.layers:
        if layer.id != "benchmark_stations":
            assert not layer.pickable, f"Layer {layer.id!r} must not be pickable"


def test_vigieau_layer_fades_past_day_14():
    from views.benchmark import build_benchmark_map_deck, load_benchmark_data, load_vigieau_zones

    _, per_station, stations = load_benchmark_data()
    piv_kge = per_station[per_station["weather_mode"] == "nwp"].pivot(
        index="station_id", columns="model", values="kge"
    )
    zones = load_vigieau_zones()
    assert zones is not None
    deck_full = build_benchmark_map_deck(
        stations, piv_kge, selected_id=stations[0]["station_id"], vigieau_zones=zones, vigieau_opacity=1.0
    )
    deck_faded = build_benchmark_map_deck(
        stations, piv_kge, selected_id=stations[0]["station_id"], vigieau_zones=zones, vigieau_opacity=0.25
    )
    op_full = next(l.opacity for l in deck_full.layers if l.id == "vigieau_zones")
    op_faded = next(l.opacity for l in deck_faded.layers if l.id == "vigieau_zones")
    assert op_full == 1.0
    assert op_faded == 0.25


def test_hydro_diagnostics_schema_and_live_verification(tmp_path: Path):
    from benchmark.multi_basin.live_verification import update_live_verification_ledger
    from views.benchmark import _compute_neural_physical_agreement, load_benchmark_data, load_live_forecasts

    diag_path = REPO_ROOT / "benchmark" / "multi_basin" / "results" / "hydro_diagnostics.json"
    assert diag_path.is_file()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert len(diag["fdc_by_station"]) == 30
    assert len(diag["exceedance_pcts"]) == 17
    bss_1d = diag["reliability"]["bench30_nwp"]["crise_q05"]["+1d"]["bss"]
    assert bss_1d is not None and bss_1d > 0.5

    # Verify live verification ledger scores a +1d observation accurately
    ledger_p = tmp_path / "ledger.json.gz"
    p_day1 = {
        "issued_at": "2026-12-27",
        "history_dates": ["2026-12-27"],
        "stations": {"S1": {"history": {"flow_m3s": [1.0]}, "forecasts": {"regional_lstm": {"p50": [2.0] * 14}}}},
    }
    p_day2 = {
        "issued_at": "2026-12-28",
        "history_dates": ["2026-12-27", "2026-12-28"],
        "stations": {"S1": {"history": {"flow_m3s": [1.0, 2.5]}, "forecasts": {"regional_lstm": {"p50": [2.6] * 14}}}},
    }
    update_live_verification_ledger(p_day1, ledger_path=ledger_p)
    l2 = update_live_verification_ledger(p_day2, ledger_path=ledger_p)
    assert l2["verified_summary"]["+1d"]["n_verified_pairs"] == 1
    assert abs(l2["verified_summary"]["+1d"]["mae_m3s"] - 0.5) < 1e-6

    # Verify neural vs physical agreement helper on live 30 benchmark stations
    _, _, stations = load_benchmark_data()
    live = load_live_forecasts()
    assert live is not None
    agr = _compute_neural_physical_agreement(live, stations, 1, "seasonal")
    assert agr["total"] == 30
    assert agr["exact"] + agr["close"] + agr["divergent"] == 30


def test_vcn_and_diagnostics_stress_test():
    from views.benchmark import _compute_vcn

    assert _compute_vcn([5.0, 4.0, 3.0, 2.0, 1.0, 3.0], 3) == 2.0
    assert _compute_vcn([1.0, 2.0], 3) is None

    diag = json.loads(
        (REPO_ROOT / "benchmark" / "multi_basin" / "results" / "hydro_diagnostics.json").read_text(encoding="utf-8")
    )
    assert diag["kge_sqrt_by_model"]["regional_lstm_200"] > 0.85
    assert diag["climate_stress_test"]["drought_2022"]["regional_lstm_200"]["kge"] > 0.5
    assert diag["climate_stress_test"]["wet_2024"]["regional_lstm_200"]["kge"] > 0.7
