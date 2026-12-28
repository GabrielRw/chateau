"""Tests for the public offline demo mode (Benchmark and Replay forecast only, no keys or DB)."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "streamlit_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def test_app_py_has_no_recommendation_or_mistral_imports():
    tree = ast.parse((APP_DIR / "app.py").read_text(encoding="utf-8"))
    forbidden = ("views.copilot", "views.fluvial", "copilot.agent", "copilot.services", "mistralai")
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    bad = [mod for mod in imports if any(mod == f or mod.startswith(f + ".") for f in forbidden)]
    assert not bad, f"Unexpected imports in app.py: {bad}"


def test_demo_mode_shows_benchmark_only_without_sidebar():
    clean_env = {
        "CHATEAU_DEMO_MODE": "1",
        "MISTRAL_API_KEY": "",
        "CLICKHOUSE_HOST": "",
        "CLICKHOUSE_PASSWORD": "",
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
    }
    with (
        patch.dict(os.environ, clean_env),
        patch("copilot.services.clickhouse") as ch_mock,
        patch("copilot.services.mistral") as mistral_mock,
    ):
        app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        assert not app.exception
        assert not any(ctrl.key == "source" for ctrl in app.segmented_control)
        assert not list(app.toggle)
        assert not list(app.sidebar.segmented_control)
        assert any("France 1 to 90 day River Flow & Drought Forecast" in t.value for t in app.title)
        assert [tab.label for tab in app.tabs] == ["Forecast Map & Stations", "Overview & Regimes"]
        assert any("Benchmark protocol and model inputs" in m.value for m in app.tabs[1].markdown)
        app.segmented_control(key="benchmark_lead_metric").set_value(
            "Median MAE (lower is better)"
        ).run()
        assert not app.exception
        app.checkbox(key="regime_show_gr6j_cemaneige").set_value(False).run()
        assert not app.exception
        app.checkbox(key="lead_show_gr6j_cemaneige").set_value(False).run()
        assert not app.exception
        app.checkbox(key="station_show_gr6j_cemaneige").set_value(False).run()
        assert not app.exception

        app.segmented_control(key="benchmark_weather_mode").set_value(
            "Observed weather (perfect rain upper bound)"
        ).run()
        assert not app.exception
        app.radio(key="benchmark_map_style").set_value("Satellite").run()
        assert not app.exception
        app.slider(key="live_map_lead").set_value(10).run()
        assert not app.exception
        app.checkbox(key="live_show_hybrid_gr6j_residual").set_value(True).run()
        assert not app.exception
        app.radio(key="benchmark_map_source").set_value(
            "Historical backtest (2022 to 2025)"
        ).run()
        assert not app.exception
        app.slider(key="drought_map_lead").set_value(10).run()
        assert not app.exception
        app.radio(key="benchmark_map_color_mode").set_value(
            "Ensemble vs GR6J gain"
        ).run()
        assert not app.exception
        app.radio(key="benchmark_map_color_mode").set_value(
            "Low flow KGE"
        ).run()
        assert not app.exception
        station_box = app.selectbox(key="benchmark_station_select")
        station_box.set_value(station_box.options[1]).run()
        assert not app.exception
        app.checkbox(key="hydro_show_timestral_28m_adapted").set_value(True).run()
        assert not app.exception
        app.checkbox(key="hydro_show_gr6j_cemaneige").set_value(False).run()
        assert not app.exception
        app.selectbox(key="benchmark_hydrograph_lead").set_value("Short (days 1 to 3)").run()
        assert not app.exception
        win_box = app.selectbox(key="benchmark_hydrograph_window")
        assert len(win_box.options) > 1
        win_box.set_value(win_box.options[1]).run()
        assert not app.exception
        ch_mock.assert_not_called()
        mistral_mock.assert_not_called()


def test_demo_entrypoint_runs_without_env():
    with (
        patch.dict(os.environ, {}, clear=False),
        patch("copilot.services.clickhouse") as ch_mock,
        patch("copilot.services.mistral") as mistral_mock,
    ):
        app = AppTest.from_file(str(APP_DIR / "demo_app.py"), default_timeout=10).run()
        assert not app.exception
        assert not any(ctrl.key == "source" for ctrl in app.segmented_control)
        assert not list(app.toggle)
        assert not list(app.sidebar.segmented_control)
        assert any("France 1 to 90 day River Flow & Drought Forecast" in t.value for t in app.title)
        ch_mock.assert_not_called()
        mistral_mock.assert_not_called()


def test_benchmark_pydeck_map_builds_light_and_satellite():
    from views.benchmark import build_benchmark_map_deck, load_benchmark_data

    _, per_station, stations = load_benchmark_data()
    piv_kge = per_station[per_station["weather_mode"] == "nwp"].pivot(
        index="station_id", columns="model", values="kge"
    )
    selected = stations[0]["station_id"]
    for is_sat in (False, True):
        deck = build_benchmark_map_deck(
            stations, piv_kge, selected_id=selected, is_satellite=is_sat
        )
        layer_ids = [layer.id for layer in deck.layers]
        assert "rivers_core" in layer_ids
        assert "benchmark_stations" in layer_ids
        station_layer = next(layer for layer in deck.layers if layer.id == "benchmark_stations")
        assert len(station_layer.data) == 30


def test_backtest_hydrographs_cover_all_30_stations():
    from views.benchmark import load_backtest_hydrographs

    df = load_backtest_hydrographs()
    assert df is not None
    assert df["station_id"].nunique() == 30
    expected_cols = {
        "station_id",
        "issued_at",
        "target_date",
        "observed",
        "gr6j_cemaneige_p50",
        "regional_lstm_p10",
        "regional_lstm_p50",
        "regional_lstm_p90",
        "timestral_28m_adapted_p50",
        "timestral_28m_seq_more_win_no_noise_p50",
        "hybrid_gr6j_residual_p50",
        "ensemble_3fam_global_p50",
    }
    assert expected_cols.issubset(df.columns)
    assert df["regional_lstm_p50"].notna().all()
    assert df["gr6j_cemaneige_p50"].notna().all()
    assert df["timestral_28m_seq_more_win_no_noise_p50"].notna().all()
    assert df["ensemble_3fam_global_p50"].notna().sum() == df["hybrid_gr6j_residual_p50"].notna().sum()
    assert df["ensemble_3fam_global_p50"].notna().sum() > 15000


def test_hydrograph_chart_filters_nans_in_vega_spec():
    import json
    from views.benchmark import load_backtest_hydrographs, _render_station_hydrograph
    import streamlit as st
    from unittest.mock import patch

    df = load_backtest_hydrographs()
    assert df is not None
    captured_specs: list[str] = []

    def fake_columns(n):
        count = len(n) if isinstance(n, (list, tuple)) else int(n)
        return tuple(st for _ in range(count))

    checkbox_values = {
        "hydro_show_observed": True,
        "hydro_show_ensemble_3fam_global": True,
        "hydro_show_regional_lstm": False,
        "hydro_show_timestral_28m_seq_more_win_no_noise": False,
        "hydro_show_hybrid_gr6j_residual": False,
        "hydro_show_timestral_28m_adapted": True,
        "hydro_show_timestral_28m_zs": False,
        "hydro_show_gr6j_cemaneige": True,
        "hydro_show_gr6j_assimilated": False,
        "hydro_show_band": True,
    }

    def fake_checkbox(label, value=False, key=None, **_):
        return checkbox_values.get(key, value)

    with (
        patch.object(st, "altair_chart", side_effect=lambda ch, **_: captured_specs.append(ch.to_json())),
        patch.object(st, "selectbox", side_effect=["All 2024 to 2025 windows", "All (days 1 to 14)"]),
        patch.object(st, "segmented_control", return_value="Linear"),
        patch.object(st, "checkbox", side_effect=fake_checkbox),
        patch.object(st, "columns", side_effect=fake_columns),
        patch.object(st, "subheader"),
        patch.object(st, "caption"),
    ):
        _render_station_hydrograph("W271000101", df)
    assert len(captured_specs) == 1
    assert "NaN" not in captured_specs[0]
    spec = json.loads(captured_specs[0])
    assert "vconcat" in spec
    all_params = spec.get("params", []) + spec["vconcat"][1].get("params", [])
    assert any(p.get("name") == "hydro_zoom" for p in all_params)


def test_lead_day_skill_curve_covers_all_14_days_and_6_models():
    import numpy as np
    from views.benchmark import compute_lead_day_skill, load_backtest_hydrographs

    hydro_df = load_backtest_hydrographs()
    assert hydro_df is not None
    skill_df = compute_lead_day_skill(hydro_df)
    assert len(skill_df) == 112
    assert sorted(skill_df["lead_day"].unique().tolist()) == list(range(1, 15))
    assert skill_df["model"].nunique() == 8
    assert np.isfinite(skill_df["median_kge"]).all()
    assert np.isfinite(skill_df["median_mae"]).all()


def test_benchmark_cache_invalidates_on_file_change(tmp_path: Path):
    import json
    import views.benchmark as bm

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (tmp_path / "stations_30.json").write_text("[]", encoding="utf-8")
    (results_dir / "per_station.csv").write_text("weather_mode,model,station_id,kge\n", encoding="utf-8")
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps({"marker": 1}), encoding="utf-8")

    with patch.object(bm, "BENCHMARK_DIR", tmp_path):
        s1, _, _ = bm.load_benchmark_data()
        assert s1["marker"] == 1
        summary_path.write_text(json.dumps({"marker": 2, "extra": True}), encoding="utf-8")
        s2, _, _ = bm.load_benchmark_data()
        assert s2["marker"] == 2


def test_stations_have_monotonic_drought_thresholds():
    from views.benchmark import load_benchmark_data

    _, _, stations = load_benchmark_data()
    assert len(stations) == 30
    for s in stations:
        vals = [
            float(s["q05_train"]),
            float(s["q10_train"]),
            float(s["q15_train"]),
            float(s["q20_train"]),
            float(s["q25_train"]),
        ]
        assert vals[0] >= 0.0
        assert vals == sorted(vals), f"Non monotonic thresholds for {s['station_id']}: {vals}"


def test_benchmark_map_supports_drought_gain_and_low_kge_modes():
    from views.benchmark import (
        DROUGHT_LEVEL_ORDER,
        _build_drought_snapshot,
        build_benchmark_map_deck,
        load_backtest_hydrographs,
        load_benchmark_data,
    )

    _, per_station, stations = load_benchmark_data()
    hydro_df = load_backtest_hydrographs()
    assert hydro_df is not None
    nwp = per_station[per_station["weather_mode"] == "nwp"]
    piv_kge = nwp.pivot(index="station_id", columns="model", values="kge")
    piv_low = nwp.pivot(index="station_id", columns="model", values="low_kge")
    issue = sorted(hydro_df["issued_at"].unique().tolist())[-1]
    snap, target = _build_drought_snapshot(hydro_df, issue, 7, "ensemble_3fam_global")
    assert target is not None
    assert len(snap) == 30

    for mode in ("drought", "regime", "gain", "low_kge"):
        deck = build_benchmark_map_deck(
            stations,
            piv_kge,
            selected_id=stations[0]["station_id"],
            color_mode=mode,
            drought_snapshot=snap,
            allowed_levels=set(DROUGHT_LEVEL_ORDER),
            piv_low_kge=piv_low,
        )
        station_layer = next(layer for layer in deck.layers if layer.id == "benchmark_stations")
        assert len(station_layer.data) == 30
        for row in station_layer.data:
            for key in ("tooltip_line1", "tooltip_line2", "tooltip_line3", "tooltip_line4", "tooltip_line5"):
                text = str(row[key])
                assert "<b" not in text and "<br" not in text, (mode, key, text)
        if mode == "drought":
            assert station_layer.type == "IconLayer"
            assert max(int(row["icon_size"]) for row in station_layer.data) <= 20
            assert all(
                str(row["icon_data"]["url"]).startswith("data:image/svg+xml;base64,")
                for row in station_layer.data
            )
        else:
            assert station_layer.type == "ScatterplotLayer"


def test_drought_pie_probabilities_and_svg_encoder():
    import base64

    from views.benchmark import _make_pie_svg_data_uri, compute_drought_probabilities

    station = {"q05_train": 1.0, "q10_train": 2.0, "q15_train": 3.0, "q25_train": 4.0}

    assert compute_drought_probabilities(None, None, None, station) == {"No data": 1.0}
    assert compute_drought_probabilities(1.5, 1.5, 1.5, station) == {"Alerte Renforcée": 1.0}
    assert compute_drought_probabilities(0.5, None, None, station) == {"Crise": 1.0}

    probs = compute_drought_probabilities(2.5, 0.8, 5.5, station)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert len(probs) >= 3

    multi_uri = _make_pie_svg_data_uri(probs, selected=True)
    assert multi_uri.startswith("data:image/svg+xml;base64,")
    multi_svg = base64.b64decode(multi_uri.split(",", 1)[1]).decode("utf-8")
    assert "<path " in multi_svg and "<svg " in multi_svg

    single_uri = _make_pie_svg_data_uri({"Bon": 1.0}, selected=False)
    assert single_uri.startswith("data:image/svg+xml;base64,")
    single_svg = base64.b64decode(single_uri.split(",", 1)[1]).decode("utf-8")
    assert "<circle " in single_svg and "<path " not in single_svg


def test_map_click_scroll_anchor_and_flag_consumed():
    def _app():
        import streamlit as st
        from views.benchmark import RenderBenchmark

        if "_init_scroll_test" not in st.session_state:
            st.session_state["_init_scroll_test"] = True
            st.session_state["_scroll_to_station_curve"] = True
            st.session_state["_scroll_nonce"] = 1
        RenderBenchmark()

    at = AppTest.from_function(_app, default_timeout=20).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("station-curve-anchor" in m.value for m in at.markdown)
    assert not at.session_state.get("_scroll_to_station_curve", False)


def test_benchmark_view_imports_without_repo_root_or_torch():
    """Simulate Streamlit Community Cloud: cwd=streamlit_app/, no repo root on sys.path, no torch."""
    import subprocess
    import sys

    app_dir = Path(__file__).resolve().parents[1] / "streamlit_app"
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys\n"
        f"sys.path[:] = [p for p in sys.path if p not in ({repo_root!r}, '')]\n"
        f"sys.path.insert(0, {str(app_dir)!r})\n"
        "sys.modules['torch'] = None\n"
        "import numpy as np\n"
        "import views.benchmark as bm\n"
        "bf = bm.lyne_hollick_baseflow(np.array([1.0, 5.0, 2.0, 1.5, 1.2]))\n"
        "assert len(bf) == 5\n"
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(app_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_fdc_diagnostics_include_all_models():
    diag_path = (
        Path(__file__).resolve().parents[1]
        / "benchmark"
        / "multi_basin"
        / "results"
        / "hydro_diagnostics.json"
    )
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    fdc_by_station = diag.get("fdc_by_station") or {}
    assert len(fdc_by_station) == 30
    expected_keys = {
        "obs",
        "regional_lstm_200",
        "ensemble_3fam_global",
        "gr6j_assimilated",
        "gr6j_cemaneige",
        "timestral_28m_seq_more_win_no_noise",
        "regional_lstm",
        "hybrid_gr6j_residual",
    }
    for sid, entry in fdc_by_station.items():
        assert expected_keys.issubset(entry.keys()), (sid, set(entry.keys()))


def test_cross_country_eval_results_valid():
    cc_path = (
        Path(__file__).resolve().parents[1]
        / "benchmark"
        / "multi_basin"
        / "results"
        / "cross_country_eval.json"
    )
    cc = json.loads(cc_path.read_text(encoding="utf-8"))
    for key in ("uk", "de"):
        block = cc.get(key) or {}
        assert int(block.get("n_stations") or 0) >= 20, key
        ov = block.get("overall_median") or {}
        for metric in ("kge", "kge_sqrt", "log_nse"):
            val = ov.get(metric)
            assert val is not None and -1.0 <= float(val) <= 1.0, (key, metric, val)
        q05 = (block.get("drought_metrics") or {}).get("crise_q05") or {}
        for lead in ("+1d", "+7d", "+14d"):
            bss = (q05.get(lead) or {}).get("bss")
            assert bss is not None and -5.0 <= float(bss) <= 1.0, (key, lead, bss)
        fr_base = (block.get("france_only_baseline") or {}).get("overall_median") or {}
        assert fr_base.get("kge") is not None, (key, "missing france_only_baseline")
    off = (cc["de"].get("official_camels_de_baselines") or {})
    assert "camels_de_lstm" in off and "camels_de_hbv" in off


def test_eu_live_stations_and_forecasts_present():
    repo_root = Path(__file__).resolve().parents[1]
    eu_st_path = repo_root / "benchmark" / "multi_basin" / "stations_eu.json"
    eu_fcst_path = repo_root / "benchmark" / "multi_basin" / "results" / "live_forecasts_eu_latest.json.gz"
    eu_ckpt_path = repo_root / "benchmark" / "multi_basin" / "artifacts" / "regional_lstm_eu.pt.gz"
    assert eu_st_path.is_file()
    assert eu_fcst_path.is_file()
    assert eu_ckpt_path.is_file()

    eu_st = json.loads(eu_st_path.read_text(encoding="utf-8"))
    countries = {s.get("country") for s in eu_st}
    assert {"UK", "DE"}.issubset(countries)

    import gzip

    eu_fcst = json.loads(gzip.decompress(eu_fcst_path.read_bytes()).decode("utf-8"))
    cov = eu_fcst.get("coverage") or {}
    assert int(cov.get("uk") or 0) >= 15
    assert int(cov.get("de") or 0) >= 15

    # Total artifacts size must stay under 5 MB
    total_bytes = sum(
        p.stat().st_size for p in (repo_root / "benchmark" / "multi_basin" / "artifacts").iterdir() if p.is_file()
    )
    assert total_bytes < 5_000_000, f"artifacts dir too large: {total_bytes} bytes"


def test_eu_live_station_hydrographs_render_without_error():
    """Verify selecting UK and DE live stations renders both 14d and 90d hydrographs cleanly."""
    import gzip

    repo_root = Path(__file__).resolve().parents[1]
    eu_fcst_path = repo_root / "benchmark" / "multi_basin" / "results" / "live_forecasts_eu_latest.json.gz"
    eu_fcst = json.loads(gzip.decompress(eu_fcst_path.read_bytes()).decode("utf-8"))
    uk_sid = next(sid for sid, rec in eu_fcst["stations"].items() if rec.get("country") == "UK")
    de_sid = next(sid for sid, rec in eu_fcst["stations"].items() if rec.get("country") == "DE")
    assert isinstance(eu_fcst["stations"][uk_sid]["history"], dict)
    assert isinstance(eu_fcst["stations"][de_sid]["history"], dict)

    for sid in (uk_sid, de_sid):
        for hz in ("14 day NWP", "90 day SEAS5"):

            def _app():
                from views.benchmark import RenderBenchmark

                RenderBenchmark()

            at = AppTest.from_function(_app, default_timeout=25)
            at.session_state["benchmark_station_select"] = sid
            at.session_state["live_hydro_horizon_toggle"] = hz
            at.run()
            assert not at.exception, (sid, hz, [e.value for e in at.exception])


def test_extra_backtest_120_stations_render():
    """Verify Historical backtest exposes all 120 stations and renders FR PUB, UK, and DE curves."""
    import gzip

    repo_root = Path(__file__).resolve().parents[1]
    extra_path = repo_root / "benchmark" / "multi_basin" / "results" / "backtest_extra_hydrographs.json.gz"
    assert extra_path.is_file()
    extra = json.loads(gzip.decompress(extra_path.read_bytes()).decode("utf-8"))
    assert int(extra.get("total_stations") or 0) == 120
    assert extra_path.stat().st_size < 1_000_000

    from views.benchmark import _build_extra_backtest_snapshot, classify_drought_level, load_benchmark_data

    _, _, bench30 = load_benchmark_data()
    all_meta = {s["station_id"]: s for s in list(bench30) + list(extra.get("stations_meta") or [])}
    snap, td_txt = _build_extra_backtest_snapshot(extra, extra["fr_issue_dates"][-1], 7)
    assert td_txt
    colored = sum(
        1
        for sid, rec in snap.items()
        if rec.get("flow") is not None
        and sid in all_meta
        and classify_drought_level(rec["flow"], all_meta[sid], target_date=rec.get("target_date")) != "No data"
    )
    assert colored >= 115, f"Only {colored}/120 backtest stations classified with valid flow and drought color"

    meta_list = extra.get("stations_meta") or []
    sample_ids = [
        next(m["station_id"] for m in meta_list if m.get("country") == "FR"),
        next(m["station_id"] for m in meta_list if m.get("country") == "UK"),
        next(m["station_id"] for m in meta_list if m.get("country") == "DE"),
    ]
    for sid in sample_ids:

        def _app():
            from views.benchmark import RenderBenchmark

            RenderBenchmark()

        at = AppTest.from_function(_app, default_timeout=25)
        at.session_state["benchmark_map_source"] = "Historical backtest (2022 to 2025)"
        at.session_state["drought_map_model"] = "regional_lstm_200"
        at.session_state["benchmark_station_select"] = sid
        at.run()
        assert not at.exception, (sid, [e.value for e in at.exception])
