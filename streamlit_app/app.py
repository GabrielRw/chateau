import base64
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import live
import streamlit as st
from clickhouse_connect.driver.exceptions import ClickHouseError
from copilot.records import infer_rain_included
from views.backtest import RenderBacktestComparison
from views.benchmark import RenderBenchmark
from views.forecast import RenderBacktest, RenderForecast, RenderForecastEvidence
from views.map import get_station_meta, load_france_stations, render_france_map
from views.outlook import RenderCustomForecast

APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "static" / "chateau-logo.png"

demo_mode = os.environ.get("CHATEAU_DEMO_MODE", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

st.set_page_config(
    page_title="Chat'eau · River forecasting",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else None,
    layout="wide",
    initial_sidebar_state="collapsed" if demo_mode else "auto",
)


@st.cache_data(show_spinner=False)
def _logo_data_uri() -> str:
    if not LOGO_PATH.is_file():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_brand_header() -> None:
    uri = _logo_data_uri()
    img_html = (
        f"<img src='{uri}' alt=\"Chat'eau logo\" "
        "style='width:60px;height:60px;object-fit:contain;image-rendering:pixelated;display:block;'/>"
        if uri
        else ""
    )
    st.markdown(
        "<div style='display:flex;align-items:center;gap:14px;margin:0 0 4px 0;'>"
        f"{img_html}"
        "<div style='display:flex;flex-direction:column;line-height:1.15;'>"
        "<span style='font-size:1.75rem;font-weight:750;letter-spacing:-0.02em;'>Chat&#39;eau</span>"
        "<span style='font-size:0.9rem;'>France river forecasting &amp; drought bulletin</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )


if demo_mode:
    _render_brand_header()
    RenderBenchmark()
    st.stop()

with st.sidebar:
    source = st.segmented_control(
        "Data source",
        ["Benchmark", "ClickHouse"],
        default="Benchmark",
        required=True,
        key="source",
    )

_render_brand_header()

if source == "Benchmark":
    RenderBenchmark()
    st.stop()

catalog = load_france_stations()
stations = dict(zip(catalog["station_id"], catalog["name"]))
available = set(stations)
if not live.configured():
    st.error("Set CLICKHOUSE_HOST and CLICKHOUSE_PASSWORD in .env to use ClickHouse.")
    st.stop()
try:
    available.intersection_update(row["station_id"] for row in live.forecast_stations())
except (ClickHouseError, OSError):
    st.error("Could not load forecast stations from ClickHouse. Try again.")
    st.stop()
if not available:
    st.info("ClickHouse has no stored forecasts for the stations on the France map.")
    st.stop()

pilot_station = os.environ.get("COPILOT_STATION_ID", "")
default_station = (
    st.session_state.get("last_station_id")
    or (pilot_station if pilot_station in stations else None)
)
active_station_id: str | None = st.session_state.get("active_station_id")
if active_station_id not in available:
    st.session_state["active_station_id"] = active_station_id = None

if not active_station_id:
    st.caption("ClickHouse · The map shows stations with a stored forecast.")
    picked_id, open_clicked = render_france_map(
        default_station,
        show_open_button=True,
        available_station_ids=available,
    )
    if open_clicked and picked_id:
        st.session_state["active_station_id"] = picked_id
        st.session_state["last_station_id"] = picked_id
        st.rerun()
else:
    if st.button("← Back to France map", key="back_to_france_map"):
        st.session_state["active_station_id"] = None
        st.rerun()

    station_id = active_station_id if active_station_id in stations else None
    meta = get_station_meta(station_id) if station_id else None
    if not station_id:
        st.info("Pick a station on the France map to open its forecast.")
        st.stop()
    try:
        live_data = live.load(station_id)
    except (ClickHouseError, OSError):
        st.error("Could not load the station forecast from ClickHouse. Try again or pick another station.")
        st.stop()
    if live_data is None:
        st.info("ClickHouse has no stored forecast for this station.")
        st.stop()
    data = live_data
    forecast_caption = f"ClickHouse · {data['model']} issued {data['issued_at']}"
    if meta:
        st.title(meta["name"], anchor=False)
        st.caption(
            f"{meta['basin']} · {meta['station_id']} · "
            f"Catchment {meta['area_km2']:.1f} km² · Low flow Q20 {meta['q20_m3_s']:.2f} m³/s · "
            f"{forecast_caption}"
        )
    else:
        st.title("Drought bulletin", anchor=False)
        st.caption(forecast_caption)

    tabs = st.tabs(["Bulletin", "Backtest", "Forecast"])
    bulletin, backtest = tabs[0], tabs[1]
    with tabs[2]:
        try:
            RenderCustomForecast(station_id)
        except (ClickHouseError, OSError):
            st.error("Could not load the forecast from ClickHouse. Try again.")
    with bulletin:
        RenderForecast(
            data["observed"],
            data["forecast"],
            data.get("threshold"),
            data["anomaly_score"],
            live=True,
            rain_included=data.get("rain_included", infer_rain_included(data.get("model", ""))),
        )
        RenderForecastEvidence(data, live.forecast_sql())
    with backtest:
        try:
            if live.benchmarks_available():
                RenderBacktestComparison(station_id)
            else:
                issued = data.get("backtest_issued_at") or data["issued_at"]
                RenderBacktest(
                    data["backtest"],
                    f"the Timestral run issued {issued}",
                    metrics=data.get("backtest_metrics"),
                )
        except (ClickHouseError, OSError):
            st.error("Could not load the backtest from ClickHouse. Try again.")
