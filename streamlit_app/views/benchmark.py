"""Read only view for the preregistered 30 basin CAMELS-FR benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "benchmark" / "multi_basin"

MODEL_ORDER = [
    "gr6j_cemaneige",
    "gr6j_assimilated",
    "timestral_28m_zs",
    "timestral_28m_adapted",
    "regional_lstm",
    "hybrid_gr6j_residual",
]

MODEL_LABELS = {
    "gr6j_cemaneige": "GR6J CemaNeige",
    "gr6j_assimilated": "GR6J assim.",
    "timestral_28m_zs": "Timestral ZS",
    "timestral_28m_adapted": "Timestral adapt.",
    "regional_lstm": "Regional LSTM",
    "hybrid_gr6j_residual": "Hybrid GR6J",
}

MODEL_COLORS = {
    "GR6J CemaNeige": "#94A3B8",
    "GR6J assim.": "#64748B",
    "Timestral ZS": "#38BDF8",
    "Timestral adapt.": "#0284C7",
    "Regional LSTM": "#22C55E",
    "Hybrid GR6J": "#F59E0B",
}

REGIME_LABELS = {
    "alpine_snow": "Alpine snow",
    "karst_groundwater": "Karst groundwater",
    "large_mainstem": "Large mainstem",
    "mediterranean_dry": "Mediterranean dry",
    "oceanic_pluvial": "Oceanic pluvial",
}

REGIME_COLORS = {
    "Alpine snow": "#38BDF8",
    "Karst groundwater": "#A78BFA",
    "Large mainstem": "#22C55E",
    "Mediterranean dry": "#F59E0B",
    "Oceanic pluvial": "#14B8A6",
}


@st.cache_data(show_spinner=False)
def load_benchmark_data() -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    summary = json.loads((BENCHMARK_DIR / "results" / "summary.json").read_text(encoding="utf-8"))
    per_station = pd.read_csv(BENCHMARK_DIR / "results" / "per_station.csv")
    stations = json.loads((BENCHMARK_DIR / "stations_30.json").read_text(encoding="utf-8"))
    return summary, per_station, stations


def _head_to_head(df: pd.DataFrame, baseline: str) -> list[tuple[str, int, int]]:
    piv = df.pivot(index="station_id", columns="model", values="kge")
    results: list[tuple[str, int, int]] = []
    for model in MODEL_ORDER:
        if model == baseline or model not in piv.columns or baseline not in piv.columns:
            continue
        valid = piv[[model, baseline]].dropna()
        wins = int((valid[model] > valid[baseline]).sum())
        losses = int((valid[model] <= valid[baseline]).sum())
        results.append((model, wins, losses))
    return results


def _gr6j_wins_over_lstm(
    df: pd.DataFrame, stations_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    piv = df.pivot(index="station_id", columns="model", values="kge")
    if "gr6j_cemaneige" not in piv.columns or "regional_lstm" not in piv.columns:
        return []
    rows = []
    for station_id, row in piv.iterrows():
        gr6j_kge = row["gr6j_cemaneige"]
        lstm_kge = row["regional_lstm"]
        if pd.notna(gr6j_kge) and pd.notna(lstm_kge) and gr6j_kge > lstm_kge:
            meta = stations_by_id.get(station_id, {})
            rows.append(
                {
                    "station_id": station_id,
                    "name": meta.get("name", station_id),
                    "regime": REGIME_LABELS.get(meta.get("regime", ""), meta.get("regime", "")),
                    "gr6j_kge": float(gr6j_kge),
                    "lstm_kge": float(lstm_kge),
                }
            )
    return sorted(rows, key=lambda item: item["gr6j_kge"] - item["lstm_kge"], reverse=True)


def RenderBenchmark() -> None:
    try:
        summary, per_station, stations = load_benchmark_data()
    except (OSError, ValueError):
        st.error(
            "Could not load the 30 basin benchmark files under benchmark/multi_basin/results/."
        )
        return

    stations_by_id = {row["station_id"]: row for row in stations}

    st.title("30 basin CAMELS-FR benchmark", anchor=False)
    st.caption(
        "Preregistered evaluation on 30 stratified French gauging stations across 5 regimes. "
        "Train 2012 to 2019, validation and conformal calibration 2020 to 2021, "
        f"held out test 2022-06-01 to 2025-11-30 ({summary['test_issue_dates']} non overlapping "
        "14 day windows per station)."
    )

    weather_label = (
        st.segmented_control(
            "Weather input on held out test",
            ["Archived NWP (primary)", "Observed weather (diagnostic)"],
            default="Archived NWP (primary)",
            required=True,
            key="benchmark_weather_mode",
        )
        or "Archived NWP (primary)"
    )
    mode = "nwp" if weather_label.startswith("Archived") else "observed"

    overall = summary["overall"][mode]
    gr6j_base = overall["gr6j_cemaneige"]
    best_kge_key = max(MODEL_ORDER, key=lambda m: overall[m]["kge_median"])
    best_crps_key = min(MODEL_ORDER, key=lambda m: overall[m]["crps_median"])
    best_low_key = max(MODEL_ORDER, key=lambda m: overall[m]["low_kge_median"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Stations",
        f"{summary['stations']}",
        delta=f"{summary['test_issue_dates']} windows each",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    c2.metric(
        "Best KGE",
        f"{overall[best_kge_key]['kge_median']:.3f}",
        delta=MODEL_LABELS[best_kge_key],
        delta_color="off",
        delta_arrow="off",
        help=f"Open loop GR6J median KGE: {gr6j_base['kge_median']:.3f}",
        border=True,
    )
    c3.metric(
        "Best CRPS",
        f"{overall[best_crps_key]['crps_median']:.3f}",
        delta=MODEL_LABELS[best_crps_key],
        delta_color="off",
        delta_arrow="off",
        help=f"Open loop GR6J median CRPS: {gr6j_base['crps_median']:.3f}",
        border=True,
    )
    c4.metric(
        "Best low flow KGE",
        f"{overall[best_low_key]['low_kge_median']:.3f}",
        delta=MODEL_LABELS[best_low_key],
        delta_color="off",
        delta_arrow="off",
        help=f"Open loop GR6J median low flow KGE: {gr6j_base['low_kge_median']:.3f}",
        border=True,
    )

    mode_df = per_station[per_station["weather_mode"] == mode].copy()
    overview_tab, explorer_tab = st.tabs(["Overview & Regimes", "Station Explorer"])

    with overview_tab:
        st.subheader("Overall model comparison (median across 30 stations)", anchor=False)
        overall_rows = []
        for model in MODEL_ORDER:
            m = overall[model]
            overall_rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "KGE": float(m["kge_median"]),
                    "NSE": float(m["nse_median"]),
                    "log NSE": float(m["log_nse_median"]),
                    "MAE": float(m["mae_median"]),
                    "CRPS": float(m["crps_median"]),
                    "Cov 80%": float(m["coverage_80_median"]),
                    "Peak (d)": float(m["peak_timing_mae_days_median"]),
                    "Low KGE": float(m["low_kge_median"]),
                    "High KGE": float(m["high_kge_median"]),
                }
            )
        st.dataframe(
            pd.DataFrame(overall_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "KGE": st.column_config.NumberColumn(format="%.3f"),
                "NSE": st.column_config.NumberColumn(format="%.3f"),
                "log NSE": st.column_config.NumberColumn(format="%.3f"),
                "MAE": st.column_config.NumberColumn(format="%.3f"),
                "CRPS": st.column_config.NumberColumn(format="%.3f"),
                "Cov 80%": st.column_config.NumberColumn(format="%.2f"),
                "Peak (d)": st.column_config.NumberColumn(format="%.2f"),
                "Low KGE": st.column_config.NumberColumn(format="%.3f"),
                "High KGE": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(
            "Higher is better for KGE, NSE, log NSE, Low KGE, and High KGE. "
            "Lower is better for MAE (m³/s), CRPS (m³/s), and Peak (d). Target Cov 80% is 0.80."
        )

        st.subheader("Median KGE by hydrological regime", anchor=False)
        by_regime = summary["by_regime"][mode]
        regime_chart_rows = []
        regime_table_rows = []
        for regime_key, regime_name in REGIME_LABELS.items():
            stats_by_model = by_regime[regime_key]
            table_row: dict[str, Any] = {"Regime": regime_name}
            best_model = max(MODEL_ORDER, key=lambda m: stats_by_model[m]["kge_median"])
            for model in MODEL_ORDER:
                kge_val = float(stats_by_model[model]["kge_median"])
                table_row[MODEL_LABELS[model]] = round(kge_val, 3)
                regime_chart_rows.append(
                    {
                        "Regime": regime_name,
                        "Model": MODEL_LABELS[model],
                        "Median KGE": kge_val,
                    }
                )
            table_row["Winner"] = MODEL_LABELS[best_model]
            regime_table_rows.append(table_row)

        model_domain = [MODEL_LABELS[m] for m in MODEL_ORDER]
        regime_chart = (
            alt.Chart(alt.Data(values=regime_chart_rows))
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "Model:N",
                    sort=model_domain,
                    title=None,
                    axis=alt.Axis(labelLimit=180),
                ),
                x=alt.X("Median KGE:Q", title="Median KGE (higher is better)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=model_domain,
                        range=[MODEL_COLORS[label] for label in model_domain],
                    ),
                    legend=None,
                ),
                row=alt.Row(
                    "Regime:N",
                    title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold"),
                ),
                tooltip=[
                    alt.Tooltip("Regime:N"),
                    alt.Tooltip("Model:N"),
                    alt.Tooltip("Median KGE:Q", format=".3f"),
                ],
            )
            .properties(height=120)
        )
        st.altair_chart(regime_chart, width="stretch")
        st.dataframe(pd.DataFrame(regime_table_rows), hide_index=True, width="stretch")

        st.subheader("Where GR6J wins and methodological caveats", anchor=False)
        left, right = st.columns(2)
        with left:
            st.markdown("**Head to head wins on station KGE vs open loop GR6J**")
            for model, wins, losses in _head_to_head(mode_df, "gr6j_cemaneige"):
                st.write(
                    f"* {MODEL_LABELS[model]}: **{wins}/30** wins (GR6J wins {losses}/30)"
                )
        with right:
            st.markdown("**Head to head wins on station KGE vs assimilated GR6J**")
            for model, wins, losses in _head_to_head(mode_df, "gr6j_assimilated"):
                st.write(
                    f"* {MODEL_LABELS[model]}: **{wins}/30** wins (assimilated GR6J wins {losses}/30)"
                )

        gr6j_over_lstm = _gr6j_wins_over_lstm(mode_df, stations_by_id)
        if gr6j_over_lstm:
            st.markdown("**Basins where open loop GR6J beats Regional LSTM**")
            for item in gr6j_over_lstm:
                st.write(
                    f"* `{item['station_id']}` ({item['name']}, {item['regime']}): "
                    f"GR6J **{item['gr6j_kge']:.3f}** vs LSTM {item['lstm_kge']:.3f}"
                )

        st.info(
            "Methodological caveats: GR6J used single point OpenMeteo forcing and the Python port "
            "calibrated with maxiter=40 on KGE over 2012 to 2019, not catchment averaged SAFRAN "
            "forcing or full airGR log NSE optimization. Both GR6J variants emit deterministic point "
            "forecasts (80% coverage is 0.00, so quantile CRPS equals MAE). Neural models were "
            "trained on observed weather and evaluated out of sample on 2022-06-01 to 2025-11-30."
        )

    with explorer_tab:
        st.subheader("30 benchmark stations across France", anchor=False)
        piv_kge = mode_df.pivot(index="station_id", columns="model", values="kge")
        map_rows = []
        for s in stations:
            sid = s["station_id"]
            rlabel = REGIME_LABELS.get(s["regime"], s["regime"])
            map_rows.append(
                {
                    "station_id": sid,
                    "name": s["name"],
                    "regime": rlabel,
                    "lon": float(s["lon"]),
                    "lat": float(s["lat"]),
                    "area_km2": float(s["area_km2"]),
                    "lstm_kge": float(piv_kge.loc[sid, "regional_lstm"])
                    if sid in piv_kge.index and "regional_lstm" in piv_kge.columns
                    else None,
                    "gr6j_kge": float(piv_kge.loc[sid, "gr6j_cemaneige"])
                    if sid in piv_kge.index and "gr6j_cemaneige" in piv_kge.columns
                    else None,
                }
            )
        regime_domain = list(REGIME_LABELS.values())
        station_map = (
            alt.Chart(alt.Data(values=map_rows))
            .mark_circle(size=140, stroke="#0F172A", strokeWidth=1)
            .encode(
                x=alt.X(
                    "lon:Q",
                    title="Longitude",
                    scale=alt.Scale(domain=[-5.5, 9.5]),
                ),
                y=alt.Y(
                    "lat:Q",
                    title="Latitude",
                    scale=alt.Scale(domain=[41.5, 51.5]),
                ),
                color=alt.Color(
                    "regime:N",
                    title="Regime",
                    scale=alt.Scale(
                        domain=regime_domain,
                        range=[REGIME_COLORS[label] for label in regime_domain],
                    ),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("name:N", title="Station"),
                    alt.Tooltip("station_id:N", title="ID"),
                    alt.Tooltip("regime:N", title="Regime"),
                    alt.Tooltip("area_km2:Q", title="Area (km²)", format=".1f"),
                    alt.Tooltip("lstm_kge:Q", title="Regional LSTM KGE", format=".3f"),
                    alt.Tooltip("gr6j_kge:Q", title="GR6J KGE", format=".3f"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(station_map, width="stretch")

        station_ids = [s["station_id"] for s in stations]
        selected_id = st.selectbox(
            "Select a station to inspect",
            options=station_ids,
            format_func=lambda sid: (
                f"{stations_by_id[sid]['name']} "
                f"({REGIME_LABELS.get(stations_by_id[sid]['regime'], stations_by_id[sid]['regime'])}"
                f" · {sid})"
            ),
            key="benchmark_station_select",
        )
        meta = stations_by_id[selected_id]
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Area (km²)", f"{meta['area_km2']:.0f}", border=True)
        a2.metric("Elev. (m)", f"{meta['elev_median_m']:.0f}", border=True)
        a3.metric("Snow", f"{meta['snow_frac']:.0%}", border=True)
        a4.metric("Karst", f"{meta['karst_frac']:.0%}", border=True)
        a5.metric("BFI", f"{meta['bfi']:.2f}", border=True)

        st_df = mode_df[mode_df["station_id"] == selected_id].copy()
        st_df["order"] = st_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
        st_df = st_df.sort_values("order")

        st_table = pd.DataFrame(
            {
                "Model": [MODEL_LABELS[m] for m in st_df["model"]],
                "KGE": st_df["kge"].values,
                "NSE": st_df["nse"].values,
                "log NSE": st_df["log_nse"].values,
                "MAE": st_df["mae"].values,
                "CRPS": st_df["crps"].values,
                "Cov 80%": st_df["coverage_80"].values,
                "Peak (d)": st_df["peak_timing_mae_days"].values,
                "Low KGE": st_df["low_kge"].values,
                "High KGE": st_df["high_kge"].values,
            }
        )
        st.dataframe(
            st_table,
            hide_index=True,
            width="stretch",
            column_config={
                "KGE": st.column_config.NumberColumn(format="%.3f"),
                "NSE": st.column_config.NumberColumn(format="%.3f"),
                "log NSE": st.column_config.NumberColumn(format="%.3f"),
                "MAE": st.column_config.NumberColumn(format="%.3f"),
                "CRPS": st.column_config.NumberColumn(format="%.3f"),
                "Cov 80%": st.column_config.NumberColumn(format="%.2f"),
                "Peak (d)": st.column_config.NumberColumn(format="%.2f"),
                "Low KGE": st.column_config.NumberColumn(format="%.3f"),
                "High KGE": st.column_config.NumberColumn(format="%.3f"),
            },
        )

        model_domain = [MODEL_LABELS[m] for m in MODEL_ORDER]
        st_chart = (
            alt.Chart(
                alt.Data(
                    values=[
                        {"Model": MODEL_LABELS[row["model"]], "KGE": float(row["kge"])}
                        for _, row in st_df.iterrows()
                    ]
                )
            )
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "Model:N",
                    sort=model_domain,
                    title=None,
                    axis=alt.Axis(labelLimit=180),
                ),
                x=alt.X("KGE:Q", title=f"KGE at {selected_id} ({weather_label})"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=model_domain,
                        range=[MODEL_COLORS[label] for label in model_domain],
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Model:N"),
                    alt.Tooltip("KGE:Q", format=".3f"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(st_chart, width="stretch")
