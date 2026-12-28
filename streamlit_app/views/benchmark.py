"""Read only view for the preregistered 30 basin CAMELS-FR benchmark results."""

from __future__ import annotations

import base64
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components
from views.map import (
    CARTO_POSITRON_NO_LABELS,
    load_france_geo_layers,
    satellite_map_style_url,
)

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.hydro.features import lyne_hollick_baseflow

BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "benchmark" / "multi_basin"

MODEL_ORDER = [
    "gr6j_cemaneige",
    "gr6j_assimilated",
    "timestral_28m_zs",
    "timestral_28m_adapted",
    "timestral_28m_seq_more_win_no_noise",
    "regional_lstm",
    "regional_lstm_200",
    "hybrid_gr6j_residual",
    "ensemble_3fam_global",
]

MODEL_LABELS = {
    "gr6j_cemaneige": "GR6J CemaNeige",
    "gr6j_assimilated": "GR6J assim.",
    "timestral_28m_zs": "Timestral ZS",
    "timestral_28m_adapted": "Timestral adapt.",
    "timestral_28m_seq_more_win_no_noise": "Timestral Seq",
    "regional_lstm": "Regional LSTM",
    "regional_lstm_200": "Regional LSTM 200",
    "hybrid_gr6j_residual": "Hybrid GR6J",
    "ensemble_3fam_global": "Quantile Ensemble",
}

MODEL_COLORS = {
    "GR6J CemaNeige": "#E2E8F0",
    "GR6J assim.": "#FB7185",
    "Timestral ZS": "#38BDF8",
    "Timestral adapt.": "#0284C7",
    "Timestral Seq": "#06B6D4",
    "Regional LSTM": "#22C55E",
    "Regional LSTM 200": "#10B981",
    "Hybrid GR6J": "#F59E0B",
    "Quantile Ensemble": "#A855F7",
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

REGIME_RGB = {
    "alpine_snow": [56, 189, 248, 240],
    "karst_groundwater": [167, 139, 250, 240],
    "large_mainstem": [34, 197, 94, 240],
    "mediterranean_dry": [245, 158, 11, 240],
    "oceanic_pluvial": [20, 184, 166, 240],
}

DROUGHT_LEVEL_ORDER: tuple[str, ...] = (
    "Bon",
    "Vigilance",
    "Alerte",
    "Alerte Renforcée",
    "Crise",
    "No data",
)

DROUGHT_COLORS: dict[str, str] = {
    "Bon": "#1EA7FF",
    "Vigilance": "#C7C9CC",
    "Alerte": "#FFF000",
    "Alerte Renforcée": "#FFA500",
    "Crise": "#FF0000",
    "No data": "#111111",
}

DROUGHT_RGB: dict[str, list[int]] = {
    "Bon": [30, 167, 255, 245],
    "Vigilance": [199, 201, 204, 245],
    "Alerte": [255, 240, 0, 245],
    "Alerte Renforcée": [255, 165, 0, 245],
    "Crise": [255, 0, 0, 245],
    "No data": [17, 17, 17, 245],
}

OBSERVED_KEY = "observed"
CARTO_VOYAGER_LABELS = "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json"


_MONTH_ABBR = (
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _resolve_drought_thresholds(
    station: dict[str, Any],
    *,
    target_date: str | None = None,
    threshold_mode: str = "annual",
) -> tuple[float | None, float | None, float | None, float | None, str]:
    """Return (q05, q10, q15, q25, label_suffix) for seasonal (same month) or annual mode."""
    if threshold_mode == "seasonal" and target_date and len(target_date) >= 7:
        try:
            m_int = int(target_date[5:7])
            if 1 <= m_int <= 12:
                mq = (station.get("monthly_q") or {}).get(str(m_int))
                if isinstance(mq, (list, tuple)) and len(mq) == 4:
                    return (
                        float(mq[0]),
                        float(mq[1]),
                        float(mq[2]),
                        float(mq[3]),
                        f"({_MONTH_ABBR[m_int]})",
                    )
        except (TypeError, ValueError):
            pass
    return (
        station.get("q05_train"),
        station.get("q10_train"),
        station.get("q15_train"),
        station.get("q25_train"),
        "",
    )


def classify_drought_level(
    flow: float | None,
    station: dict[str, Any],
    *,
    target_date: str | None = None,
    threshold_mode: str = "annual",
) -> str:
    """Classify flow into a PREMHYCE style percentile proxy level using 2012 to 2019 thresholds."""
    if flow is None or not np.isfinite(flow):
        return "No data"
    q05, q10, q15, q25, _ = _resolve_drought_thresholds(
        station, target_date=target_date, threshold_mode=threshold_mode
    )
    if q05 is None or q10 is None or q15 is None or q25 is None:
        return "No data"
    val = float(flow)
    if val < float(q05):
        return "Crise"
    if val < float(q10):
        return "Alerte Renforcée"
    if val < float(q15):
        return "Alerte"
    if val < float(q25):
        return "Vigilance"
    return "Bon"


def compute_drought_probabilities(
    p50: float | None,
    p10: float | None,
    p90: float | None,
    station: dict[str, Any],
    *,
    target_date: str | None = None,
    threshold_mode: str = "annual",
) -> dict[str, float]:
    """Estimate probability across the 5 alert levels from p10, p50, and p90 using a split normal in log space."""
    q05, q10, q15, q25, _ = _resolve_drought_thresholds(
        station, target_date=target_date, threshold_mode=threshold_mode
    )
    if (
        p50 is None
        or not np.isfinite(p50)
        or q05 is None
        or q10 is None
        or q15 is None
        or q25 is None
    ):
        return {"No data": 1.0}

    if (
        p10 is None
        or p90 is None
        or not np.isfinite(p10)
        or not np.isfinite(p90)
        or float(p90) <= float(p10) + 1e-9
    ):
        return {
            classify_drought_level(
                float(p50),
                station,
                target_date=target_date,
                threshold_mode=threshold_mode,
            ): 1.0
        }

    eps = 0.01
    z90 = 1.2815515655
    lp50 = math.log(max(float(p50), 0.0) + eps)
    sigma_lo = max((lp50 - math.log(max(float(p10), 0.0) + eps)) / z90, 0.0)
    sigma_hi = max((math.log(max(float(p90), 0.0) + eps) - lp50) / z90, 0.0)

    def _cdf(x: float) -> float:
        lx = math.log(max(float(x), 0.0) + eps)
        if lx < lp50:
            if sigma_lo <= 1e-9:
                return 0.0
            return 0.5 * (1.0 + math.erf((lx - lp50) / (sigma_lo * math.sqrt(2.0))))
        if sigma_hi <= 1e-9:
            return 1.0
        return 0.5 * (1.0 + math.erf((lx - lp50) / (sigma_hi * math.sqrt(2.0))))

    f05 = _cdf(float(q05))
    f10 = _cdf(float(q10))
    f15 = _cdf(float(q15))
    f25 = _cdf(float(q25))

    raw = {
        "Crise": max(0.0, f05),
        "Alerte Renforcée": max(0.0, f10 - f05),
        "Alerte": max(0.0, f15 - f10),
        "Vigilance": max(0.0, f25 - f15),
        "Bon": max(0.0, 1.0 - f25),
    }
    nonzero = {k: v for k, v in raw.items() if v > 0.0}
    total = sum(nonzero.values())
    if total <= 0.0:
        return {
            classify_drought_level(
                float(p50),
                station,
                target_date=target_date,
                threshold_mode=threshold_mode,
            ): 1.0
        }
    return {k: v / total for k, v in nonzero.items()}


def _make_pie_svg_data_uri(
    probs: dict[str, float],
    *,
    selected: bool = False,
    is_satellite: bool = False,
) -> str:
    """Encode a crisp 64x64 mini pie chart SVG as a base64 data URI."""
    cx, cy = 32.0, 32.0
    r = 24.0 if selected else 26.0
    parts: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
    ]
    if selected:
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="28.5" fill="none" stroke="#ffffff" stroke-width="4.5"/>'
        )

    ordered = [(lvl, float(probs.get(lvl, 0.0))) for lvl in DROUGHT_LEVEL_ORDER if probs.get(lvl, 0.0) > 1e-4]
    total = sum(v for _, v in ordered)
    if not ordered or total <= 0.0:
        ordered = [("No data", 1.0)]
        total = 1.0

    if len(ordered) == 1 or ordered[0][1] / total >= 0.999:
        lvl = ordered[0][0]
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{DROUGHT_COLORS[lvl]}"/>'
        )
    else:
        angle = -math.pi / 2.0
        for lvl, val in ordered:
            frac = val / total
            if frac <= 1e-4:
                continue
            sweep = frac * 2.0 * math.pi
            end_angle = angle + sweep
            x1 = cx + r * math.cos(angle)
            y1 = cy + r * math.sin(angle)
            x2 = cx + r * math.cos(end_angle)
            y2 = cy + r * math.sin(end_angle)
            large_arc = 1 if sweep > math.pi else 0
            parts.append(
                f'<path d="M {cx:.2f} {cy:.2f} L {x1:.2f} {y1:.2f} '
                f'A {r:.2f} {r:.2f} 0 {large_arc} 1 {x2:.2f} {y2:.2f} Z" '
                f'fill="{DROUGHT_COLORS[lvl]}"/>'
            )
            angle = end_angle

    ring_color = "#ffffff" if is_satellite else ("#0f172a" if selected else "#1e293b")
    ring_width = 3.2 if selected else 2.5
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" '
        f'stroke="{ring_color}" stroke-width="{ring_width:.1f}"/>'
    )
    parts.append("</svg>")
    encoded = base64.b64encode("".join(parts).encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _gain_rgb(delta: float | None) -> list[int]:
    if delta is None or not np.isfinite(delta):
        return [100, 116, 139, 210]
    if delta >= 0.15:
        return [22, 163, 74, 245]
    if delta >= 0.0:
        return [74, 222, 128, 240]
    if delta >= -0.05:
        return [250, 204, 21, 245]
    return [239, 68, 68, 245]


def _low_kge_rgb(val: float | None) -> list[int]:
    if val is None or not np.isfinite(val):
        return [100, 116, 139, 210]
    if val >= 0.7:
        return [34, 197, 94, 245]
    if val >= 0.4:
        return [56, 189, 248, 245]
    if val >= 0.0:
        return [245, 158, 11, 245]
    return [239, 68, 68, 245]


def _default_low_flow_issue_date(hydro_df: pd.DataFrame, stations_by_id: dict[str, dict[str, Any]]) -> str:
    """Pick the August/September issue date with the most stations observed below Q25 at lead 7."""
    issues = sorted(hydro_df["issued_at"].unique().tolist())
    summer = [d for d in issues if d[5:7] in ("07", "08", "09")]
    candidates = summer if summer else issues
    if not candidates:
        return ""
    leads = (pd.to_datetime(hydro_df["target_date"]) - pd.to_datetime(hydro_df["issued_at"])).dt.days
    lead7 = hydro_df[leads == 7]
    best_date = candidates[-1]
    best_count = -1
    for d in candidates:
        sub = lead7[lead7["issued_at"] == d]
        cnt = 0
        for _, r in sub.iterrows():
            s = stations_by_id.get(str(r["station_id"]))
            if s and pd.notna(r["observed"]) and s.get("q25_train") is not None:
                if float(r["observed"]) < float(s["q25_train"]):
                    cnt += 1
        if cnt > best_count:
            best_count = cnt
            best_date = d
    return best_date


def _build_drought_snapshot(
    hydro_df: pd.DataFrame,
    issue_date: str,
    lead_day: int,
    model_key: str,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Extract per station flow, interval, and actual observed flow for one issue date and lead."""
    sub = hydro_df[hydro_df["issued_at"] == issue_date].copy()
    if sub.empty:
        return {}, None
    lead_series = (pd.to_datetime(sub["target_date"]) - pd.to_datetime(sub["issued_at"])).dt.days
    sub = sub[lead_series == int(lead_day)]
    if sub.empty:
        return {}, None
    target_date = str(sub["target_date"].iloc[0])
    snap: dict[str, dict[str, Any]] = {}
    for _, r in sub.iterrows():
        sid = str(r["station_id"])
        obs_val = float(r["observed"]) if pd.notna(r["observed"]) else None
        if model_key == OBSERVED_KEY:
            flow_val = obs_val
            p10_val = None
            p90_val = None
        else:
            p50_col = f"{model_key}_p50"
            p10_col = f"{model_key}_p10"
            p90_col = f"{model_key}_p90"
            flow_val = float(r[p50_col]) if p50_col in sub.columns and pd.notna(r[p50_col]) else None
            p10_val = float(r[p10_col]) if p10_col in sub.columns and pd.notna(r[p10_col]) else None
            p90_val = float(r[p90_col]) if p90_col in sub.columns and pd.notna(r[p90_col]) else None
        snap[sid] = {
            "flow": flow_val,
            "p10": p10_val,
            "p90": p90_val,
            "observed": obs_val,
            "target_date": target_date,
        }
    return snap, target_date


def build_benchmark_map_deck(
    stations: list[dict[str, Any]],
    piv_kge: pd.DataFrame,
    *,
    selected_id: str | None = None,
    is_satellite: bool = False,
    map_style_name: str = "Open Map (Labels)",
    color_mode: str = "regime",
    drought_snapshot: dict[str, dict[str, Any]] | None = None,
    allowed_levels: set[str] | None = None,
    piv_low_kge: pd.DataFrame | None = None,
    vigieau_zones: dict[str, Any] | None = None,
    vigieau_opacity: float = 1.0,
    threshold_mode: str = "annual",
) -> pdk.Deck:
    """Build a PyDeck France map colored by regime, drought status, KGE gain, or low flow KGE."""
    outline_geo, basins_geo, rivers_geo = load_france_geo_layers()
    if map_style_name == "Satellite":
        is_satellite = True
    if is_satellite:
        style_url = satellite_map_style_url()
    elif map_style_name == "Editorial Light":
        style_url = CARTO_POSITRON_NO_LABELS
    else:
        style_url = CARTO_VOYAGER_LABELS

    rows = []
    for s in stations:
        sid = s["station_id"]
        regime_key = s["regime"]
        rlabel = REGIME_LABELS.get(regime_key, regime_key)
        ens_kge = (
            float(piv_kge.loc[sid, "ensemble_3fam_global"])
            if sid in piv_kge.index and "ensemble_3fam_global" in piv_kge.columns and pd.notna(piv_kge.loc[sid, "ensemble_3fam_global"])
            else None
        )
        lstm_kge = (
            float(piv_kge.loc[sid, "regional_lstm"])
            if sid in piv_kge.index and "regional_lstm" in piv_kge.columns and pd.notna(piv_kge.loc[sid, "regional_lstm"])
            else None
        )
        gr6j_kge = (
            float(piv_kge.loc[sid, "gr6j_cemaneige"])
            if sid in piv_kge.index and "gr6j_cemaneige" in piv_kge.columns and pd.notna(piv_kge.loc[sid, "gr6j_cemaneige"])
            else None
        )
        ens_txt = f"{ens_kge:.3f}" if ens_kge is not None else "n/a"
        lstm_txt = f"{lstm_kge:.3f}" if lstm_kge is not None else "n/a"
        gr6j_txt = f"{gr6j_kge:.3f}" if gr6j_kge is not None else "n/a"

        icon_data: dict[str, Any] | None = None
        icon_size = 13
        tooltip_line1 = ""
        tooltip_line2 = ""
        tooltip_line3 = ""
        tooltip_line4 = ""
        tooltip_line5 = ""
        if color_mode == "drought":
            snap = (drought_snapshot or {}).get(sid, {})
            flow_val = snap.get("flow")
            obs_val = snap.get("observed")
            p10_val = snap.get("p10")
            p90_val = snap.get("p90")
            td_str = snap.get("target_date")
            level = classify_drought_level(
                flow_val, s, target_date=td_str, threshold_mode=threshold_mode
            )
            if allowed_levels is not None and level not in allowed_levels:
                continue
            emp_key = "emp_probs_seasonal" if threshold_mode == "seasonal" else "emp_probs_annual"
            emp_list = snap.get(emp_key)
            if isinstance(emp_list, list) and len(emp_list) == 5 and sum(emp_list) > 0:
                total_p = float(sum(emp_list))
                probs = {
                    DROUGHT_LEVEL_ORDER[k]: float(emp_list[k]) / total_p
                    for k in range(5)
                    if emp_list[k] > 0
                }
                prob_source_note = " · empirical"
            else:
                probs = compute_drought_probabilities(
                    flow_val, p10_val, p90_val, s, target_date=td_str, threshold_mode=threshold_mode
                )
                prob_source_note = ""
            prob_items = [
                f"{lvl} {probs[lvl] * 100:.0f}%"
                for lvl in DROUGHT_LEVEL_ORDER
                if probs.get(lvl, 0.0) >= 0.01
            ]
            icon_data = {
                "url": _make_pie_svg_data_uri(
                    probs,
                    selected=(sid == selected_id),
                    is_satellite=is_satellite,
                ),
                "width": 64,
                "height": 64,
                "anchorX": 32,
                "anchorY": 32,
            }
            if len(stations) > 50:
                icon_size = 16 if sid == selected_id else 10.5
            else:
                icon_size = 19 if sid == selected_id else 13
            flow_txt = f"{flow_val:.2f} m³/s" if flow_val is not None else "No data"
            band_txt = (
                f" (p10 {p10_val:.2f} to p90 {p90_val:.2f})"
                if p10_val is not None and p90_val is not None
                else ""
            )
            if obs_val is not None:
                obs_level = classify_drought_level(
                    obs_val, s, target_date=td_str, threshold_mode=threshold_mode
                )
                obs_line = f"Observed: {obs_val:.2f} m³/s ({obs_level})"
            elif snap.get("last_observed_flow") is not None:
                last_date_txt = snap.get("last_observed_date") or "recent"
                obs_line = (
                    f"Last Hub'Eau: {float(snap['last_observed_flow']):.2f} m³/s ({last_date_txt})"
                )
            else:
                obs_line = "Observed: No data"
            q05_ref, _, _, q25_ref, q_lbl = _resolve_drought_thresholds(
                s, target_date=td_str, threshold_mode=threshold_mode
            )
            q25_txt = f"{float(q25_ref):.2f}" if q25_ref is not None else "n/a"
            q05_txt = f"{float(q05_ref):.2f}" if q05_ref is not None else "n/a"
            dot_color = DROUGHT_RGB.get(level, DROUGHT_RGB["No data"])
            zs_tag = " · zero shot" if not s.get("is_benchmark_30", True) else ""
            tooltip_line1 = f"Status: {level} · {rlabel} ({sid}){zs_tag}"
            tooltip_line2 = (
                f"Risk split: {' · '.join(prob_items)}{prob_source_note}" if prob_items else ""
            )
            tooltip_line3 = f"Forecast: {flow_txt}{band_txt}"
            tooltip_line4 = f"{obs_line} · Q25{q_lbl}={q25_txt}, Q05{q_lbl}={q05_txt}"
            if snap.get("is_live"):
                if s.get("country") == "UK":
                    tooltip_line5 = "Source: UK EA Hydrology (Regional LSTM EU)"
                elif s.get("country") == "DE":
                    tooltip_line5 = "Source: PEGELONLINE (Regional LSTM EU, rolling history)"
                else:
                    vig_lvl = snap.get("vigieau_level")
                    if vig_lvl:
                        zone_short = str(snap.get("vigieau_zone") or "")[:48]
                        tooltip_line5 = (
                            f"Official VigiEau: {vig_lvl} ({zone_short})"
                            if zone_short
                            else f"Official VigiEau: {vig_lvl}"
                        )
                    else:
                        tooltip_line5 = "Official VigiEau: Aucun arrêté"
        elif color_mode == "gain":
            delta = (ens_kge - gr6j_kge) if ens_kge is not None and gr6j_kge is not None else None
            dot_color = _gain_rgb(delta)
            delta_txt = f"{delta:+.3f}" if delta is not None else "n/a"
            tooltip_line1 = f"{rlabel} · {sid}"
            tooltip_line2 = f"Ensemble minus GR6J KGE: {delta_txt}"
            tooltip_line3 = f"Ensemble: {ens_txt} · GR6J: {gr6j_txt}"
        elif color_mode == "low_kge":
            low_val = (
                float(piv_low_kge.loc[sid, "ensemble_3fam_global"])
                if piv_low_kge is not None
                and sid in piv_low_kge.index
                and "ensemble_3fam_global" in piv_low_kge.columns
                and pd.notna(piv_low_kge.loc[sid, "ensemble_3fam_global"])
                else None
            )
            dot_color = _low_kge_rgb(low_val)
            low_txt = f"{low_val:.3f}" if low_val is not None else "n/a"
            tooltip_line1 = f"{rlabel} · {sid}"
            tooltip_line2 = f"Ensemble Low flow KGE: {low_txt}"
            tooltip_line3 = f"Overall Ensemble KGE: {ens_txt}"
        else:
            dot_color = REGIME_RGB.get(regime_key, [20, 120, 240, 240])
            tooltip_line1 = f"{rlabel} · {sid} · {float(s['area_km2']):.1f} km²"
            tooltip_line2 = f"Ensemble KGE: {ens_txt} · LSTM KGE: {lstm_txt}"
            tooltip_line3 = f"GR6J KGE: {gr6j_txt}"

        row_item: dict[str, Any] = {
            "station_id": sid,
            "name": s["name"],
            "regime": rlabel,
            "lon": float(s["lon"]),
            "lat": float(s["lat"]),
            "dot_color": dot_color,
            "radius": 8.0 if sid == selected_id else 5.2,
            "tooltip_title": s["name"],
            "tooltip_line1": tooltip_line1,
            "tooltip_line2": tooltip_line2,
            "tooltip_line3": tooltip_line3,
            "tooltip_line4": tooltip_line4,
            "tooltip_line5": tooltip_line5,
        }
        if icon_data is not None:
            row_item["icon_data"] = icon_data
            row_item["icon_size"] = icon_size
        rows.append(row_item)
    df_map = pd.DataFrame(rows)

    if color_mode == "drought":
        station_layer = pdk.Layer(
            "IconLayer",
            id="benchmark_stations",
            data=df_map,
            get_position="[lon, lat]",
            get_icon="icon_data",
            get_size="icon_size",
            size_units="'pixels'",
            size_min_pixels=9 if len(stations) > 50 else 11,
            size_max_pixels=18 if len(stations) > 50 else 22,
            pickable=True,
        )
    else:
        station_layer = pdk.Layer(
            "ScatterplotLayer",
            id="benchmark_stations",
            data=df_map,
            get_position="[lon, lat]",
            get_fill_color="dot_color",
            get_line_color=[255, 255, 255, 235] if is_satellite else [15, 23, 42, 225],
            stroked=True,
            radius_units="'pixels'",
            get_radius="radius",
            radius_min_pixels=4,
            radius_max_pixels=9,
            line_width_units="'pixels'",
            get_line_width=1.2,
            line_width_min_pixels=0.8,
            line_width_max_pixels=1.8,
            pickable=True,
        )

    layers = [
        pdk.Layer(
            "GeoJsonLayer",
            id="france_outline",
            data=outline_geo,
            stroked=True,
            filled=not is_satellite,
            get_fill_color=[244, 249, 252, 115],
            get_line_color=[255, 255, 255, 200] if is_satellite else [100, 126, 142, 175],
            line_width_units="'pixels'",
            get_line_width=1.4 if is_satellite else 1.2,
            line_width_min_pixels=1.0,
            line_width_max_pixels=2.0,
            pickable=False,
        ),
        pdk.Layer(
            "GeoJsonLayer",
            id="france_basins",
            data=basins_geo,
            stroked=True,
            filled=False,
            get_line_color=[255, 255, 255, 95] if is_satellite else [138, 162, 178, 90],
            line_width_units="'pixels'",
            get_line_width=0.9,
            line_width_min_pixels=0.7,
            line_width_max_pixels=1.2,
            pickable=False,
        ),
    ]
    if vigieau_zones and vigieau_zones.get("features"):
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                id="vigieau_zones",
                data=vigieau_zones,
                stroked=True,
                filled=True,
                get_fill_color="properties.fill_color",
                get_line_color="properties.line_color",
                line_width_units="'pixels'",
                get_line_width=1.0,
                line_width_min_pixels=0.8,
                line_width_max_pixels=1.6,
                opacity=float(vigieau_opacity),
                pickable=False,
            )
        )
    layers.extend(
        [
            pdk.Layer(
                "GeoJsonLayer",
                id="rivers_glow",
                data=rivers_geo,
                stroked=True,
                filled=False,
                get_line_color=[14, 165, 233, 115] if is_satellite else [56, 189, 248, 60],
                get_line_width="properties.glow_width_px",
                line_width_units="'pixels'",
                line_width_min_pixels=3.0 if is_satellite else 2.8,
                line_width_max_pixels=9.0,
                line_cap_rounded=True,
                line_joint_rounded=True,
                pickable=False,
            ),
            pdk.Layer(
                "GeoJsonLayer",
                id="rivers_core",
                data=rivers_geo,
                stroked=True,
                filled=False,
                get_line_color=[125, 211, 252, 245] if is_satellite else "properties.color",
                get_line_width="properties.width_px",
                line_width_units="'pixels'",
                line_width_min_pixels=1.3 if is_satellite else 1.2,
                line_width_max_pixels=3.8,
                line_cap_rounded=True,
                line_joint_rounded=True,
                pickable=False,
            ),
        ]
    )
    if not df_map.empty:
        layers.append(station_layer)

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=46.15, longitude=2.7, zoom=4.75, pitch=0),
        map_provider="carto",
        map_style=style_url,
        tooltip={
            "html": (
                "<div style='font-family:sans-serif;font-size:12px;line-height:1.4;"
                "max-width:290px;white-space:normal;word-wrap:break-word;'>"
                "<div style='font-weight:700;font-size:13px;margin-bottom:3px;'>{tooltip_title}</div>"
                "<div style='color:#e2e8f0;'>{tooltip_line1}</div>"
                "<div style='color:#cbd5e1;'>{tooltip_line2}</div>"
                "<div style='color:#cbd5e1;'>{tooltip_line3}</div>"
                "<div style='color:#94a3b8;font-size:11px;margin-top:2px;'>{tooltip_line4}</div>"
                "<div style='color:#fbbf24;font-size:11.5px;margin-top:2px;'>{tooltip_line5}</div>"
                "</div>"
            ),
            "style": {
                "backgroundColor": "rgba(15, 23, 42, 0.96)",
                "color": "#f8fafc",
                "borderRadius": "8px",
                "padding": "8px 11px",
                "maxWidth": "310px",
                "whiteSpace": "normal",
                "boxShadow": "0 4px 14px rgba(0,0,0,0.35)",
            },
        },
    )


HYDROGRAPH_MODELS = [
    "ensemble_3fam_global",
    "regional_lstm",
    "timestral_28m_seq_more_win_no_noise",
    "hybrid_gr6j_residual",
    "timestral_28m_adapted",
    "timestral_28m_zs",
]


@st.cache_data(show_spinner=False)
def _load_benchmark_data_cached(
    fingerprint: tuple[int, int, int, int, int, int],
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    del fingerprint
    summary = json.loads((BENCHMARK_DIR / "results" / "summary.json").read_text(encoding="utf-8"))
    per_station = pd.read_csv(BENCHMARK_DIR / "results" / "per_station.csv")
    stations = json.loads((BENCHMARK_DIR / "stations_30.json").read_text(encoding="utf-8"))
    return summary, per_station, stations


def load_benchmark_data() -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    summary_st = (BENCHMARK_DIR / "results" / "summary.json").stat()
    csv_st = (BENCHMARK_DIR / "results" / "per_station.csv").stat()
    stations_st = (BENCHMARK_DIR / "stations_30.json").stat()
    fingerprint = (
        summary_st.st_mtime_ns,
        summary_st.st_size,
        csv_st.st_mtime_ns,
        csv_st.st_size,
        stations_st.st_mtime_ns,
        stations_st.st_size,
    )
    return _load_benchmark_data_cached(fingerprint)


@st.cache_data(show_spinner=False)
def _load_backtest_hydrographs_cached(mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "backtest_hydrographs.csv.gz"
    return pd.read_csv(path)


def load_backtest_hydrographs() -> pd.DataFrame | None:
    path = BENCHMARK_DIR / "results" / "backtest_hydrographs.csv.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    return _load_backtest_hydrographs_cached(st_info.st_mtime_ns, st_info.st_size)


LIVE_FORECAST_MODELS: tuple[str, ...] = (
    "regional_lstm",
    "hybrid_gr6j_residual",
    "gr6j_cemaneige",
    "gr6j_assimilated",
)


@st.cache_data(show_spinner=False)
def _load_all_stations_cached(mtime_ns: int, size: int) -> list[dict[str, Any]]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "stations_all.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_stations() -> list[dict[str, Any]]:
    path = BENCHMARK_DIR / "stations_all.json"
    if path.is_file():
        st_info = path.stat()
        try:
            return _load_all_stations_cached(st_info.st_mtime_ns, st_info.st_size)
        except (OSError, ValueError):
            pass
    _, _, bench30 = load_benchmark_data()
    return bench30


@st.cache_data(show_spinner=False)
def _load_backtest_extra_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "backtest_extra_hydrographs.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def load_backtest_extra_hydrographs() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "backtest_extra_hydrographs.json.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_backtest_extra_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


def _build_extra_backtest_snapshot(
    extra_payload: dict[str, Any],
    chosen_issue: str,
    lead_day: int,
) -> tuple[dict[str, dict[str, Any]], str]:
    traces = extra_payload.get("traces") or {}
    fr_issues = list(extra_payload.get("fr_issue_dates") or [])
    de_issues = list(extra_payload.get("de_issue_dates") or [])
    iss_idx = fr_issues.index(chosen_issue) if chosen_issue in fr_issues else -1
    snap: dict[str, dict[str, Any]] = {}
    target_txt = ""
    for sid, tr in traces.items():
        iss_arr = tr.get("issued_at") or []
        td_arr = tr.get("target_date") or []
        obs_arr = tr.get("observed") or []
        p10_arr = tr.get("p10") or []
        p50_arr = tr.get("p50") or []
        p90_arr = tr.get("p90") or []
        if not iss_arr:
            continue
        target_iss = chosen_issue
        if target_iss not in iss_arr:
            if de_issues and 0 <= iss_idx < len(de_issues) and de_issues[iss_idx] in iss_arr:
                target_iss = de_issues[iss_idx]
            else:
                target_iss = iss_arr[-1]
        matches = [i for i, d in enumerate(iss_arr) if d == target_iss]
        if not matches:
            continue
        pick_i = matches[min(max(lead_day - 1, 0), len(matches) - 1)]
        if not target_txt and target_iss == chosen_issue:
            target_txt = str(td_arr[pick_i])
        snap[sid] = {
            "flow": p50_arr[pick_i],
            "p10": p10_arr[pick_i],
            "p50": p50_arr[pick_i],
            "p90": p90_arr[pick_i],
            "observed": obs_arr[pick_i],
            "target_date": str(td_arr[pick_i]),
            "issued_at": target_iss,
            "is_live": False,
        }
    return snap, target_txt


def _render_extra_backtest_hydrograph(
    selected_id: str,
    extra_payload: dict[str, Any],
    station_meta: dict[str, Any],
) -> None:
    tr = (extra_payload.get("traces") or {}).get(selected_id)
    if not tr:
        st.info("No backtest trace available for this station.")
        return
    model_lbl = "Regional LSTM EU" if tr.get("model") == "regional_lstm_eu" else "Regional LSTM 200"
    cohort_lbl = str(station_meta.get("cohort") or station_meta.get("regime") or "Zero shot backtest")
    period_lbl = str(tr.get("period") or "")
    st.subheader(f"Zero shot backtest hydrograph ({cohort_lbl})", anchor=False)
    st.caption(
        f"{model_lbl} · 14 day forecasts ({period_lbl}, {tr.get('weather_mode', 'observed')} weather). "
        "Each 14 day run breaks cleanly at the vertical dashed re issue marker while Observed stays continuous."
    )
    bm = station_meta.get("backtest_metrics") or {}
    if bm:
        mc = st.columns(5)
        for col, (lbl, key, fmt) in zip(
            mc,
            (
                ("KGE", "kge", "{:.3f}"),
                ("KGE(sqrt)", "kge_sqrt", "{:.3f}"),
                ("log NSE", "log_nse", "{:.3f}"),
                ("Low KGE", "low_kge", "{:.3f}"),
                ("Cov 80%", "coverage_80", "{:.1%}"),
            ),
        ):
            val = bm.get(key)
            col.metric(lbl, fmt.format(float(val)) if val is not None else "n/a", border=True)

    c1, c2, c3 = st.columns([1.2, 1.0, 0.8])
    show_obs = c1.checkbox("Observed", value=True, key="extra_bt_show_obs")
    show_band = c2.checkbox("p10 to p90 band", value=True, key="extra_bt_show_band")
    y_scale_label = c3.segmented_control("Y scale", ["Linear", "Log"], default="Linear", key="extra_bt_yscale") or "Linear"
    use_log = y_scale_label == "Log"
    def _sf(v: float) -> float:
        return max(float(v), 1e-3) if use_log else float(v)

    iss_arr = tr.get("issued_at") or []
    td_arr = tr.get("target_date") or []
    obs_arr = tr.get("observed") or []
    p10_arr = tr.get("p10") or []
    p50_arr = tr.get("p50") or []
    p90_arr = tr.get("p90") or []

    obs_rows: list[dict[str, Any]] = []
    fcst_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    band_edges: list[dict[str, Any]] = []
    seen_issues: set[str] = set()
    for iss, td, o, p10, p50, p90 in zip(iss_arr, td_arr, obs_arr, p10_arr, p50_arr, p90_arr):
        seen_issues.add(str(iss))
        lead_num = int((pd.Timestamp(td) - pd.Timestamp(iss)).days)
        lead_lbl = f"+{lead_num}d"
        if show_obs and o is not None:
            obs_rows.append(
                {
                    "target_date": td,
                    "issued_at": iss,
                    "lead_day": lead_lbl,
                    "flow": _sf(o),
                    "series": "Observed",
                    "segment_key": "Observed",
                }
            )
        if p50 is not None:
            fcst_rows.append(
                {
                    "target_date": td,
                    "issued_at": iss,
                    "lead_day": lead_lbl,
                    "flow": _sf(p50),
                    "series": model_lbl,
                    "segment_key": f"{model_lbl}|{iss}",
                }
            )
        if show_band and p10 is not None and p90 is not None:
            v10, v90 = _sf(p10), _sf(p90)
            band_rows.append({"target_date": td, "p10": v10, "p90": v90, "segment_key": f"band|{iss}"})
            band_edges.append({"target_date": td, "flow": v10, "segment_key": f"band|{iss}|p10"})
            band_edges.append({"target_date": td, "flow": v90, "segment_key": f"band|{iss}|p90"})

    brush = alt.selection_interval(encodings=["x"], name="extra_bt_zoom")
    detail_x = alt.X("target_date:T", title=None, scale=alt.Scale(domain=brush), axis=alt.Axis(tickCount=7))
    overview_x = alt.X(
        "target_date:T",
        title="Drag to zoom period (double click to reset)",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%b %Y", tickCount=6),
    )
    flow_title = "River flow (m³/s, log)" if use_log else "River flow (m³/s)"
    y_sc = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    col_enc = alt.Color(
        "series:N",
        scale=alt.Scale(domain=["Observed", model_lbl], range=["#22D3EE", "#10B981"]),
        legend=alt.Legend(title=None, orient="top", columns=3, symbolOpacity=1),
    )
    tt = [
        alt.Tooltip("target_date:T", title="Date"),
        alt.Tooltip("series:N", title="Series"),
        alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
        alt.Tooltip("issued_at:N", title="Issued"),
        alt.Tooltip("lead_day:N", title="Lead"),
    ]
    layers: list[alt.Chart] = []
    if band_rows:
        layers.append(
            alt.Chart(alt.Data(values=band_rows))
            .transform_filter(brush)
            .mark_area(opacity=0.26, color="#10B981", clip=True)
            .encode(x=detail_x, y=alt.Y("p10:Q", title=flow_title, scale=y_sc), y2="p90:Q", detail="segment_key:N")
        )
        layers.append(
            alt.Chart(alt.Data(values=band_edges))
            .transform_filter(brush)
            .mark_line(strokeWidth=0.9, opacity=0.7, strokeDash=[3, 2], color="#10B981", clip=True)
            .encode(x=detail_x, y=alt.Y("flow:Q", title=flow_title, scale=y_sc), detail="segment_key:N")
        )
    if fcst_rows:
        layers.append(
            alt.Chart(alt.Data(values=fcst_rows))
            .transform_filter(brush)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(x=detail_x, y=alt.Y("flow:Q", title=flow_title, scale=y_sc), color=col_enc, detail="segment_key:N", tooltip=tt)
        )
    if obs_rows:
        layers.append(
            alt.Chart(alt.Data(values=obs_rows))
            .transform_filter(brush)
            .mark_line(strokeWidth=2.8, clip=True)
            .encode(x=detail_x, y=alt.Y("flow:Q", title=flow_title, scale=y_sc), color=col_enc, tooltip=tt)
        )
    q20_v = station_meta.get("q20_train")
    if q20_v is not None:
        layers.append(
            alt.Chart(alt.Data(values=[{"q20": _sf(float(q20_v))}]))
            .mark_rule(color="#EF4444", strokeDash=[4, 4], strokeWidth=1.5)
            .encode(y=alt.Y("q20:Q", title=flow_title, scale=y_sc), tooltip=[alt.Tooltip("q20:Q", title="Q20 (m³/s)", format=".2f")])
        )
    if seen_issues:
        rules = [{"target_date": d, "issued_at": d} for d in sorted(seen_issues)]
        layers.append(
            alt.Chart(alt.Data(values=rules))
            .transform_filter(brush)
            .mark_rule(color="#94A3B8", strokeDash=[3, 3], strokeWidth=0.9, opacity=0.42, clip=True)
            .encode(x=detail_x, tooltip=[alt.Tooltip("issued_at:N", title="Forecast issued")])
        )
    if not layers:
        st.info("Tick at least one curve above to display the hydrograph.")
        return
    detail_chart = alt.layer(*layers).properties(width="container", height=320)
    ov_rows = obs_rows + fcst_rows
    if ov_rows:
        ov_chart = (
            alt.Chart(alt.Data(values=ov_rows))
            .mark_line(strokeWidth=1.3, opacity=0.85)
            .encode(
                x=overview_x,
                y=alt.Y("flow:Q", title=None, scale=y_sc, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                color=alt.Color("series:N", scale=alt.Scale(domain=["Observed", model_lbl], range=["#22D3EE", "#10B981"]), legend=None),
                detail="segment_key:N",
            )
            .add_params(brush)
            .properties(width="container", height=62)
        )
        full = alt.vconcat(detail_chart, ov_chart, spacing=8).resolve_scale(color="independent")
        st.altair_chart(full, width="stretch")
    else:
        st.altair_chart(detail_chart, width="stretch")


@st.cache_data(show_spinner=False)
def _load_eu_stations_cached(mtime_ns: int, size: int) -> list[dict[str, Any]]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "stations_eu.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_eu_stations() -> list[dict[str, Any]]:
    path = BENCHMARK_DIR / "stations_eu.json"
    if not path.is_file():
        return []
    st_info = path.stat()
    try:
        return _load_eu_stations_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return []


@st.cache_data(show_spinner=False)
def _load_live_eu_forecasts_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "live_forecasts_eu_latest.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def load_live_eu_forecasts() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "live_forecasts_eu_latest.json.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_live_eu_forecasts_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_vigieau_zones_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "vigieau_zones_latest.geojson.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def load_vigieau_zones() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "vigieau_zones_latest.geojson.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_vigieau_zones_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_live_forecasts_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "live_forecasts_latest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_live_forecasts() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "live_forecasts_latest.json"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_live_forecasts_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_zero_shot_pub_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "zero_shot_pub_eval.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_zero_shot_pub_eval() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "zero_shot_pub_eval.json"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_zero_shot_pub_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_cross_country_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "cross_country_eval.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_cross_country_eval() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "cross_country_eval.json"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_cross_country_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


def _render_cross_country_section(cc_eval: dict[str, Any]) -> None:
    de = cc_eval.get("de") or {}
    uk = cc_eval.get("uk") or {}
    if not de and not uk:
        return
    st.subheader("Cross country zero shot transfer (Germany and UK)", anchor=False)
    st.caption(
        "Evaluated on 25 unseen German (CAMELS-DE, 2017 to 2020) and 25 unseen UK (NRFA gdf + cdr, "
        "2022 to 2025) basins: France only Regional LSTM 200 vs Pan European Regional LSTM EU "
        "(200 FR + 60 DE <= 2016 + 60 UK <= 2021). Official CAMELS-DE HBV/LSTM baselines are open loop."
    )

    def _fmt_row(
        cohort: str,
        model_lbl: str,
        n_st: int,
        ov: dict[str, Any],
        q05: dict[str, Any] | None,
    ) -> dict[str, Any]:
        q05 = q05 or {}
        return {
            "Cohort": cohort,
            "Model": model_lbl,
            "Basins": n_st,
            "KGE": f"{ov['kge']:.3f}" if ov.get("kge") is not None else "n/a",
            "KGE(sqrt)": f"{ov['kge_sqrt']:.3f}" if ov.get("kge_sqrt") is not None else "n/a",
            "NSE": f"{ov['nse']:.3f}" if ov.get("nse") is not None else "n/a",
            "log NSE": f"{ov['log_nse']:.3f}" if ov.get("log_nse") is not None else "n/a",
            "Low KGE": f"{ov['low_kge']:.3f}" if ov.get("low_kge") is not None else "n/a",
            "Cov 80%": f"{ov['coverage_80'] * 100:.1f}%" if ov.get("coverage_80") is not None else "n/a",
            "Bias": f"{ov['bias_ratio']:.3f}" if ov.get("bias_ratio") is not None else "n/a",
            "BSS +1d": f"{q05['+1d']['bss']:+.3f}" if (q05.get("+1d") or {}).get("bss") is not None else "n/a",
            "BSS +14d": f"{q05['+14d']['bss']:+.3f}" if (q05.get("+14d") or {}).get("bss") is not None else "n/a",
        }

    rows: list[dict[str, Any]] = []
    if de:
        n_de = int(de.get("n_stations") or 0)
        off = de.get("official_camels_de_baselines") or {}
        if off.get("camels_de_hbv"):
            rows.append(_fmt_row("DE (CAMELS-DE)", "Official HBV (open loop)", n_de, off["camels_de_hbv"], None))
        if off.get("camels_de_lstm"):
            rows.append(_fmt_row("DE (CAMELS-DE)", "Official LSTM (open loop)", n_de, off["camels_de_lstm"], None))
        fr_de = de.get("france_only_baseline") or {}
        if fr_de.get("overall_median"):
            rows.append(_fmt_row("DE (CAMELS-DE)", "Regional LSTM 200 (FR only)", n_de, fr_de["overall_median"], fr_de.get("crise_q05")))
        rows.append(_fmt_row("DE (CAMELS-DE)", "Regional LSTM EU (320 EU)", n_de, de.get("overall_median") or {}, (de.get("drought_metrics") or {}).get("crise_q05")))
    if uk:
        n_uk = int(uk.get("n_stations") or 0)
        fr_uk = uk.get("france_only_baseline") or {}
        if fr_uk.get("overall_median"):
            rows.append(_fmt_row("UK (NRFA cdr)", "Regional LSTM 200 (FR only)", n_uk, fr_uk["overall_median"], fr_uk.get("crise_q05")))
        rows.append(_fmt_row("UK (NRFA cdr)", "Regional LSTM EU (320 EU)", n_uk, uk.get("overall_median") or {}, (uk.get("drought_metrics") or {}).get("crise_q05")))
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


@st.cache_data(show_spinner=False)
def _load_live_forecasts_90d_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "live_forecasts_90d.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def load_live_forecasts_90d() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "live_forecasts_90d.json.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_live_forecasts_90d_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


SEASONAL_90D_BT_KEY = "regional_lstm_200_90d"
SEASONAL_90D_BT_LABEL = "Regional LSTM 200 (90d ESP)"


@st.cache_data(show_spinner=False)
def _load_backtest_seasonal_90d_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "backtest_seasonal_90d.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def load_backtest_seasonal_90d() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "backtest_seasonal_90d.json.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_backtest_seasonal_90d_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


def _build_backtest_90d_drought_snapshot(
    bt_90d_payload: dict[str, Any],
    issue_date: str,
    lead_day: int,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Extract per station 90 day backtest forecast and actual flow for one issue & lead day."""
    w = (bt_90d_payload.get("windows") or {}).get(issue_date)
    if not w:
        return {}, None
    fcst_dates = w.get("forecast_dates") or []
    idx = max(0, int(lead_day) - 1)
    if idx >= len(fcst_dates):
        return {}, None
    td = str(fcst_dates[idx])
    snap: dict[str, dict[str, Any]] = {}
    for sid, rec in (w.get("stations") or {}).items():
        p50_l = rec.get("p50") or []
        p10_l = rec.get("p10") or []
        p90_l = rec.get("p90") or []
        obs_l = rec.get("obs") or []
        fv = p50_l[idx] if idx < len(p50_l) else None
        p10v = p10_l[idx] if idx < len(p10_l) else None
        p90v = p90_l[idx] if idx < len(p90_l) else None
        ov = obs_l[idx] if idx < len(obs_l) else None
        snap[str(sid)] = {
            "flow": float(fv) if fv is not None else None,
            "p10": float(p10v) if p10v is not None else None,
            "p90": float(p90v) if p90v is not None else None,
            "observed": float(ov) if ov is not None else None,
            "target_date": td,
            "is_live": False,
        }
    return snap, td


def _compute_vcn(values: list[float | None] | np.ndarray, window: int) -> float | None:
    """Minimum `window` day rolling mean discharge (e.g. VCN3 or VCN10)."""
    arr = np.array(
        [float(x) if (x is not None and math.isfinite(float(x))) else np.nan for x in values],
        dtype=np.float64,
    )
    if arr.size < window or np.all(~np.isfinite(arr)):
        return None
    s = pd.Series(arr).rolling(window=window, min_periods=window).mean()
    fin = s.dropna()
    return float(fin.min()) if not fin.empty else None


def _render_vcn_strip(
    p50_14d: list[float | None],
    p50_90d: list[float | None] | None,
    station_meta: dict[str, Any] | None,
) -> None:
    vcn3_14 = _compute_vcn(p50_14d[:14], 3)
    vcn10_14 = _compute_vcn(p50_14d[:14], 10)
    vcn3_90 = _compute_vcn(p50_90d, 3) if p50_90d else None
    vcn10_90 = _compute_vcn(p50_90d, 10) if p50_90d else None
    q05_ref = (station_meta or {}).get("q05_train")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Forecast VCN3 (14d)",
        f"{vcn3_14:.2f} m³/s" if vcn3_14 is not None else "n/a",
        f"90d: {vcn3_90:.2f} m³/s" if vcn3_90 is not None else None,
        delta_color="off",
        border=True,
    )
    c2.metric(
        "Forecast VCN10 (14d)",
        f"{vcn10_14:.2f} m³/s" if vcn10_14 is not None else "n/a",
        f"90d: {vcn10_90:.2f} m³/s" if vcn10_90 is not None else None,
        delta_color="off",
        border=True,
    )
    c3.metric(
        "Historical Q05 ref",
        f"{float(q05_ref):.2f} m³/s" if q05_ref is not None else "n/a",
        "2012 to 2019 baseline",
        delta_color="off",
        border=True,
    )


def _render_backtest_90d_hydrograph(
    selected_id: str,
    bt_90d_payload: dict[str, Any],
    issue_date: str,
    station_meta: dict[str, Any] | None = None,
    *,
    show_heading: bool = True,
    show_issue_picker: bool = False,
) -> None:
    """Render 90 day backtest replay: Observed vs Regional LSTM 200 ESP vs Climatology."""
    bt_issues = list(bt_90d_payload.get("issue_dates") or [])
    if show_issue_picker and bt_issues:
        if st.session_state.get("bt90_chart_issue") not in bt_issues:
            st.session_state["bt90_chart_issue"] = issue_date if issue_date in bt_issues else ("2022-06-01" if "2022-06-01" in bt_issues else bt_issues[0])
        issue_date = st.selectbox(
            "Quarterly issue date (2022 to 2025)",
            options=bt_issues,
            key="bt90_chart_issue",
        )
    w = (bt_90d_payload.get("windows") or {}).get(issue_date) or {}
    rec = (w.get("stations") or {}).get(selected_id)
    fcst_dates = w.get("forecast_dates") or []
    if not rec or not fcst_dates:
        st.info("No 90 day backtest replay is available for this station and issue date.")
        return

    nwp_days = int(bt_90d_payload.get("nwp_days", 14))
    if show_heading:
        st.subheader(f"90 day backtest replay (issued {issue_date})", anchor=False)
    c1, c2, c3, c4, c_scale = st.columns([0.95, 1.05, 1.1, 1.25, 1.0])
    show_clim = c1.checkbox("Climatology", value=True, key="bt90_show_clim")
    show_band = c2.checkbox("p10 to p90", value=True, key="bt90_show_band")
    show_thresh = c3.checkbox("Q05 / Q25", value=True, key="bt90_show_thresh")
    show_bf = c4.checkbox("Baseflow (LH)", value=False, key="bt90_show_bf")
    y_scale_label = (
        c_scale.segmented_control(
            "Y scale",
            ["Linear", "Log"],
            default="Linear",
            label_visibility="collapsed",
            key="bt90_hydrograph_yscale",
        )
        or "Linear"
    )
    use_log = y_scale_label == "Log"

    def _safe(v: float) -> float:
        return max(float(v), 1e-3) if use_log else float(v)

    obs_lbl = "Observed (actual)"
    d14_lbl = "Days 1 to 14 (obs)"
    esp_lbl = "Days 15 to 90 (ESP)"
    clim_lbl = "Climatology"
    bf_lbl = "Baseflow (LH)"
    band_lbl = "p10 to p90 band"
    q05_lbl = "Monthly Q05"
    q25_lbl = "Monthly Q25"

    p10s = rec.get("p10") or []
    p50s = rec.get("p50") or []
    p90s = rec.get("p90") or []
    obss = rec.get("obs") or []
    clims = rec.get("clim_p50") or []

    line_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    for i, d_str in enumerate(fcst_dates):
        if i < len(obss) and obss[i] is not None:
            line_rows.append({"date": str(d_str), "flow": _safe(float(obss[i])), "series": obs_lbl})
        if i < len(p50s) and p50s[i] is not None:
            lbl = d14_lbl if i < nwp_days else esp_lbl
            line_rows.append({"date": str(d_str), "flow": _safe(float(p50s[i])), "series": lbl})
        if show_clim and i < len(clims) and clims[i] is not None:
            line_rows.append({"date": str(d_str), "flow": _safe(float(clims[i])), "series": clim_lbl})
        if show_band and i < len(p10s) and i < len(p90s) and p10s[i] is not None and p90s[i] is not None:
            band_rows.append({"date": str(d_str), "p10": _safe(float(p10s[i])), "p90": _safe(float(p90s[i])), "series": band_lbl})

    if len(fcst_dates) > nwp_days and len(p50s) > nwp_days and p50s[nwp_days - 1] is not None:
        line_rows.append({"date": str(fcst_dates[nwp_days - 1]), "flow": _safe(float(p50s[nwp_days - 1])), "series": esp_lbl})

    thresh_rows: list[dict[str, Any]] = []
    monthly_q = (station_meta or {}).get("monthly_q") or {}
    if show_thresh and monthly_q:
        for d_str in fcst_dates:
            m_key = str(int(str(d_str).split("-")[1]))
            mv = monthly_q.get(m_key)
            if mv and len(mv) >= 4:
                thresh_rows.append({"date": str(d_str), "flow": _safe(float(mv[0])), "series": q05_lbl})
                thresh_rows.append({"date": str(d_str), "flow": _safe(float(mv[3])), "series": q25_lbl})

    if show_bf:
        bf_vals = lyne_hollick_baseflow(p50s)
        for d_str, bv in zip(fcst_dates, bf_vals):
            if math.isfinite(float(bv)):
                line_rows.append({"date": str(d_str), "flow": _safe(float(bv)), "series": bf_lbl})

    color_domain = [obs_lbl, d14_lbl, esp_lbl, clim_lbl, bf_lbl, q05_lbl, q25_lbl, band_lbl]
    color_range = ["#22D3EE", "#A855F7", "#F59E0B", "#94A3B8", "#14B8A6", "#EF4444", "#CBD5E1", "#F59E0B"]
    dash_domain = [obs_lbl, d14_lbl, esp_lbl, clim_lbl, bf_lbl, q05_lbl, q25_lbl]
    dash_range = [[1, 0], [1, 0], [1, 0], [5, 4], [2, 2], [4, 3], [4, 3]]

    flow_title = "River flow (m³/s, log)" if use_log else "River flow (m³/s)"
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    color_enc = alt.Color(
        "series:N",
        scale=alt.Scale(domain=color_domain, range=color_range),
        legend=alt.Legend(title=None, orient="top", columns=3, symbolOpacity=1, labelLimit=180),
    )
    layers: list[alt.Chart] = []
    if band_rows:
        layers.append(
            alt.Chart(alt.Data(values=band_rows))
            .mark_area(opacity=0.22, clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=10)),
                y=alt.Y("p10:Q", title=flow_title, scale=y_scale),
                y2="p90:Q",
                color=color_enc,
            )
        )
    if thresh_rows:
        layers.append(
            alt.Chart(alt.Data(values=thresh_rows))
            .mark_line(strokeWidth=1.5, interpolate="step-after", clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=10)),
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=dash_domain, range=dash_range), legend=None),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("series:N", title="Threshold"),
                    alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
                ],
            )
        )
    if line_rows:
        layers.append(
            alt.Chart(alt.Data(values=line_rows))
            .mark_line(strokeWidth=2.1, clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=10)),
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=dash_domain, range=dash_range), legend=None),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
                ],
            )
        )
    if len(fcst_dates) >= nwp_days:
        layers.append(
            alt.Chart(alt.Data(values=[{"d": str(fcst_dates[nwp_days - 1])}]))
            .mark_rule(color="#F59E0B", strokeDash=[3, 3], strokeWidth=1.3)
            .encode(x=alt.X("d:T"), tooltip=[alt.Tooltip("d:T", title="Day 14 (Weather | ESP)")])
        )
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    chart = (layers[0] if len(layers) == 1 else alt.layer(*layers)).properties(width="container", height=330)
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Quarterly historical replay using Regional LSTM 200. Days 1 to 14 use observed weather as a "
        "forecast proxy; days 15 to 90 roll autoregressively over 11 historical French climate years "
        "(2011 to 2021) compared against actual river flow and 2012 to 2019 seasonal climatology."
    )


@st.cache_data(show_spinner=False)
def _load_seasonal_90d_eval_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "seasonal_90d_eval.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_seasonal_90d_eval() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "seasonal_90d_eval.json"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_seasonal_90d_eval_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_hydro_diagnostics_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "hydro_diagnostics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_hydro_diagnostics() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "hydro_diagnostics.json"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_hydro_diagnostics_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_live_verification_cached(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = BENCHMARK_DIR / "results" / "live_verification_ledger.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def load_live_verification_ledger() -> dict[str, Any] | None:
    path = BENCHMARK_DIR / "results" / "live_verification_ledger.json.gz"
    if not path.is_file():
        return None
    st_info = path.stat()
    try:
        return _load_live_verification_cached(st_info.st_mtime_ns, st_info.st_size)
    except (OSError, ValueError):
        return None


def _compute_neural_physical_agreement(
    live_payload: dict[str, Any],
    bench_stations: list[dict[str, Any]],
    lead_day: int,
    threshold_mode: str,
) -> dict[str, Any]:
    """Compare Regional LSTM (neural) vs GR6J assim. (physical) alert levels on 30 basins."""
    idx = max(0, min(int(lead_day) - 1, 13))
    fcst_dates = live_payload.get("forecast_dates") or []
    td = str(fcst_dates[idx]) if idx < len(fcst_dates) else None
    rank = {lvl: i for i, lvl in enumerate(DROUGHT_LEVEL_ORDER[:-1])}  # exclude No data
    stations_map = live_payload.get("stations") or {}

    exact = close = divergent = 0
    per_station: dict[str, dict[str, Any]] = {}
    for s in bench_stations:
        sid = str(s["station_id"])
        fcs = (stations_map.get(sid) or {}).get("forecasts") or {}
        lstm_l = (fcs.get("regional_lstm") or {}).get("p50") or []
        gr6j_a = (fcs.get("gr6j_assimilated") or {}).get("p50") or []
        gr6j_o = (fcs.get("gr6j_cemaneige") or {}).get("p50") or []
        v_lstm = lstm_l[idx] if idx < len(lstm_l) else None
        v_gr6j = gr6j_a[idx] if idx < len(gr6j_a) else None
        v_open = gr6j_o[idx] if idx < len(gr6j_o) else None
        lvl_lstm = classify_drought_level(v_lstm, s, target_date=td, threshold_mode=threshold_mode)
        lvl_gr6j = classify_drought_level(v_gr6j, s, target_date=td, threshold_mode=threshold_mode)
        lvl_open = classify_drought_level(v_open, s, target_date=td, threshold_mode=threshold_mode)
        status = "n/a"
        if lvl_lstm in rank and lvl_gr6j in rank:
            diff = abs(rank[lvl_lstm] - rank[lvl_gr6j])
            if diff == 0:
                status = "Full agreement"
                exact += 1
            elif diff == 1:
                status = "1 level apart"
                close += 1
            else:
                status = "Divergence"
                divergent += 1
        per_station[sid] = {
            "lstm_flow": v_lstm,
            "lstm_level": lvl_lstm,
            "gr6j_assim_flow": v_gr6j,
            "gr6j_assim_level": lvl_gr6j,
            "gr6j_open_flow": v_open,
            "gr6j_open_level": lvl_open,
            "status": status,
        }
    return {
        "target_date": td,
        "lead_day": idx + 1,
        "exact": exact,
        "close": close,
        "divergent": divergent,
        "total": exact + close + divergent,
        "per_station": per_station,
    }


def _render_station_fdc(selected_id: str, diag: dict[str, Any]) -> None:
    fdc = (diag.get("fdc_by_station") or {}).get(selected_id)
    pcts = diag.get("exceedance_pcts") or []
    if not fdc or not pcts:
        return
    st.subheader("Flow Duration Curve (2022 to 2025, archived NWP)", anchor=False)
    st.caption(
        "Compares full flow regime exceedance probabilities on log scale: high flows on the left, "
        "drought low flow tail on the right (Q25 at 75% exceedance, Q05 at 95%)."
    )
    series_defs = [
        ("obs", "Observed", "#22D3EE", [1, 0], True),
        ("regional_lstm_200", "Regional LSTM 200", "#10B981", [1, 0], True),
        ("ensemble_3fam_global", "Quantile Ensemble", "#A855F7", [1, 0], True),
        ("gr6j_assimilated", "GR6J assim.", "#F59E0B", [5, 3], True),
        ("gr6j_cemaneige", "GR6J CemaNeige", "#E2E8F0", [4, 3], False),
        ("timestral_28m_seq_more_win_no_noise", "Timestral Seq", "#3B82F6", [1, 0], False),
        ("regional_lstm", "Regional LSTM 30", "#EC4899", [2, 2], False),
        ("hybrid_gr6j_residual", "Hybrid GR6J", "#F97316", [6, 2], False),
    ]
    available_defs = [item for item in series_defs if fdc.get(item[0])]
    if not available_defs:
        return

    cols = st.columns(4)
    active_defs = []
    for idx, item in enumerate(available_defs):
        key, label, _, _, default_on = item
        with cols[idx % 4]:
            if st.checkbox(label, value=default_on, key=f"fdc_show_{key}"):
                active_defs.append(item)

    if not active_defs:
        st.info("Select at least one curve above to display the Flow Duration Curve.")
        return

    rows: list[dict[str, Any]] = []
    for key, label, _, _, _ in active_defs:
        vals = fdc.get(key) or []
        for p, v in zip(pcts, vals):
            if v is not None and float(v) > 0:
                rows.append({"exceedance": int(p), "flow": max(float(v), 1e-3), "series": label})
    if not rows:
        return
    domain = [lbl for _, lbl, _, _, _ in active_defs]
    colors = [col for _, _, col, _, _ in active_defs]
    dashes = [dsh for _, _, _, dsh, _ in active_defs]
    chart = (
        alt.Chart(alt.Data(values=rows))
        .mark_line(point=alt.OverlayMarkDef(size=22), strokeWidth=2.1)
        .encode(
            x=alt.X("exceedance:Q", title="Exceedance probability (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("flow:Q", title="River flow (m³/s, log)", scale=alt.Scale(type="log", zero=False)),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(title=None, orient="top", columns=4),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=domain, range=dashes),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("exceedance:Q", title="Exceedance (%)"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".3f"),
            ],
        )
    )
    refs = (
        alt.Chart(alt.Data(values=[{"x": 75, "label": "Q25"}, {"x": 95, "label": "Q05"}]))
        .mark_rule(color="#F59E0B", strokeDash=[3, 3], strokeWidth=1.2)
        .encode(x="x:Q", tooltip=[alt.Tooltip("label:N", title="Threshold")])
    )
    st.altair_chart((chart + refs).properties(width="container", height=270), width="stretch")


def _render_reliability_and_bss_section(diag: dict[str, Any]) -> None:
    rel = diag.get("reliability") or {}
    b30 = (rel.get("bench30_nwp") or {}).get("crise_q05") or {}
    p40 = (rel.get("pub40_obs") or {}).get("crise_q05") or {}
    if not b30:
        return
    st.subheader("Drought probability reliability and Brier Skill Score (BSS)", anchor=False)
    st.caption(
        "Evaluates whether forecasted Crise (Q05) probabilities match observed drought frequencies "
        "on Regional LSTM 200 (2022 to 2025). BSS above 0 beats climatology; 1.0 is perfect."
    )
    c1, c2, c3 = st.columns(3)
    for col, lead in zip((c1, c2, c3), ("+1d", "+7d", "+14d")):
        s30 = b30.get(lead) or {}
        s40 = p40.get(lead) or {}
        bss = s30.get("bss")
        pub_txt = f"PUB 40: {s40['bss']:+.3f}" if s40.get("bss") is not None else "n/a"
        col.metric(f"Crise Q05 BSS ({lead})", f"{bss:+.3f}" if bss is not None else "n/a", pub_txt)

    bin_rows: list[dict[str, Any]] = []
    for lead in ("+1d", "+7d", "+14d"):
        for b in (b30.get(lead) or {}).get("bins") or []:
            if b.get("mean_pred") is not None and b.get("obs_freq") is not None and b.get("count", 0) >= 5:
                bin_rows.append(
                    {
                        "lead": lead,
                        "mean_pred": float(b["mean_pred"]),
                        "obs_freq": float(b["obs_freq"]),
                        "count": int(b["count"]),
                    }
                )
    if bin_rows:
        diag_line = (
            alt.Chart(alt.Data(values=[{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]))
            .mark_line(color="#64748B", strokeDash=[4, 4], strokeWidth=1.4)
            .encode(x="x:Q", y="y:Q")
        )
        pts = (
            alt.Chart(alt.Data(values=bin_rows))
            .mark_line(point=alt.OverlayMarkDef(size=48), strokeWidth=2.0)
            .encode(
                x=alt.X("mean_pred:Q", title="Forecast probability (Crise Q05)", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("obs_freq:Q", title="Observed frequency", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "lead:N",
                    scale=alt.Scale(domain=["+1d", "+7d", "+14d"], range=["#22D3EE", "#10B981", "#F59E0B"]),
                    legend=alt.Legend(title=None, orient="top", columns=3),
                ),
                tooltip=[
                    alt.Tooltip("lead:N", title="Lead"),
                    alt.Tooltip("mean_pred:Q", title="Mean forecast prob", format=".2f"),
                    alt.Tooltip("obs_freq:Q", title="Observed freq", format=".2f"),
                    alt.Tooltip("count:Q", title="Samples"),
                ],
            )
        )
        st.altair_chart((diag_line + pts).properties(width="container", height=270), width="stretch")


def _render_climate_stress_and_kge_sqrt_section(diag: dict[str, Any]) -> None:
    ks = diag.get("kge_sqrt_by_model") or {}
    st_test = diag.get("climate_stress_test") or {}
    if not ks and not st_test:
        return
    st.subheader("KGE(sqrt(Q)) and climate contrast stress test", anchor=False)
    st.caption(
        "Reports balanced KGE(sqrt(Q)) (standard airGR calibration objective) across 2022 to 2025 "
        "archived NWP, plus a differential climate contrast test comparing the historic Summer 2022 "
        "drought against the wet 2024 year."
    )
    rows = []
    for m_key in (
        "regional_lstm_200",
        "ensemble_3fam_global",
        "regional_lstm",
        "timestral_28m_seq_more_win_no_noise",
        "hybrid_gr6j_residual",
        "gr6j_assimilated",
        "gr6j_cemaneige",
    ):
        if m_key not in ks:
            continue
        d22 = (st_test.get("drought_2022") or {}).get(m_key) or {}
        w24 = (st_test.get("wet_2024") or {}).get(m_key) or {}
        rows.append(
            {
                "Model": MODEL_LABELS.get(m_key, m_key),
                "KGE(sqrt) 2022 to 2025": round(float(ks[m_key]), 3) if ks[m_key] is not None else None,
                "2022 Drought KGE": round(float(d22["kge"]), 3) if d22.get("kge") is not None else None,
                "2022 Drought KGE(sqrt)": round(float(d22["kge_sqrt"]), 3) if d22.get("kge_sqrt") is not None else None,
                "2024 Wet KGE": round(float(w24["kge"]), 3) if w24.get("kge") is not None else None,
                "2024 Wet KGE(sqrt)": round(float(w24["kge_sqrt"]), 3) if w24.get("kge_sqrt") is not None else None,
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Note: archived daily hydrographs for ensemble and GR6J cover 2024 to 2025 only, so "
        "Summer 2022 drought cells are shown for Regional LSTM 200 where 2022 to 2025 forecasts were saved."
    )


def _render_scientific_references_card() -> None:
    with st.container(border=True):
        st.markdown("**Scientific references and reproducibility**")
        st.markdown(
            "* **CAMELS-FR dataset:** Delaigue, O., Guimarães, G. M., Brigode, P., Génot, B., "
            "Perrin, C., Soubeyroux, J. M., Janet, B., Addor, N., and Andréassian, V. (2025). "
            "*Earth System Science Data*, 17, 1461 to 1485.\n"
            "* **PREMHYCE operational platform:** Tilmant, F., Bourgin, F., François, D., Le Lay, M., "
            "Perrin, C., Rousset, F., Vergnes, J. P., Willemet, J. M., Magand, C., and Morel, M. (2023). "
            "*Sciences Eaux & Territoires*, 42, 17 to 21.\n"
            "* **Low and high flow spell transitions (Lyne Hollick baseflow):** Guimarães, G. M., "
            "Ramos, M. H., and Pechlivanidis, I. (2026). *Hydrology and Earth System Sciences*, 30, 4245 to 4269.\n"
            "* **Ensemble streamflow assimilation and post processing:** Thirel, G. et al. (2010), "
            "*HESS*, 14, 1623 to 1637; Bourgin, F., Ramos, M. H., Thirel, G., and Andréassian, V. (2014), "
            "*Journal of Hydrology*, 519, 2775 to 2784.\n"
            "* **License separation:** `model/hydro/` (Regional LSTM, snow/PET features, Lyne Hollick filter) "
            "is 100% MIT clean with zero imports of GPL 2 `airGR` / `benchmark.gr6j_cemaneige`."
        )
        d1, d2, d3 = st.columns(3)
        for col, fname, label in (
            (d1, "summary.json", "Download summary.json"),
            (d2, "zero_shot_pub_eval.json", "Download PUB 40 JSON"),
            (d3, "hydro_diagnostics.json", "Download diagnostics JSON"),
        ):
            fpath = BENCHMARK_DIR / "results" / fname
            if fpath.is_file():
                col.download_button(
                    label,
                    data=fpath.read_bytes(),
                    file_name=fname,
                    mime="application/json",
                    width="stretch",
                    key=f"dl_ref_{fname}",
                )


def _render_live_verification_card(ledger: dict[str, Any]) -> None:
    st.subheader("Live operational verification ledger", anchor=False)
    tracking_since = ledger.get("tracking_since") or "today"
    n_tracked = int(ledger.get("stations_tracked") or 654)
    vsum = ledger.get("verified_summary") or {}
    any_scored = any((vsum.get(k) or {}).get("n_verified_pairs", 0) > 0 for k in ("+1d", "+7d", "+14d"))
    with st.container(border=True):
        if any_scored:
            rows = []
            for lead in ("+1d", "+7d", "+14d"):
                s = vsum.get(lead) or {}
                rows.append(
                    {
                        "Lead": lead,
                        "Days scored": s.get("n_days_scored", 0),
                        "Verified pairs": s.get("n_verified_pairs", 0),
                        "Live MAE (m³/s)": s.get("mae_m3s"),
                        "Median abs err": s.get("median_abs_err_m3s"),
                        "Crise hit rate": f"{s['crise_hit_rate'] * 100:.0f}%"
                        if s.get("crise_hit_rate") is not None
                        else "n/a",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                f"Automatically updated daily at 06:15 UTC against arrived Hub'Eau QmnJ gauges "
                f"(rolling 45 day window, {n_tracked} stations tracked since {tracking_since})."
            )
        else:
            st.markdown(
                f"**Tracking {n_tracked} live stations since {tracking_since}.**  \n"
                "Each daily 06:15 UTC run logs `+1d`, `+7d`, and `+14d` forecasts in "
                "`live_verification_ledger.json.gz`. As real Hub'Eau QmnJ observations arrive "
                "starting tomorrow, live operational MAE and drought hit rates will populate here automatically."
            )


def _render_seasonal_90d_section(eval_data: dict[str, Any]) -> None:
    ov = eval_data.get("overall") or {}
    by_lead = eval_data.get("by_lead_bucket") or {}
    n_st = int(eval_data.get("n_stations", 30))
    n_iss = int(eval_data.get("n_issue_dates", 12))

    st.subheader(
        f"90 day seasonal ESP skill vs climatology ({n_st} basins, {n_iss} quarterly issues)",
        anchor=False,
    )
    st.caption(
        "Evaluates autoregressive Regional LSTM 200 rolled out to 90 days across 11 historical "
        "climate years (2011 to 2021) after a 14 day weather forecast, compared with 2012 to 2019 "
        "day of year climatology."
    )
    k1, k2, k3, k4 = st.columns(4)
    ek, ck = ov.get("esp_kge_median"), ov.get("clim_kge_median")
    em, cm = ov.get("esp_mae_median"), ov.get("clim_mae_median")
    crpss = ov.get("crpss_vs_clim")
    cov = ov.get("esp_coverage_80_median")
    k1.metric(
        "90 day ESP KGE",
        f"{ek:.3f}" if ek is not None else "n/a",
        f"{ek - ck:+.3f} vs climatology" if (ek is not None and ck is not None) else None,
    )
    k2.metric(
        "CRPSS vs climatology",
        f"{crpss:+.3f}" if crpss is not None else "n/a",
        "Beats climatology",
    )
    k3.metric(
        "90 day MAE (m³/s)",
        f"{em:.3f}" if em is not None else "n/a",
        f"{em - cm:+.3f} vs climatology" if (em is not None and cm is not None) else None,
        delta_color="inverse",
    )
    k4.metric(
        "Raw ESP 80% coverage",
        f"{cov * 100:.1f}%" if cov is not None else "n/a",
        "Target 80%",
        delta_color="off",
    )
    rows = []
    for label in ("1 to 14d", "15 to 30d", "31 to 60d", "61 to 90d"):
        s = by_lead.get(label)
        if not s:
            continue
        rows.append(
            {
                "Lead window": label,
                "ESP KGE": s.get("esp_kge"),
                "Clim KGE": s.get("clim_kge"),
                "ESP MAE": s.get("esp_mae"),
                "Clim MAE": s.get("clim_mae"),
                "ESP CRPS": s.get("esp_crps"),
                "Clim CRPS": s.get("clim_crps"),
                "CRPSS": s.get("crpss"),
                "Cov 80%": f"{s['esp_coverage_80'] * 100:.1f}%"
                if s.get("esp_coverage_80") is not None
                else "n/a",
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Caveat: raw 11 year weather scenarios capture climate variability without autoregressive "
        "model error variance, so the 80% interval is underdispersive beyond day 14 (57% to 63%). "
        "Operational PREMHYCE applies statistical post processing to widen seasonal spreads."
    )


def _render_zero_shot_pub_section(pub_eval: dict[str, Any]) -> None:
    n_pub = int(pub_eval.get("n_pub_stations", 0))
    ov = pub_eval.get("overall_median_observed") or {}
    m200 = ov.get("regional_lstm_200") or {}
    m30 = ov.get("regional_lstm_30") or {}

    b200_vals = [
        float(r["bias_ratio"])
        for r in (pub_eval.get("per_station_regional_lstm_200") or [])
        if r.get("bias_ratio") is not None and math.isfinite(float(r["bias_ratio"]))
    ]
    b30_vals = [
        float(r["bias_ratio"])
        for r in (pub_eval.get("per_station_regional_lstm_30") or [])
        if r.get("bias_ratio") is not None and math.isfinite(float(r["bias_ratio"]))
    ]
    bias200 = float(np.median(b200_vals)) if b200_vals else None
    bias30 = float(np.median(b30_vals)) if b30_vals else None

    st.subheader(
        f"Zero shot validation on {n_pub} unseen basins (PUB, 2022 to 2025)",
        anchor=False,
    )
    st.caption(
        "Out of sample spatial test on stations outside the 200 training basins using "
        "deterministic global weights (no per station calibration) and exact coordinate "
        "observed archive weather."
    )

    def _fmt_delta(a: float | None, b: float | None, suffix: str = "") -> str | None:
        if a is None or b is None:
            return None
        return f"{a - b:+.3f}{suffix} vs LSTM 30"

    c1, c2, c3, c4 = st.columns(4)
    kge200, kge30 = m200.get("kge"), m30.get("kge")
    lkge200, lkge30 = m200.get("low_kge"), m30.get("low_kge")
    cov200, cov30 = m200.get("coverage_80"), m30.get("coverage_80")
    c1.metric(
        "Unseen KGE",
        f"{kge200:.3f}" if kge200 is not None else "n/a",
        _fmt_delta(kge200, kge30),
    )
    c2.metric(
        "Unseen low flow KGE",
        f"{lkge200:.3f}" if lkge200 is not None else "n/a",
        _fmt_delta(lkge200, lkge30),
    )
    c3.metric(
        "80% interval coverage",
        f"{cov200 * 100:.1f}%" if cov200 is not None else "n/a",
        f"{(cov200 - cov30) * 100:+.1f} pp vs LSTM 30"
        if (cov200 is not None and cov30 is not None)
        else None,
    )
    c4.metric(
        "Median flow bias",
        f"{bias200:.3f}" if bias200 is not None else "n/a",
        _fmt_delta(bias200, bias30),
    )

    st.markdown("**Performance by regime and basin area**")
    breakdown = pub_eval.get("breakdown_regional_lstm_200") or {}
    rows: list[dict[str, Any]] = []
    for reg, stats in (breakdown.get("by_regime") or {}).items():
        rows.append(
            {
                "Group": REGIME_LABELS.get(reg, reg),
                "n": stats.get("n"),
                "KGE": round(float(stats["kge"]), 3) if stats.get("kge") is not None else None,
                "Low KGE": round(float(stats["low_kge"]), 3) if stats.get("low_kge") is not None else None,
                "log NSE": round(float(stats["log_nse"]), 3) if stats.get("log_nse") is not None else None,
                "Cov 80%": f"{stats['coverage_80'] * 100:.1f}%"
                if stats.get("coverage_80") is not None
                else "n/a",
            }
        )
    area_labels = {
        "<50 km2": "Small (<50 km²)",
        "50-500 km2": "Medium (50 to 500 km²)",
        "500-2000 km2": "Large (500 to 2,000 km²)",
        ">2000 km2": "Major (>2,000 km²)",
    }
    for bucket in ("<50 km2", "50-500 km2", "500-2000 km2", ">2000 km2"):
        stats = (breakdown.get("by_area_bucket") or {}).get(bucket)
        if not stats:
            continue
        rows.append(
            {
                "Group": area_labels.get(bucket, bucket),
                "n": stats.get("n"),
                "KGE": round(float(stats["kge"]), 3) if stats.get("kge") is not None else None,
                "Low KGE": round(float(stats["low_kge"]), 3) if stats.get("low_kge") is not None else None,
                "log NSE": round(float(stats["log_nse"]), 3) if stats.get("log_nse") is not None else None,
                "Cov 80%": f"{stats['coverage_80'] * 100:.1f}%"
                if stats.get("coverage_80") is not None
                else "n/a",
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("**Summer 2022 & 2023 Crise (Q05) hit rates (Jun to Oct)**")
    drought_audit = (
        (pub_eval.get("drought_hit_rate_audit") or {})
        .get("pub_unseen_observed", {})
        .get("summer_2022_2023", {})
        .get("crise_q05", {})
    )
    drows: list[dict[str, Any]] = []
    for lead in ("+1d", "+7d", "+14d"):
        m = drought_audit.get(lead)
        if not m:
            continue
        drows.append(
            {
                "Lead": lead,
                "Events": m.get("n_events"),
                "TP / FP / FN": f"{m.get('tp', 0)} / {m.get('fp', 0)} / {m.get('fn', 0)}",
                "Precision": round(float(m["precision"]), 3) if m.get("precision") is not None else None,
                "Recall": round(float(m["recall"]), 3) if m.get("recall") is not None else None,
                "CSI": round(float(m["csi"]), 3) if m.get("csi") is not None else None,
            }
        )
    if drows:
        st.dataframe(pd.DataFrame(drows), hide_index=True, width="stretch")

    st.caption(
        "Caveats: this spatial test uses exact coordinate observed archive weather rather than "
        "archived NWP. All large mainstems above 5,000 km² were included in training and no active "
        "unseen Mediterranean stations remained after filtering. Small headwaters under 50 km², "
        "alpine snow basins, and a few karst rivers remain the hardest zero shot cases."
    )


def _build_live_drought_snapshot(
    live_payload: dict[str, Any],
    lead_day: int,
    model_key: str,
    live_90d_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Extract per station live forecast flow and latest observed metadata for one lead day."""
    idx = max(0, int(lead_day) - 1)
    shared_fcst_dates = live_payload.get("forecast_dates") or []
    stations_map = live_payload.get("stations") or {}
    use_90d = (
        model_key == "regional_lstm"
        and live_90d_payload is not None
        and idx >= 14
    )
    dates_90d = (live_90d_payload or {}).get("forecast_dates") or []
    stations_90d = (live_90d_payload or {}).get("stations") or {}

    snap: dict[str, dict[str, Any]] = {}
    target_date: str | None = None
    for sid, entry in stations_map.items():
        vig = entry.get("vigieau") or {}
        if use_90d:
            rec90 = stations_90d.get(str(sid)) or {}
            p50_list = rec90.get("p50") or []
            p10_list = rec90.get("p10") or []
            p90_list = rec90.get("p90") or []
            if idx >= len(dates_90d) or idx >= len(p50_list):
                continue
            td = str(dates_90d[idx])
        else:
            fcst_dates = entry.get("forecast_dates") or shared_fcst_dates
            if idx >= len(fcst_dates):
                continue
            td = str(fcst_dates[idx])
            model_data = (entry.get("forecasts") or {}).get(model_key) or {}
            p50_list = model_data.get("p50") or []
            p10_list = model_data.get("p10") or []
            p90_list = model_data.get("p90") or []
        if target_date is None:
            target_date = td
        flow_val = p50_list[idx] if idx < len(p50_list) else None
        p10_val = p10_list[idx] if idx < len(p10_list) else None
        p90_val = p90_list[idx] if idx < len(p90_list) else None
        snap_entry: dict[str, Any] = {
            "flow": float(flow_val) if flow_val is not None else None,
            "p10": float(p10_val) if p10_val is not None else None,
            "p90": float(p90_val) if p90_val is not None else None,
            "observed": None,
            "last_observed_flow": entry.get("last_observed_flow_m3s"),
            "last_observed_date": entry.get("last_observed_date"),
            "target_date": td,
            "is_live": True,
            "vigieau_level": vig.get("level"),
            "vigieau_zone": vig.get("zone"),
        }
        if use_90d:
            esp_idx = idx - 14
            ps = rec90.get("probs_seasonal") or []
            pa = rec90.get("probs_annual") or []
            if 0 <= esp_idx < len(ps):
                snap_entry["emp_probs_seasonal"] = ps[esp_idx]
            if 0 <= esp_idx < len(pa):
                snap_entry["emp_probs_annual"] = pa[esp_idx]
        snap[str(sid)] = snap_entry
    return snap, target_date


def _render_live_station_hydrograph_90d(
    selected_id: str,
    live_payload: dict[str, Any],
    live_90d_payload: dict[str, Any],
    station_meta: dict[str, Any] | None = None,
) -> None:
    """Render 30d Hub'Eau observations, days 1 to 14 NWP, and days 15 to 90 seasonal ESP."""
    entry = (live_payload.get("stations") or {}).get(selected_id) or {}
    rec90 = (live_90d_payload.get("stations") or {}).get(selected_id) or {}
    fcst_dates = live_90d_payload.get("forecast_dates") or []
    p10s = rec90.get("p10") or []
    p50s = rec90.get("p50") or []
    p90s = rec90.get("p90") or []
    if not fcst_dates or not p50s:
        st.info("No 90 day seasonal ESP data is available for this station yet.")
        return

    issued_at = str(live_90d_payload.get("issued_at") or live_payload.get("issued_at") or "")
    nwp_days = int(live_90d_payload.get("nwp_days", 14))
    w_src = str(live_90d_payload.get("weather_source", "esp_11yr"))
    n_mem = int(live_90d_payload.get("ensemble_members", 11))
    is_seas5 = w_src == "ecmwf_seas5"

    c1, c2, c3, c4, c_scale = st.columns([0.95, 1.05, 1.1, 1.25, 1.0])
    show_obs = c1.checkbox("Observed (30d)", value=True, key="live90_show_obs")
    show_band = c2.checkbox("p10 to p90", value=True, key="live90_show_band")
    show_thresh = c3.checkbox("Q05 / Q25", value=True, key="live90_show_thresh")
    show_bf = c4.checkbox("Baseflow (LH)", value=False, key="live90_show_bf")
    y_scale_label = (
        c_scale.segmented_control(
            "Y scale",
            ["Linear", "Log"],
            default="Linear",
            label_visibility="collapsed",
            key="live90_hydrograph_yscale",
        )
        or "Linear"
    )
    use_log = y_scale_label == "Log"

    def _safe(v: float) -> float:
        return max(float(v), 1e-3) if use_log else float(v)

    country = (station_meta or {}).get("country")
    obs_lbl = (
        "Observed (UK EA)"
        if country == "UK"
        else ("Observed (PEGELONLINE)" if country == "DE" else "Observed (Hub'Eau)")
    )
    nwp_lbl = "Days 1 to 14 (NWP)"
    esp_lbl = "Days 15 to 90 (SEAS5)" if is_seas5 else "Days 15 to 90 (ESP)"
    bf_lbl = "Baseflow (LH)"
    nwp_band_lbl = "NWP p10 to p90"
    esp_band_lbl = f"SEAS5 {n_mem}m band" if is_seas5 else "ESP band"
    q05_lbl = "Monthly Q05"
    q25_lbl = "Monthly Q25"

    line_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    if show_obs:
        raw_hist = entry.get("history")
        hist = (
            {"flow_m3s": raw_hist}
            if isinstance(raw_hist, list)
            else (raw_hist if isinstance(raw_hist, dict) else {})
        )
        h_dates = hist.get("dates") or live_payload.get("history_dates") or []
        h_flows = hist.get("flow_m3s") or []
        for d_str, val in zip(h_dates, h_flows):
            if val is not None and np.isfinite(val):
                line_rows.append({"date": str(d_str), "flow": _safe(float(val)), "series": obs_lbl})

    for i, d_str in enumerate(fcst_dates):
        if i >= len(p50s) or p50s[i] is None:
            continue
        is_nwp = i < nwp_days
        lbl = nwp_lbl if is_nwp else esp_lbl
        blbl = nwp_band_lbl if is_nwp else esp_band_lbl
        line_rows.append({"date": str(d_str), "flow": _safe(float(p50s[i])), "series": lbl})
        if show_band and i < len(p10s) and i < len(p90s) and p10s[i] is not None and p90s[i] is not None:
            band_rows.append(
                {
                    "date": str(d_str),
                    "p10": _safe(float(p10s[i])),
                    "p90": _safe(float(p90s[i])),
                    "series": blbl,
                }
            )
    # Connect day 14 to day 15 seamlessly on the ESP line
    if len(fcst_dates) > nwp_days and len(p50s) > nwp_days and p50s[nwp_days - 1] is not None:
        line_rows.append(
            {"date": str(fcst_dates[nwp_days - 1]), "flow": _safe(float(p50s[nwp_days - 1])), "series": esp_lbl}
        )

    thresh_rows: list[dict[str, Any]] = []
    monthly_q = (station_meta or {}).get("monthly_q") or {}
    if show_thresh and monthly_q:
        for d_str in fcst_dates:
            m_key = str(int(str(d_str).split("-")[1]))
            mv = monthly_q.get(m_key)
            if mv and len(mv) >= 4:
                thresh_rows.append({"date": str(d_str), "flow": _safe(float(mv[0])), "series": q05_lbl})
                thresh_rows.append({"date": str(d_str), "flow": _safe(float(mv[3])), "series": q25_lbl})

    if show_bf:
        bf_vals = lyne_hollick_baseflow(p50s)
        for d_str, bv in zip(fcst_dates, bf_vals):
            if math.isfinite(float(bv)):
                line_rows.append({"date": str(d_str), "flow": _safe(float(bv)), "series": bf_lbl})

    color_domain = [obs_lbl, nwp_lbl, esp_lbl, bf_lbl, q05_lbl, q25_lbl, nwp_band_lbl, esp_band_lbl]
    color_range = ["#22D3EE", "#A855F7", "#F59E0B", "#14B8A6", "#EF4444", "#94A3B8", "#A855F7", "#F59E0B"]
    dash_domain = [obs_lbl, nwp_lbl, esp_lbl, bf_lbl, q05_lbl, q25_lbl]
    dash_range = [[1, 0], [1, 0], [1, 0], [2, 2], [4, 3], [4, 3]]

    flow_title = "River flow (m³/s, log)" if use_log else "River flow (m³/s)"
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    color_enc = alt.Color(
        "series:N",
        scale=alt.Scale(domain=color_domain, range=color_range),
        legend=alt.Legend(title=None, orient="top", columns=3, symbolOpacity=1, labelLimit=180),
    )

    layers: list[alt.Chart] = []
    if band_rows:
        layers.append(
            alt.Chart(alt.Data(values=band_rows))
            .mark_area(opacity=0.22, clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=10)),
                y=alt.Y("p10:Q", title=flow_title, scale=y_scale),
                y2="p90:Q",
                color=color_enc,
            )
        )
    if thresh_rows:
        layers.append(
            alt.Chart(alt.Data(values=thresh_rows))
            .mark_line(strokeWidth=1.5, interpolate="step-after", clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=10)),
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=dash_domain, range=dash_range), legend=None),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("series:N", title="Threshold"),
                    alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
                ],
            )
        )
    if line_rows:
        layers.append(
            alt.Chart(alt.Data(values=line_rows))
            .mark_line(strokeWidth=2.1, clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=10)),
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=dash_domain, range=dash_range), legend=None),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
                ],
            )
        )
    if issued_at:
        layers.append(
            alt.Chart(alt.Data(values=[{"d": issued_at}]))
            .mark_rule(color="#94A3B8", strokeDash=[5, 4], strokeWidth=1.3)
            .encode(x=alt.X("d:T"), tooltip=[alt.Tooltip("d:T", title="Issued")])
        )
    if len(fcst_dates) >= nwp_days:
        divider_title = "Day 14 (NWP | SEAS5)" if is_seas5 else "Day 14 (NWP | ESP)"
        layers.append(
            alt.Chart(alt.Data(values=[{"d": str(fcst_dates[nwp_days - 1])}]))
            .mark_rule(color="#F59E0B", strokeDash=[3, 3], strokeWidth=1.3)
            .encode(x=alt.X("d:T"), tooltip=[alt.Tooltip("d:T", title=divider_title)])
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    chart = (layers[0] if len(layers) == 1 else alt.layer(*layers)).properties(width="container", height=330)
    st.altair_chart(chart, width="stretch")
    if is_seas5:
        st.caption(
            f"Issued on {issued_at}. Days 1 to {nwp_days} use OpenMeteo NWP weather; days {nwp_days + 1} to "
            f"{len(fcst_dates)} roll Regional LSTM 200 autoregressively over live ECMWF SEAS5 "
            f"({n_mem} dynamical seasonal ensemble members, with automatic 11 year ESP fallback)."
        )
    else:
        st.caption(
            f"Issued on {issued_at}. Days 1 to {nwp_days} use OpenMeteo NWP weather; days {nwp_days + 1} to "
            f"{len(fcst_dates)} roll Regional LSTM 200 autoregressively over 11 historical French climate "
            "years (2011 to 2021). Note that raw 11 year spread is underdispersive beyond day 14."
        )


def _render_live_station_hydrograph(
    selected_id: str,
    live_payload: dict[str, Any],
    station_meta: dict[str, Any] | None = None,
    live_90d_payload: dict[str, Any] | None = None,
) -> None:
    """Render the last 30 days of Hub'Eau observations and live 14 day or 90 day forecasts."""
    entry = (live_payload.get("stations") or {}).get(selected_id)
    if not entry:
        st.info("No live forecast data is available for this station yet.")
        return

    has_90d = (
        live_90d_payload is not None
        and selected_id in (live_90d_payload.get("stations") or {})
    )
    if has_90d:
        long_hz_label = (
            "90 day SEAS5"
            if str((live_90d_payload or {}).get("weather_source", "")) == "ecmwf_seas5"
            else "90 day seasonal"
        )
        default_hz = (
            long_hz_label
            if int(st.session_state.get("live_map_lead", 1)) > 14
            else "14 day NWP"
        )
        col_h, col_t = st.columns([2.0, 1.5])
        with col_h:
            st.subheader("Live hydrograph (Hub'Eau + meteo)", anchor=False)
        with col_t:
            hz_choice = (
                st.segmented_control(
                    "Horizon",
                    ["14 day NWP", long_hz_label],
                    default=default_hz,
                    label_visibility="collapsed",
                    key="live_hydro_horizon_toggle",
                )
                or default_hz
            )
        if hz_choice == long_hz_label and live_90d_payload is not None:
            _render_live_station_hydrograph_90d(
                selected_id, live_payload, live_90d_payload, station_meta=station_meta
            )
            p50_14 = ((entry.get("forecasts") or {}).get("regional_lstm") or {}).get("p50") or []
            p50_90 = ((live_90d_payload.get("stations") or {}).get(selected_id) or {}).get("p50") or []
            _render_vcn_strip(p50_14, p50_90, station_meta)
            return

    issued_at = str(live_payload.get("issued_at", ""))
    forecasts_map = entry.get("forecasts") or {}
    has_gr6j = any(k in forecasts_map for k in ("hybrid_gr6j_residual", "gr6j_cemaneige", "gr6j_assimilated"))
    if not has_90d:
        st.subheader("Live 14 day hydrograph (Hub'Eau + OpenMeteo)", anchor=False)
    if has_gr6j:
        st.caption(
            f"Issued on {issued_at}. Past 30 days from Hub'Eau Hydrometrie (daily QmnJ), "
            "next 14 days forced with today's OpenMeteo forecast. "
            "Benchmark station with all 4 daily CPU models."
        )
    else:
        st.caption(
            f"Issued on {issued_at}. Past 30 days from Hub'Eau Hydrometrie (daily QmnJ), "
            "next 14 days forced with today's OpenMeteo forecast. "
            "Spatial zero shot forecast via Regional LSTM (outside the 30 training basins)."
        )

    if has_gr6j:
        c1, c2, c3, c4, c5, c6, c_scale = st.columns([1.0, 1.15, 1.05, 1.15, 1.0, 1.15, 1.0])
        show_obs = c1.checkbox("Observed", value=True, key="live_show_observed")
        show_lstm = c2.checkbox("Regional LSTM", value=True, key="live_show_regional_lstm")
        show_hybrid = c3.checkbox("Hybrid GR6J", value=False, key="live_show_hybrid_gr6j_residual")
        show_gr6j = c4.checkbox("GR6J CemaNeige", value=True, key="live_show_gr6j_cemaneige")
        show_gr6j_assim = c5.checkbox("GR6J assim.", value=False, key="live_show_gr6j_assimilated")
        show_band = c6.checkbox("p10 to p90 band", value=True, key="live_show_band")
    else:
        c1, c2, c6, c_scale = st.columns([1.0, 1.2, 1.2, 1.0])
        show_obs = c1.checkbox("Observed", value=True, key="live_show_observed")
        show_lstm = c2.checkbox("Regional LSTM", value=True, key="live_show_regional_lstm")
        show_hybrid = False
        show_gr6j = False
        show_gr6j_assim = False
        show_band = c6.checkbox("p10 to p90 band", value=True, key="live_show_band")
    y_scale_label = (
        c_scale.segmented_control(
            "Y scale",
            ["Linear", "Log"],
            default="Linear",
            label_visibility="collapsed",
            key="live_hydrograph_yscale",
        )
        or "Linear"
    )
    use_log = y_scale_label == "Log"

    q20_val = (
        float(station_meta["q20_train"])
        if station_meta is not None and station_meta.get("q20_train") is not None
        else None
    )
    show_q20 = (
        st.checkbox(
            f"Q20 low flow threshold ({q20_val:.2f} m³/s, 2012 to 2019)",
            value=True,
            key="live_show_q20_threshold",
        )
        if q20_val is not None
        else False
    )

    selected_models: list[str] = []
    for key, flag in (
        ("regional_lstm", show_lstm),
        ("hybrid_gr6j_residual", show_hybrid),
        ("gr6j_cemaneige", show_gr6j),
        ("gr6j_assimilated", show_gr6j_assim),
    ):
        if flag and key in forecasts_map:
            selected_models.append(key)

    if not show_obs and not selected_models:
        st.info("Tick at least one curve above to display the live hydrograph.")
        return

    def _safe_flow(v: float) -> float:
        return max(float(v), 1e-3) if use_log else float(v)

    raw_hist = entry.get("history")
    hist = (
        {"flow_m3s": raw_hist}
        if isinstance(raw_hist, list)
        else (raw_hist if isinstance(raw_hist, dict) else {})
    )
    hist_dates = hist.get("dates") or live_payload.get("history_dates") or []
    hist_flows = hist.get("flow_m3s") or []
    hist_precip = hist.get("precip_mm") or []
    fcst_dates = entry.get("forecast_dates") or live_payload.get("forecast_dates") or []
    fcst_precip = entry.get("forecast_precip_mm") or []

    band_models = (
        [m for m in selected_models if m in ("regional_lstm", "hybrid_gr6j_residual")]
        if show_band
        else []
    )
    band_labels = [f"{MODEL_LABELS[m]} band" for m in band_models]

    country = (station_meta or {}).get("country")
    obs_label = (
        "Observed (UK EA)"
        if country == "UK"
        else ("Observed (PEGELONLINE)" if country == "DE" else "Observed (Hub'Eau)")
    )
    line_domain: list[str] = []
    line_colors: list[str] = []
    dash_patterns: list[list[int]] = []
    if show_obs:
        line_domain.append(obs_label)
        line_colors.append("#22D3EE")
        dash_patterns.append([1, 0])
    for m in selected_models:
        label = MODEL_LABELS[m]
        line_domain.append(label)
        line_colors.append(MODEL_COLORS[label])
        if m == "gr6j_cemaneige":
            dash_patterns.append([2, 3])
        elif m == "gr6j_assimilated":
            dash_patterns.append([8, 3])
        else:
            dash_patterns.append([1, 0] if m == "regional_lstm" else [6, 3])

    color_domain = list(line_domain)
    color_range = list(line_colors)
    for m, blabel in zip(band_models, band_labels):
        color_domain.append(blabel)
        color_range.append(MODEL_COLORS[MODEL_LABELS[m]])

    line_rows: list[dict[str, Any]] = []
    if show_obs:
        for d_str, val in zip(hist_dates, hist_flows):
            if val is not None and np.isfinite(val):
                line_rows.append({"date": str(d_str), "flow": _safe_flow(float(val)), "series": obs_label})

    band_values: list[dict[str, Any]] = []
    band_edge_rows: list[dict[str, Any]] = []
    for m in selected_models:
        md = forecasts_map.get(m) or {}
        p50s = md.get("p50") or []
        for d_str, val in zip(fcst_dates, p50s):
            if val is not None and np.isfinite(val):
                line_rows.append({"date": str(d_str), "flow": _safe_flow(float(val)), "series": MODEL_LABELS[m]})
    for m, blabel in zip(band_models, band_labels):
        md = forecasts_map.get(m) or {}
        p10s = md.get("p10") or []
        p90s = md.get("p90") or []
        for d_str, v10, v90 in zip(fcst_dates, p10s, p90s):
            if v10 is not None and v90 is not None and np.isfinite(v10) and np.isfinite(v90):
                s10 = _safe_flow(float(v10))
                s90 = _safe_flow(float(v90))
                band_values.append({"date": str(d_str), "p10": s10, "p90": s90, "series": blabel})
                band_edge_rows.append({"date": str(d_str), "flow": s10, "series": blabel, "edge": "p10"})
                band_edge_rows.append({"date": str(d_str), "flow": s90, "series": blabel, "edge": "p90"})

    if not line_rows and not band_values:
        st.info("No finite flow values are available for the selected live curves.")
        return

    flow_title = "River flow (m³/s, log)" if use_log else "River flow (m³/s)"
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    color_enc = alt.Color(
        "series:N",
        scale=alt.Scale(domain=color_domain, range=color_range),
        legend=alt.Legend(title=None, orient="top", columns=4, symbolOpacity=1, labelLimit=200),
    )
    band_opacity = 0.28 if len(band_models) == 1 else 0.18
    layers: list[alt.Chart] = []
    if band_values:
        layers.append(
            alt.Chart(alt.Data(values=band_values))
            .mark_area(opacity=band_opacity, clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=8)),
                y=alt.Y("p10:Q", title=flow_title, scale=y_scale),
                y2="p90:Q",
                color=color_enc,
            )
        )
        layers.append(
            alt.Chart(alt.Data(values=band_edge_rows))
            .mark_line(strokeWidth=1.0, opacity=0.75, strokeDash=[3, 2], clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=8)),
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=alt.Color("series:N", scale=alt.Scale(domain=color_domain, range=color_range), legend=None),
                detail="edge:N",
            )
        )
    if line_rows:
        layers.append(
            alt.Chart(alt.Data(values=line_rows))
            .mark_line(point=alt.OverlayMarkDef(size=24), strokeWidth=2.3, clip=True)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount=8)),
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=line_domain, range=dash_patterns), legend=None),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
                ],
            )
        )
    if issued_at:
        layers.append(
            alt.Chart(alt.Data(values=[{"issued": issued_at}]))
            .mark_rule(color="#94A3B8", strokeDash=[5, 4], strokeWidth=1.4)
            .encode(
                x=alt.X("issued:T"),
                tooltip=[alt.Tooltip("issued:T", title="Forecast issue date")],
            )
        )
    if show_q20 and q20_val is not None:
        layers.append(
            alt.Chart(alt.Data(values=[{"q20": _safe_flow(float(q20_val))}]))
            .mark_rule(color="#EF4444", strokeDash=[4, 4], strokeWidth=1.6)
            .encode(
                y=alt.Y("q20:Q", title=flow_title, scale=y_scale),
                tooltip=[alt.Tooltip("q20:Q", title="Q20 threshold (m³/s)", format=".2f")],
            )
        )

    chart = (layers[0] if len(layers) == 1 else alt.layer(*layers)).properties(width="container", height=320)
    st.altair_chart(chart, width="stretch")

    last_obs_date = entry.get("last_observed_date")
    last_obs_flow = entry.get("last_observed_flow_m3s")
    rain_sum = sum(float(x) for x in fcst_precip if x is not None and np.isfinite(x))
    meta_parts = []
    if last_obs_date and last_obs_flow is not None:
        meta_parts.append(f"Last Hub'Eau observation: **{float(last_obs_flow):.2f} m³/s** on {last_obs_date}")
    else:
        meta_parts.append("No recent Hub'Eau observation available")
    meta_parts.append(f"Forecast rain (next 14 days): **{rain_sum:.1f} mm**")
    vig = entry.get("vigieau")
    if isinstance(vig, dict) and vig.get("level"):
        zone_txt = f" ({vig['zone']})" if vig.get("zone") else ""
        meta_parts.append(f"Official VigiEau decree: **{vig['level']}**{zone_txt}")
    p50_14_v = (forecasts_map.get("regional_lstm") or {}).get("p50") or []
    p50_90_v = ((live_90d_payload or {}).get("stations") or {}).get(selected_id, {}).get("p50")
    if p50_14_v:
        _render_vcn_strip(p50_14_v, p50_90_v, station_meta)
    else:
        meta_parts.append("Official VigiEau: Aucun arrêté")
    if band_models:
        meta_parts.append("Shaded p10 to p90 bands: " + ", ".join(MODEL_LABELS[m] for m in band_models))
    st.caption(" · ".join(meta_parts))

    csv_rows: list[dict[str, Any]] = []
    for i, d_str in enumerate(hist_dates):
        csv_rows.append(
            {
                "date": d_str,
                "kind": "observed_history",
                "observed_m3s": hist_flows[i] if i < len(hist_flows) else None,
                "precip_mm": hist_precip[i] if i < len(hist_precip) else None,
            }
        )
    for i, d_str in enumerate(fcst_dates):
        row_out: dict[str, Any] = {
            "date": d_str,
            "kind": "live_forecast",
            "observed_m3s": None,
            "precip_mm": fcst_precip[i] if i < len(fcst_precip) else None,
        }
        for m in LIVE_FORECAST_MODELS:
            md = forecasts_map.get(m) or {}
            for q in ("p10", "p50", "p90"):
                vals = md.get(q) or []
                row_out[f"{m}_{q}"] = vals[i] if i < len(vals) else None
        csv_rows.append(row_out)
    st.download_button(
        "Download live forecast (CSV)",
        data=pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8"),
        file_name=f"chateau_{selected_id}_live_{issued_at}.csv",
        mime="text/csv",
        key=f"download_live_{selected_id}",
    )


def _kge_score(obs: np.ndarray, sim: np.ndarray) -> float | None:
    mask = np.isfinite(obs) & np.isfinite(sim)
    if mask.sum() < 2:
        return None
    o = obs[mask]
    s = sim[mask]
    o_std = float(np.std(o))
    s_std = float(np.std(s))
    o_mean = float(np.mean(o))
    if o_std == 0.0 or s_std == 0.0 or o_mean == 0.0:
        return None
    r = float(np.corrcoef(o, s)[0, 1])
    if not np.isfinite(r):
        return None
    alpha = s_std / o_std
    beta = float(np.mean(s)) / o_mean
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


@st.cache_data(show_spinner=False)
def compute_lead_day_skill(hydro_df: pd.DataFrame) -> pd.DataFrame:
    """Compute median per station KGE and MAE across the 30 stations by lead day (1 to 14)."""
    work = hydro_df.copy()
    work["lead_day"] = (
        pd.to_datetime(work["target_date"]) - pd.to_datetime(work["issued_at"])
    ).dt.days
    rows: list[dict[str, Any]] = []
    for lead in range(1, 15):
        lead_df = work[work["lead_day"] == lead]
        if lead_df.empty:
            continue
        for model in MODEL_ORDER:
            col = f"{model}_p50"
            if col not in lead_df.columns:
                continue
            kges: list[float] = []
            maes: list[float] = []
            for _, grp in lead_df.groupby("station_id"):
                obs = grp["observed"].to_numpy(dtype=np.float64)
                sim = grp[col].to_numpy(dtype=np.float64)
                mask = np.isfinite(obs) & np.isfinite(sim)
                if mask.sum() == 0:
                    continue
                maes.append(float(np.mean(np.abs(sim[mask] - obs[mask]))))
                kge = _kge_score(obs, sim)
                if kge is not None and np.isfinite(kge):
                    kges.append(kge)
            rows.append(
                {
                    "lead_day": int(lead),
                    "model": model,
                    "label": MODEL_LABELS[model],
                    "median_kge": float(np.median(kges)) if kges else float("nan"),
                    "median_mae": float(np.median(maes)) if maes else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _render_model_tickboxes(
    key_prefix: str,
    *,
    default_models: set[str] | None = None,
) -> list[str]:
    """Render all model tick boxes in dynamic rows of 5 columns and return selected keys."""
    selected: list[str] = []
    per_row = 5
    for start in range(0, len(MODEL_ORDER), per_row):
        row_models = MODEL_ORDER[start : start + per_row]
        cols = st.columns(per_row)
        for col, model in zip(cols, row_models):
            default_val = True if default_models is None else (model in default_models)
            if col.checkbox(
                MODEL_LABELS[model],
                value=default_val,
                key=f"{key_prefix}_{model}",
            ):
                selected.append(model)
    return selected


def _render_lead_day_skill(hydro_df: pd.DataFrame) -> None:
    skill_df = compute_lead_day_skill(hydro_df)
    if skill_df.empty:
        return
    st.subheader("Forecast skill by lead day (Days 1 to 14, archived NWP)", anchor=False)
    metric_choice = (
        st.segmented_control(
            "Lead day metric",
            ["Median KGE (higher is better)", "Median MAE (lower is better)"],
            default="Median KGE (higher is better)",
            label_visibility="collapsed",
            key="benchmark_lead_metric",
        )
        or "Median KGE (higher is better)"
    )
    selected_models = _render_model_tickboxes("lead_show")
    if not selected_models:
        st.info("Tick at least one model above to display the lead day skill curve.")
        return

    use_kge = metric_choice.startswith("Median KGE")
    value_col = "median_kge" if use_kge else "median_mae"
    y_title = "Median KGE" if use_kge else "Median MAE (m³/s)"

    plot_df = skill_df[skill_df["model"].isin(selected_models)].dropna(subset=[value_col]).copy()
    if plot_df.empty:
        st.info("No finite skill metrics are available by lead day for the selected models.")
        return

    model_domain = [MODEL_LABELS[m] for m in selected_models]
    dash_ranges = [[2, 3] if m in DETERMINISTIC_MODELS else [6, 3] for m in selected_models]
    lead_brush = alt.selection_interval(encodings=["x"], name="lead_zoom")
    lead_data = alt.Data(
        values=[
            {
                "lead_day": int(r["lead_day"]),
                "model": str(r["label"]),
                "value": float(r[value_col]),
            }
            for _, r in plot_df.iterrows()
        ]
    )
    main_chart = (
        alt.Chart(lead_data)
        .mark_line(point=True, strokeWidth=2.3)
        .encode(
            x=alt.X(
                "lead_day:Q",
                title="Forecast lead day",
                scale=alt.Scale(domain=lead_brush),
                axis=alt.Axis(format="d"),
            ),
            y=alt.Y(
                "value:Q",
                title=y_title,
                scale=alt.Scale(zero=not use_kge),
            ),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=model_domain,
                    range=[MODEL_COLORS[label] for label in model_domain],
                ),
                legend=alt.Legend(title=None, orient="top", columns=4, symbolOpacity=1, labelLimit=200),
            ),
            strokeDash=alt.StrokeDash(
                "model:N",
                scale=alt.Scale(domain=model_domain, range=dash_ranges),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("lead_day:Q", title="Lead day", format="d"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("value:Q", title=y_title, format=".3f"),
            ],
        )
        .properties(width="container", height=280)
    )
    mini_chart = (
        alt.Chart(lead_data)
        .mark_line(strokeWidth=1.4, opacity=0.85)
        .encode(
            x=alt.X(
                "lead_day:Q",
                title="Drag to zoom lead days (double click to reset)",
                scale=alt.Scale(domain=[1, 14]),
                axis=alt.Axis(values=list(range(1, 15)), format="d"),
            ),
            y=alt.Y(
                "value:Q",
                title=None,
                scale=alt.Scale(zero=not use_kge),
                axis=alt.Axis(labels=False, ticks=False, grid=False),
            ),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=model_domain,
                    range=[MODEL_COLORS[label] for label in model_domain],
                ),
                legend=None,
            ),
            strokeDash=alt.StrokeDash(
                "model:N",
                scale=alt.Scale(domain=model_domain, range=dash_ranges),
                legend=None,
            ),
        )
        .add_params(lead_brush)
        .properties(width="container", height=55)
    )
    chart = alt.vconcat(main_chart, mini_chart, spacing=6).resolve_scale(y="independent")
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Median across 30 stations over the 2024-06-01 to 2025-11-30 archived NWP test windows. "
        "Drag across the mini lead strip below to zoom into specific lead days; double click it to reset."
    )


LEAD_DAY_RANGES: dict[str, tuple[int, int] | None] = {
    "All (days 1 to 14)": None,
    "Short (days 1 to 3)": (1, 3),
    "Medium (days 4 to 7)": (4, 7),
    "Extended (days 8 to 14)": (8, 14),
}

PROBABILISTIC_PRIORITY: tuple[str, ...] = (
    "ensemble_3fam_global",
    "regional_lstm",
    "timestral_28m_seq_more_win_no_noise",
    "hybrid_gr6j_residual",
    "timestral_28m_adapted",
    "timestral_28m_zs",
)

DETERMINISTIC_MODELS: tuple[str, ...] = (
    "gr6j_cemaneige",
    "gr6j_assimilated",
)


def _render_station_hydrograph(
    selected_id: str,
    hydro_df: pd.DataFrame,
    station_meta: dict[str, Any] | None = None,
    *,
    show_heading: bool = True,
) -> None:
    st_h = hydro_df[hydro_df["station_id"] == selected_id].copy()
    if st_h.empty:
        return
    if show_heading:
        st.subheader("Backtest hydrograph (archived NWP)", anchor=False)
    st.caption(
        "Each run predicts 14 days ahead from archived OpenMeteo NWP forecasts "
        "(re issued every 14 days). Past context fed at issue date: "
        "Regional LSTM 180 days, Timestral 28M 1,024 days, GR6J continuous state since 2011."
    )
    issue_dates = sorted(st_h["issued_at"].unique().tolist())
    all_label = "All 2024 to 2025 windows"
    window_options = [all_label] + issue_dates
    lead_options = list(LEAD_DAY_RANGES.keys())

    if st.session_state.get("benchmark_hydrograph_window") not in window_options:
        st.session_state["benchmark_hydrograph_window"] = all_label
    if st.session_state.get("benchmark_hydrograph_lead") not in lead_options:
        st.session_state["benchmark_hydrograph_lead"] = lead_options[0]

    col_window, col_lead, col_scale = st.columns([1.2, 1.2, 0.8])
    chosen_window = (
        col_window.selectbox(
            "Forecast window",
            options=window_options,
            key="benchmark_hydrograph_window",
        )
        or all_label
    )
    chosen_lead = (
        col_lead.selectbox(
            "Lead days",
            options=lead_options,
            key="benchmark_hydrograph_lead",
        )
        or lead_options[0]
    )
    y_scale_label = (
        col_scale.segmented_control(
            "Y scale",
            ["Linear", "Log"],
            default="Linear",
            key="benchmark_hydrograph_yscale",
        )
        or "Linear"
    )
    use_log = y_scale_label == "Log"

    if chosen_window == all_label:
        st.caption(
            "Stitched view: every point is a 14 day forecast, with faint vertical dashed lines "
            "marking each 14 day re issue origin. Hover any point for its issue date and lead day, "
            "or pick a single date above."
        )

    r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
    show_obs = r1c1.checkbox("Observed", value=True, key="hydro_show_observed")
    show_ens = r1c2.checkbox("Quantile Ensemble", value=True, key="hydro_show_ensemble_3fam_global")
    show_lstm = r1c3.checkbox("Regional LSTM", value=False, key="hydro_show_regional_lstm")
    show_ts_seq = r1c4.checkbox("Timestral Seq", value=False, key="hydro_show_timestral_28m_seq_more_win_no_noise")
    show_hybrid = r1c5.checkbox("Hybrid GR6J", value=False, key="hydro_show_hybrid_gr6j_residual")

    r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
    show_ts_adp = r2c1.checkbox("Timestral adapt.", value=False, key="hydro_show_timestral_28m_adapted")
    show_ts_zs = r2c2.checkbox("Timestral ZS", value=False, key="hydro_show_timestral_28m_zs")
    show_gr6j = r2c3.checkbox("GR6J CemaNeige", value=True, key="hydro_show_gr6j_cemaneige")
    show_gr6j_assim = r2c4.checkbox("GR6J assim.", value=False, key="hydro_show_gr6j_assimilated")
    show_band = r2c5.checkbox("p10 to p90 band", value=True, key="hydro_show_band")

    q20_val = (
        float(station_meta["q20_train"])
        if station_meta is not None and station_meta.get("q20_train") is not None
        else None
    )
    show_q20 = (
        st.checkbox(
            f"Q20 low flow threshold ({q20_val:.2f} m³/s, 2012 to 2019)",
            value=True,
            key="hydro_show_q20_threshold",
        )
        if q20_val is not None
        else False
    )

    selected_models: list[str] = []
    for key, flag in (
        ("ensemble_3fam_global", show_ens),
        ("regional_lstm", show_lstm),
        ("timestral_28m_seq_more_win_no_noise", show_ts_seq),
        ("hybrid_gr6j_residual", show_hybrid),
        ("timestral_28m_adapted", show_ts_adp),
        ("timestral_28m_zs", show_ts_zs),
        ("gr6j_cemaneige", show_gr6j),
        ("gr6j_assimilated", show_gr6j_assim),
    ):
        if flag:
            selected_models.append(key)

    if not show_obs and not selected_models:
        if show_band:
            st.info(
                "Tick at least one probabilistic model (Quantile Ensemble, Regional LSTM, "
                "Timestral Seq, Hybrid GR6J, Timestral adapt., or Timestral ZS) to display "
                "the p10 to p90 band."
            )
        else:
            st.info("Tick at least one curve above to display the hydrograph.")
        return

    view_df = st_h if chosen_window == all_label else st_h[st_h["issued_at"] == chosen_window].copy()
    lead_range = LEAD_DAY_RANGES.get(chosen_lead)
    if lead_range is not None:
        lo_day, hi_day = lead_range
        lead_days = (pd.to_datetime(view_df["target_date"]) - pd.to_datetime(view_df["issued_at"])).dt.days
        view_df = view_df[(lead_days >= lo_day) & (lead_days <= hi_day)].copy()
    view_df = view_df.sort_values("target_date")

    if view_df.empty:
        st.info("No forecast values match this station, window, and lead day filter.")
        return

    obs_label = "Observed"
    band_models = (
        [m for m in selected_models if m in PROBABILISTIC_PRIORITY]
        if show_band
        else []
    )
    band_labels = [f"{MODEL_LABELS[m]} band" for m in band_models]

    line_domain: list[str] = []
    line_colors: list[str] = []
    dash_patterns: list[list[int]] = []
    if show_obs:
        line_domain.append(obs_label)
        line_colors.append("#22D3EE")
        dash_patterns.append([1, 0])
    for m in selected_models:
        label = MODEL_LABELS[m]
        line_domain.append(label)
        line_colors.append(MODEL_COLORS[label])
        if m == "gr6j_cemaneige":
            dash_patterns.append([2, 3])
        elif m == "gr6j_assimilated":
            dash_patterns.append([8, 3])
        else:
            dash_patterns.append([1, 0] if m == "ensemble_3fam_global" else [6, 3])

    band_colors = [MODEL_COLORS[MODEL_LABELS[m]] for m in band_models]

    def _safe_flow(v: float) -> float:
        return max(float(v), 1e-3) if use_log else float(v)

    band_values: list[dict[str, Any]] = []
    band_edge_rows: list[dict[str, Any]] = []
    for m, blabel in zip(band_models, band_labels):
        p10_col = f"{m}_p10"
        p90_col = f"{m}_p90"
        for _, r in view_df.iterrows():
            if pd.notna(r[p10_col]) and pd.notna(r[p90_col]):
                td = str(r["target_date"])
                iss = str(r["issued_at"])
                v10 = _safe_flow(float(r[p10_col]))
                v90 = _safe_flow(float(r[p90_col]))
                band_values.append(
                    {
                        "target_date": td,
                        "p10": v10,
                        "p90": v90,
                        "series": blabel,
                        "segment_key": f"{blabel}|{iss}",
                    }
                )
                band_edge_rows.append(
                    {"target_date": td, "flow": v10, "series": blabel, "segment_key": f"{blabel}|{iss}|p10"}
                )
                band_edge_rows.append(
                    {"target_date": td, "flow": v90, "series": blabel, "segment_key": f"{blabel}|{iss}|p90"}
                )

    line_rows: list[dict[str, Any]] = []
    for _, r in view_df.iterrows():
        td = str(r["target_date"])
        iss = str(r["issued_at"])
        lead_num = int((pd.Timestamp(td) - pd.Timestamp(iss)).days)
        lead_lbl = f"+{lead_num}d"
        if show_obs and pd.notna(r["observed"]):
            line_rows.append(
                {
                    "target_date": td,
                    "issued_at": iss,
                    "lead_day": lead_lbl,
                    "flow": _safe_flow(float(r["observed"])),
                    "series": obs_label,
                    "segment_key": obs_label,
                }
            )
        for m in selected_models:
            col = f"{m}_p50"
            if col in view_df.columns and pd.notna(r[col]):
                lbl_m = MODEL_LABELS[m]
                # Keep open loop GR6J CemaNeige continuous across re issue lines.
                seg_k = lbl_m if m == "gr6j_cemaneige" else f"{lbl_m}|{iss}"
                line_rows.append(
                    {
                        "target_date": td,
                        "issued_at": iss,
                        "lead_day": lead_lbl,
                        "flow": _safe_flow(float(r[col])),
                        "series": lbl_m,
                        "segment_key": seg_k,
                    }
                )

    if not band_values and not line_rows:
        st.info("No forecast values are available for the selected curves and window.")
        return

    brush = alt.selection_interval(encodings=["x"], name="hydro_zoom")
    overview_date_format = "%b %d" if chosen_window != all_label else "%b %Y"
    detail_date_enc = alt.X(
        "target_date:T",
        title=None,
        scale=alt.Scale(domain=brush),
        axis=alt.Axis(tickCount=7),
    )
    overview_date_enc = alt.X(
        "target_date:T",
        title="Drag to zoom period (double click to reset)",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format=overview_date_format, tickCount=6),
    )
    flow_title = "River flow (m³/s, log)" if use_log else "River flow (m³/s)"
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    color_enc = alt.Color(
        "series:N",
        scale=alt.Scale(domain=line_domain, range=line_colors),
        legend=alt.Legend(title=None, orient="top", columns=4, symbolOpacity=1, labelLimit=200),
    )
    band_color_enc = alt.Color(
        "series:N",
        scale=alt.Scale(domain=band_labels, range=band_colors),
        legend=None,
    )

    band_opacity = 0.28 if len(band_models) == 1 else 0.18
    layers: list[alt.Chart] = []
    if band_values:
        layers.append(
            alt.Chart(alt.Data(values=band_values))
            .transform_filter(brush)
            .mark_area(opacity=band_opacity, clip=True)
            .encode(
                x=detail_date_enc,
                y=alt.Y("p10:Q", title=flow_title, scale=y_scale),
                y2="p90:Q",
                color=band_color_enc,
                detail="segment_key:N",
            )
        )
        layers.append(
            alt.Chart(alt.Data(values=band_edge_rows))
            .transform_filter(brush)
            .mark_line(strokeWidth=1.0, opacity=0.75, strokeDash=[3, 2], clip=True)
            .encode(
                x=detail_date_enc,
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=band_color_enc,
                detail="segment_key:N",
            )
        )
    obs_rows = [r for r in line_rows if r["series"] == obs_label]
    fcst_line_rows = [r for r in line_rows if r["series"] != obs_label]
    line_tooltip = [
        alt.Tooltip("target_date:T", title="Date"),
        alt.Tooltip("series:N", title="Series"),
        alt.Tooltip("flow:Q", title="Flow (m³/s)", format=".2f"),
        alt.Tooltip("issued_at:N", title="Issued"),
        alt.Tooltip("lead_day:N", title="Lead"),
    ]
    if fcst_line_rows:
        layers.append(
            alt.Chart(alt.Data(values=fcst_line_rows))
            .transform_filter(brush)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=detail_date_enc,
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                strokeDash=alt.StrokeDash(
                    "series:N",
                    scale=alt.Scale(domain=line_domain, range=dash_patterns),
                    legend=None,
                ),
                detail="segment_key:N",
                tooltip=line_tooltip,
            )
        )
    if obs_rows:
        layers.append(
            alt.Chart(alt.Data(values=obs_rows))
            .transform_filter(brush)
            .mark_line(strokeWidth=2.8, clip=True)
            .encode(
                x=detail_date_enc,
                y=alt.Y("flow:Q", title=flow_title, scale=y_scale),
                color=color_enc,
                tooltip=line_tooltip,
            )
        )

    issue_rule_rows = [
        {"target_date": d, "issued_at": d}
        for d in sorted(view_df["issued_at"].astype(str).unique().tolist())
    ]
    if issue_rule_rows:
        is_all = chosen_window == all_label
        layers.append(
            alt.Chart(alt.Data(values=issue_rule_rows))
            .transform_filter(brush)
            .mark_rule(
                color="#94A3B8",
                strokeDash=[3, 3],
                strokeWidth=0.9 if is_all else 1.5,
                opacity=0.42 if is_all else 0.85,
                clip=True,
            )
            .encode(
                x=detail_date_enc,
                tooltip=[alt.Tooltip("issued_at:N", title="Forecast issued")],
            )
        )

    if show_q20 and q20_val is not None:
        layers.append(
            alt.Chart(alt.Data(values=[{"q20": _safe_flow(float(q20_val))}]))
            .mark_rule(color="#EF4444", strokeDash=[4, 4], strokeWidth=1.6)
            .encode(
                y=alt.Y("q20:Q", title=flow_title, scale=y_scale),
                tooltip=[alt.Tooltip("q20:Q", title="Q20 threshold (m³/s)", format=".2f")],
            )
        )

    detail_chart = (layers[0] if len(layers) == 1 else alt.layer(*layers)).properties(
        width="container", height=320
    )
    if line_rows:
        overview_chart = (
            alt.Chart(alt.Data(values=line_rows))
            .mark_line(strokeWidth=1.4, opacity=0.85)
            .encode(
                x=overview_date_enc,
                y=alt.Y(
                    "flow:Q",
                    title=None,
                    scale=y_scale,
                    axis=alt.Axis(labels=False, ticks=False, grid=False),
                ),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=line_domain, range=line_colors),
                    legend=None,
                ),
                detail="segment_key:N",
            )
            .add_params(brush)
            .properties(width="container", height=62)
        )
        chart: alt.TopLevelMixin = alt.vconcat(detail_chart, overview_chart, spacing=6).resolve_scale(
            y="independent"
        )
    else:
        overview_chart = (
            alt.Chart(alt.Data(values=band_values))
            .mark_area(opacity=0.35)
            .encode(
                x=overview_date_enc,
                y=alt.Y(
                    "p10:Q",
                    title=None,
                    scale=y_scale,
                    axis=alt.Axis(labels=False, ticks=False, grid=False),
                ),
                y2="p90:Q",
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=color_domain, range=color_range),
                    legend=None,
                ),
            )
            .add_params(brush)
            .properties(width="container", height=62)
        )
        chart = alt.vconcat(detail_chart, overview_chart, spacing=6).resolve_scale(
            y="independent"
        )

    st.altair_chart(chart, width="stretch")
    st.caption(
        "Drag across the mini timeline below the chart to zoom both X and Y axes; double click it to reset."
    )

    metric_parts: list[str] = []
    for m in selected_models:
        p50_col = f"{m}_p50"
        if m in PROBABILISTIC_PRIORITY:
            p10_col = f"{m}_p10"
            p90_col = f"{m}_p90"
            valid = view_df.dropna(subset=["observed", p50_col, p10_col, p90_col])
            if valid.empty:
                continue
            mae_val = float((valid[p50_col] - valid["observed"]).abs().mean())
            cov_val = float(((valid["observed"] >= valid[p10_col]) & (valid["observed"] <= valid[p90_col])).mean())
            metric_parts.append(f"{MODEL_LABELS[m]}: MAE **{mae_val:.2f} m³/s**, 80% cov **{cov_val:.0%}**")
        else:
            valid = view_df.dropna(subset=["observed", p50_col])
            if valid.empty:
                continue
            mae_val = float((valid[p50_col] - valid["observed"]).abs().mean())
            metric_parts.append(f"{MODEL_LABELS[m]}: MAE **{mae_val:.2f} m³/s**")

    if metric_parts:
        st.caption(" · ".join(metric_parts))
    if q20_val is not None and selected_models:
        alert_parts: list[str] = []
        for m in selected_models:
            p50_col = f"{m}_p50"
            if p50_col not in view_df.columns:
                continue
            valid = view_df.dropna(subset=["observed", p50_col])
            if valid.empty:
                continue
            obs_low = valid["observed"] < q20_val
            pred_low = valid[p50_col] < q20_val
            hits = int((obs_low & pred_low).sum())
            misses = int((obs_low & ~pred_low).sum())
            false_alarms = int((~obs_low & pred_low).sum())
            if hits + misses > 0:
                pod = hits / float(hits + misses)
                far = false_alarms / float(hits + false_alarms) if (hits + false_alarms) > 0 else 0.0
                alert_parts.append(f"{MODEL_LABELS[m]}: POD **{pod:.0%}**, FAR **{far:.0%}**")
        if alert_parts:
            st.caption(f"Low flow alert (`Q < Q20 = {q20_val:.2f} m³/s`): " + " · ".join(alert_parts))
    if show_band and band_models:
        names = ", ".join(MODEL_LABELS[m] for m in band_models)
        st.caption(f"Shaded bands (with dashed p10 and p90 edges) show: {names}.")
    if station_meta is not None:
        st.download_button(
            "Download station hydrograph (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name=f"chateau_{selected_id}_hydrograph.csv",
            mime="text/csv",
            key=f"download_hydro_{selected_id}",
        )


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


def _where_each_model_wins(
    mode_df: pd.DataFrame,
    overall: dict[str, dict[str, Any]],
    by_regime: dict[str, dict[str, dict[str, Any]]],
) -> pd.DataFrame:
    """Summarize station wins, regime wins, and #1 overall median metrics per model."""
    piv = mode_df.pivot(index="station_id", columns="model", values="kge")
    available = [m for m in MODEL_ORDER if m in piv.columns]
    station_win_counts: dict[str, int] = {m: 0 for m in MODEL_ORDER}
    if available:
        for _, row in piv[available].iterrows():
            valid = row.dropna()
            if not valid.empty:
                winner = str(valid.idxmax())
                station_win_counts[winner] += 1

    regime_wins: dict[str, list[str]] = {m: [] for m in MODEL_ORDER}
    for regime_key, regime_name in REGIME_LABELS.items():
        stats_map = by_regime.get(regime_key, {})
        cands = [m for m in MODEL_ORDER if m in stats_map and stats_map[m].get("kge_median") is not None]
        if cands:
            best_m = max(cands, key=lambda m: float(stats_map[m]["kge_median"]))
            regime_wins[best_m].append(regime_name)

    metric_specs: list[tuple[str, str, bool]] = [
        ("kge_median", "KGE", True),
        ("nse_median", "NSE", True),
        ("log_nse_median", "log NSE", True),
        ("mae_median", "MAE", False),
        ("crps_median", "CRPS", False),
        ("peak_timing_mae_days_median", "Peak timing", False),
        ("low_kge_median", "Low KGE", True),
        ("high_kge_median", "High KGE", True),
    ]
    metric_wins: dict[str, list[str]] = {m: [] for m in MODEL_ORDER}
    for field, label, higher_is_better in metric_specs:
        cands = [m for m in MODEL_ORDER if m in overall and overall[m].get(field) is not None]
        if not cands:
            continue
        best_val = (
            max(float(overall[m][field]) for m in cands)
            if higher_is_better
            else min(float(overall[m][field]) for m in cands)
        )
        for m in cands:
            if abs(float(overall[m][field]) - best_val) < 1e-12:
                metric_wins[m].append(label)

    rows = []
    total_stations = len(piv)
    for m in MODEL_ORDER:
        rows.append(
            {
                "Model": MODEL_LABELS[m],
                "Best on stations": f"{station_win_counts[m]}/{total_stations}",
                "Regimes won": ", ".join(regime_wins[m]) if regime_wins[m] else "None",
                "Leading metrics": ", ".join(metric_wins[m]) if metric_wins[m] else "None",
            }
        )
    return pd.DataFrame(rows)


def _gr6j_wins_over_model(
    df: pd.DataFrame,
    stations_by_id: dict[str, dict[str, Any]],
    challenger: str,
) -> list[dict[str, Any]]:
    piv = df.pivot(index="station_id", columns="model", values="kge")
    if "gr6j_cemaneige" not in piv.columns or challenger not in piv.columns:
        return []
    rows = []
    for station_id, row in piv.iterrows():
        gr6j_kge = row["gr6j_cemaneige"]
        ch_kge = row[challenger]
        if pd.notna(gr6j_kge) and pd.notna(ch_kge) and gr6j_kge > ch_kge:
            meta = stations_by_id.get(station_id, {})
            rows.append(
                {
                    "station_id": station_id,
                    "name": meta.get("name", station_id),
                    "regime": REGIME_LABELS.get(meta.get("regime", ""), meta.get("regime", "")),
                    "gr6j_kge": float(gr6j_kge),
                    "challenger_kge": float(ch_kge),
                }
            )
    return sorted(rows, key=lambda item: item["gr6j_kge"] - item["challenger_kge"], reverse=True)


def RenderBenchmark() -> None:
    try:
        summary, per_station, stations = load_benchmark_data()
    except (OSError, ValueError):
        st.error(
            "Could not load the 30 basin benchmark files under benchmark/multi_basin/results/."
        )
        return

    stations_by_id = {row["station_id"]: row for row in stations}

    st.title("France 1 to 90 day River Flow & Drought Forecast", anchor=False)
    st.caption(
        "Daily probabilistic forecasts across 654 CAMELS-FR stations (Hub'Eau, OpenMeteo, "
        "and official VigiEau decrees), backed by a preregistered 30 basin benchmark against "
        "GR6J CemaNeige."
    )

    explorer_tab, overview_tab = st.tabs(["Forecast Map & Stations", "Overview & Regimes"])

    with overview_tab:
        st.subheader("30 basin CAMELS-FR benchmark", anchor=False)
        st.caption(
            "Preregistered evaluation on 30 stratified French gauging stations across 5 regimes. "
            "Train 2012 to 2019, validation and conformal calibration 2020 to 2021, "
            f"held out test 2022-06-01 to 2025-11-30 ({summary['test_issue_dates']} non overlapping "
            "14 day windows per station)."
        )
        weather_label = (
            st.segmented_control(
                "Historical backtest weather input (2022 to 2025)",
                ["Forecast weather (archived NWP)", "Observed weather (perfect rain upper bound)"],
                default="Forecast weather (archived NWP)",
                required=True,
                key="benchmark_weather_mode",
            )
            or "Forecast weather (archived NWP)"
        )
        st.caption(
            "Applies only to the 2022 to 2025 historical backtest below (never to live forecasts). "
            "Forecast weather (archived NWP) measures real operational skill; observed weather "
            "pretends future rain was known perfectly to isolate hydrological model error."
        )
        mode = "nwp" if weather_label.startswith("Forecast") else "observed"

        overall = summary["overall"][mode]
        available_models = [m for m in MODEL_ORDER if m in overall]
        if not available_models:
            st.error("No recognized benchmark models were found in summary.json.")
            return
        gr6j_base = overall.get("gr6j_cemaneige")
        best_kge_key = max(available_models, key=lambda m: overall[m]["kge_median"])
        best_crps_key = min(available_models, key=lambda m: overall[m]["crps_median"])
        best_low_key = max(available_models, key=lambda m: overall[m]["low_kge_median"])

        gr6j_kge_help = f"Open loop GR6J median KGE: {gr6j_base['kge_median']:.3f}" if gr6j_base else None
        gr6j_crps_help = f"Open loop GR6J median CRPS: {gr6j_base['crps_median']:.3f}" if gr6j_base else None
        gr6j_low_help = f"Open loop GR6J median low flow KGE: {gr6j_base['low_kge_median']:.3f}" if gr6j_base else None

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
            help=gr6j_kge_help,
            border=True,
        )
        c3.metric(
            "Best CRPS",
            f"{overall[best_crps_key]['crps_median']:.3f}",
            delta=MODEL_LABELS[best_crps_key],
            delta_color="off",
            delta_arrow="off",
            help=gr6j_crps_help,
            border=True,
        )
        c4.metric(
            "Best low KGE",
            f"{overall[best_low_key]['low_kge_median']:.3f}",
            delta=MODEL_LABELS[best_low_key],
            delta_color="off",
            delta_arrow="off",
            help=gr6j_low_help,
            border=True,
        )

        mode_df = per_station[per_station["weather_mode"] == mode].copy()

        st.subheader("Overall model comparison (median across 30 stations)", anchor=False)
        overall_rows = []
        for model in available_models:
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
        st.download_button(
            "Download 30 station metrics (CSV)",
            data=mode_df.to_csv(index=False).encode("utf-8"),
            file_name=f"chateau_30basin_metrics_{mode}.csv",
            mime="text/csv",
            key=f"download_metrics_{mode}",
        )

        st.subheader("Median KGE by hydrological regime", anchor=False)
        regime_selected = [m for m in _render_model_tickboxes("regime_show") if m in available_models]
        if not regime_selected:
            st.info("Tick at least one model above to display the regime comparison.")
        else:
            by_regime = summary["by_regime"][mode]
            regime_chart_rows = []
            regime_table_rows = []
            for regime_key, regime_name in REGIME_LABELS.items():
                stats_by_model = by_regime[regime_key]
                present = [m for m in regime_selected if m in stats_by_model]
                if not present:
                    continue
                table_row: dict[str, Any] = {"Regime": regime_name}
                best_model = max(present, key=lambda m: stats_by_model[m]["kge_median"])
                for model in present:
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

            model_domain = [MODEL_LABELS[m] for m in regime_selected]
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
                .properties(height=max(90, 22 * len(regime_selected)))
            )
            st.altair_chart(regime_chart, width="stretch")
            st.dataframe(pd.DataFrame(regime_table_rows), hide_index=True, width="stretch")

        if mode == "nwp":
            hydro_df = load_backtest_hydrographs()
            if hydro_df is not None:
                _render_lead_day_skill(hydro_df)

        pub_eval = load_zero_shot_pub_eval()
        if pub_eval is not None:
            _render_zero_shot_pub_section(pub_eval)

        cc_eval = load_cross_country_eval()
        if cc_eval is not None:
            _render_cross_country_section(cc_eval)

        seasonal_eval = load_seasonal_90d_eval()
        if seasonal_eval is not None:
            _render_seasonal_90d_section(seasonal_eval)

        hydro_diag = load_hydro_diagnostics()
        if hydro_diag is not None:
            _render_reliability_and_bss_section(hydro_diag)
            _render_climate_stress_and_kge_sqrt_section(hydro_diag)

        live_ledger = load_live_verification_ledger()
        if live_ledger is not None:
            _render_live_verification_card(live_ledger)

        st.subheader("Where each model wins and methodological caveats", anchor=False)
        st.dataframe(
            _where_each_model_wins(mode_df, overall, summary["by_regime"][mode]),
            hide_index=True,
            width="stretch",
        )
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

        gr6j_over_ens = _gr6j_wins_over_model(mode_df, stations_by_id, "ensemble_3fam_global")
        gr6j_over_lstm = _gr6j_wins_over_model(mode_df, stations_by_id, "regional_lstm")
        if gr6j_over_ens:
            st.markdown("**Basins where open loop GR6J beats Quantile Ensemble**")
            for item in gr6j_over_ens:
                st.write(
                    f"* `{item['station_id']}` ({item['name']}, {item['regime']}): "
                    f"GR6J **{item['gr6j_kge']:.3f}** vs Quantile Ensemble {item['challenger_kge']:.3f}"
                )
        if gr6j_over_lstm:
            st.markdown("**Basins where open loop GR6J beats Regional LSTM**")
            for item in gr6j_over_lstm:
                st.write(
                    f"* `{item['station_id']}` ({item['name']}, {item['regime']}): "
                    f"GR6J **{item['gr6j_kge']:.3f}** vs Regional LSTM {item['challenger_kge']:.3f}"
                )

        with st.container(border=True):
            st.markdown("**Methodological caveats for hydrologists**")
            st.markdown(
                "* **Why GR6J scores lower here than operational `airGR`:** open loop GR6J runs "
                "across the held out years with no discharge updating (`GR6J assim.` jumps from "
                "`0.510` to `0.687` KGE with simple exponential residual decay, still simpler than "
                "operational `PREMHYCE` state updating). Forcing comes from single point OpenMeteo "
                "coordinates rather than basin averaged `SAFRAN`, and parameters were fitted by "
                "Python `differential_evolution(maxiter=40)` on raw KGE rather than full `airGR` "
                "calibration on `KGE(sqrt(Q))` or `NSE(log Q)`, which largely explains the negative "
                "low flow KGE (`-1.855`). Both GR6J variants emit deterministic point forecasts "
                "(`coverage_80 = 0.00`, so quantile CRPS equals MAE).\n"
                "* **Leakage and split hygiene:** all splits are strictly chronological (`2012` to "
                "`2019` train and calibration, `2020` to `2021` validation, conformal margins, and "
                "ensemble weights, `2022-06-01` to `2025-11-30` held out test). The primary mode "
                "uses archived operational OpenMeteo NWP forecasts (never future observed weather), "
                "and flow normalization thresholds (`q_mean`, `q20`, `q90`) come strictly from "
                "`2012` to `2019`.\n"
                "* **Known regime trade offs:** `Quantile Ensemble` leads overall (`0.845` KGE, "
                "`0.250` CRPS) and lifts `mediterranean_dry` from `0.525` to `0.657`, but trails "
                "`Regional LSTM` on `alpine_snow` (`0.788` vs `0.847`) because global weights blend "
                "across all 5 regimes (6 stations per regime was too small for per regime weights to "
                "generalize better)."
            )
        with st.container(border=True):
            st.markdown("**Benchmark protocol and model inputs**")
            st.markdown(
                "* **Horizon and cadence**: every run predicts **14 days ahead**, re issued every "
                f"14 days across **{summary['test_issue_dates']} non overlapping test windows** per station.\n"
                "* **Past data fed at issue date `t0`**: open loop `GR6J CemaNeige` runs continuously "
                "from weather since `2011` with no observed flow after `2019` calibration; "
                "`GR6J assim.` updates its state from observed flow at `t0`; `Regional LSTM` sees "
                "**180 days** of past flow, weather, and snow features; `Timestral 28M` (zero shot, "
                "adapted, and `Timestral Seq`) sees **1,024 days** of past flow; `Quantile Ensemble` "
                "blends `Regional LSTM` (54.7%), `Timestral Seq` (39.8%), and `Hybrid GR6J` (5.5%) "
                "with convex weights learned on `2020` to `2021` validation pinball loss.\n"
                "* **Offline scope**: this app displays precomputed offline backtests. Changing the "
                "forecast horizon or lookback windows requires rerunning inference locally."
            )
        with st.expander("Model iteration log (PRs #21 to #28) and how this complements PREMHYCE"):
            st.markdown(
                "PREMHYCE combines five physical hydrological models (`GR6J`, `Mordor`, `Gardenia`, "
                "`Presages`, `SIM`). Rather than replacing them, these experiments evaluate neural and "
                "foundation model families as candidate complementary members inside a multi model "
                "ensemble on 30 `CAMELS-FR` basins (`2022-06-01` to `2025-11-30`, archived NWP):"
            )
            ablation_rows = [
                {"PR": "#21", "Experiment": "Log flow zero shot Timestral", "NWP KGE": 0.760, "NWP CRPS": 0.372, "Low KGE": None, "Obs KGE": 0.832},
                {"PR": "#22", "Experiment": "14 day GRU TimestralSeqAdapter (train28)", "NWP KGE": 0.790, "NWP CRPS": 0.302, "Low KGE": 0.633, "Obs KGE": 0.873},
                {"PR": "#23", "Experiment": "GR6J physics fusion into SeqAdapter", "NWP KGE": 0.820, "NWP CRPS": 0.283, "Low KGE": 0.607, "Obs KGE": 0.881},
                {"PR": "#24", "Experiment": "Scale SeqAdapter to train14 (promoted)", "NWP KGE": 0.823, "NWP CRPS": 0.274, "Low KGE": 0.598, "Obs KGE": 0.892},
                {"PR": "#25", "Experiment": "3 family Quantile Ensemble (promoted)", "NWP KGE": 0.845, "NWP CRPS": 0.250, "Low KGE": 0.582, "Obs KGE": 0.901},
                {"PR": "#26", "Experiment": "Rank 8 LoRA v1 (256d, raw rain/temp)", "NWP KGE": 0.803, "NWP CRPS": 0.351, "Low KGE": 0.469, "Obs KGE": 0.847},
                {"PR": "#27", "Experiment": "LoRA v1 inside 4 family ensemble", "NWP KGE": 0.841, "NWP CRPS": 0.242, "Low KGE": 0.595, "Obs KGE": 0.888},
                {"PR": "#28", "Experiment": "Rank 8 LoRA v2 (512d, hydro covariates)", "NWP KGE": 0.808, "NWP CRPS": 0.275, "Low KGE": 0.671, "Obs KGE": 0.854},
            ]
            st.dataframe(pd.DataFrame(ablation_rows), hide_index=True, width="stretch")

        _render_scientific_references_card()

    with explorer_tab:
        piv_kge = mode_df.pivot(index="station_id", columns="model", values="kge")
        piv_low_kge = mode_df.pivot(index="station_id", columns="model", values="low_kge")
        all_stations = load_all_stations()
        eu_stations = load_eu_stations()
        bench_station_ids = {s["station_id"] for s in stations}
        hydro_df = load_backtest_hydrographs()
        live_payload_fr = load_live_forecasts()
        live_90d_payload_fr = load_live_forecasts_90d()
        live_eu_payload = load_live_eu_forecasts()
        live_payload = live_payload_fr
        live_90d_payload = live_90d_payload_fr
        if live_payload_fr is not None and live_eu_payload is not None:
            merged_st = dict(live_payload_fr.get("stations") or {})
            merged_st.update(live_eu_payload.get("stations") or {})
            live_payload = {**live_payload_fr, "stations": merged_st}
        if live_90d_payload_fr is not None and live_eu_payload is not None:
            merged_90 = dict(live_90d_payload_fr.get("stations") or {})
            merged_90.update(live_eu_payload.get("stations_90d") or {})
            live_90d_payload = {**live_90d_payload_fr, "stations": merged_90}
        eu_station_ids = {s["station_id"] for s in eu_stations} if (live_eu_payload is not None) else set()
        bt_90d_payload = load_backtest_seasonal_90d()
        extra_bt_payload = load_backtest_extra_hydrographs()
        extra_bt_stations = list((extra_bt_payload or {}).get("stations_meta") or [])
        extra_bt_ids = {s["station_id"] for s in extra_bt_stations}
        hydro_diag = load_hydro_diagnostics()
        vigieau_zones = load_vigieau_zones()
        show_vigieau_zones = False

        live_hz_label = "90d" if live_90d_payload is not None else "14d"
        color_mode_map = {
            f"Drought forecast (1 to {live_hz_label})": "drought",
            "Hydrological regime": "regime",
            "Ensemble vs GR6J gain": "gain",
            "Low flow KGE": "low_kge",
        }
        alpine_demo_sid = next(
            (s["station_id"] for s in stations if s["station_id"] == "X043401001"),
            next((s["station_id"] for s in stations if s.get("regime") == "alpine_snow"), stations[0]["station_id"]),
        )
        moselle_demo_sid = next(
            (s["station_id"] for s in stations if s["station_id"] == "A850061001"),
            stations[0]["station_id"],
        )

        def _apply_preset_live() -> None:
            st.session_state["benchmark_map_source"] = f"Live forecast (today + {live_hz_label})"
            st.session_state["benchmark_map_color_mode"] = f"Drought forecast (1 to {live_hz_label})"
            st.session_state["live_map_model"] = "regional_lstm"
            st.session_state["live_map_lead"] = 1

        def _apply_preset_drought2022() -> None:
            st.session_state["benchmark_map_source"] = "Historical backtest (2022 to 2025)"
            st.session_state["benchmark_map_color_mode"] = f"Drought forecast (1 to {live_hz_label})"
            st.session_state["drought_map_model"] = SEASONAL_90D_BT_KEY
            st.session_state["drought_bt90_issue"] = "2022-06-01"
            st.session_state["drought_bt90_lead"] = 60
            st.session_state["bt_hydro_horizon_toggle"] = "90 day ESP"
            st.session_state["benchmark_station_select"] = moselle_demo_sid

        def _apply_preset_gain() -> None:
            st.session_state["benchmark_map_source"] = "Historical backtest (2022 to 2025)"
            st.session_state["benchmark_map_color_mode"] = "Ensemble vs GR6J gain"
            st.session_state["benchmark_station_select"] = alpine_demo_sid

        if live_payload is not None and bt_90d_payload is not None:
            p1, p2, p3 = st.columns(3)
            p1.button(
                "Live France (654 stations, 90d)",
                on_click=_apply_preset_live,
                width="stretch",
                key="preset_btn_live",
            )
            p2.button(
                "Summer 2022 Drought Replay (+60d)",
                on_click=_apply_preset_drought2022,
                width="stretch",
                key="preset_btn_2022",
            )
            p3.button(
                "Where Neural Beats GR6J (Alpine)",
                on_click=_apply_preset_gain,
                width="stretch",
                key="preset_btn_gain",
            )
        hist_model_opts = [
            "ensemble_3fam_global",
            "regional_lstm",
            "timestral_28m_seq_more_win_no_noise",
            "hybrid_gr6j_residual",
            "gr6j_cemaneige",
            "gr6j_assimilated",
            "timestral_28m_adapted",
            "timestral_28m_zs",
            OBSERVED_KEY,
        ]
        if bt_90d_payload is not None:
            hist_model_opts.insert(0, SEASONAL_90D_BT_KEY)
        if extra_bt_payload is not None:
            hist_model_opts.insert(0, "regional_lstm_200")
        col_ctrl, col_map = st.columns([1.0, 2.7], gap="medium")

        drought_snapshot: dict[str, dict[str, Any]] | None = None
        allowed_levels: set[str] | None = None
        target_date_txt: str | None = None
        chosen_issue = ""
        chosen_lead_map = 7
        chosen_map_model = "ensemble_3fam_global"
        threshold_mode = "seasonal"
        use_live_source = False

        with col_ctrl:
            with st.container(border=True):
                st.markdown("**Paramètres de la carte**")
                if live_payload is not None:
                    live_source_label = f"Live forecast (today + {live_hz_label})"
                    source_choice = st.radio(
                        "Source",
                        [live_source_label, "Historical backtest (2022 to 2025)"],
                        index=0,
                        key="benchmark_map_source",
                    )
                    use_live_source = source_choice.startswith("Live")
                    st.divider()
                color_label = st.radio(
                    "Map view",
                    list(color_mode_map.keys()),
                    index=0,
                    key="benchmark_map_color_mode",
                    label_visibility="collapsed",
                )
                color_mode = color_mode_map[color_label]

                if color_mode == "drought" and (use_live_source or hydro_df is not None):
                    st.divider()
                    st.markdown("**Seuils de vigilance**")
                    allowed_levels = set()
                    for lvl in DROUGHT_LEVEL_ORDER:
                        sq = (
                            f"<span style='display:inline-block;width:12px;height:12px;"
                            f"background:{DROUGHT_COLORS[lvl]};border:1px solid #475569;"
                            "border-radius:2px;flex-shrink:0;'></span>"
                        )
                        c_box, c_txt = st.columns([0.16, 0.84], vertical_alignment="center")
                        checked = c_box.checkbox(
                            lvl,
                            value=True,
                            key=f"drought_lvl_{lvl}",
                            label_visibility="collapsed",
                        )
                        c_txt.markdown(
                            f"<div style='font-size:13px;line-height:1.25;display:flex;align-items:center;"
                            f"gap:7px;white-space:nowrap;'>{sq}<span>{lvl}</span></div>",
                            unsafe_allow_html=True,
                        )
                        if checked:
                            allowed_levels.add(lvl)

                    if use_live_source and vigieau_zones is not None:
                        show_vigieau_zones = st.checkbox(
                            "Zones d'alerte VigiEau (arrêtés d'aujourd'hui)",
                            value=True,
                            key="live_show_vigieau_zones",
                        )

                    st.divider()
                    if use_live_source and live_payload is not None:
                        available_live_models = [
                            m for m in LIVE_FORECAST_MODELS if m in (live_payload.get("models") or LIVE_FORECAST_MODELS)
                        ]
                        if st.session_state.get("live_map_model") not in available_live_models:
                            st.session_state["live_map_model"] = available_live_models[0]
                        st.markdown("**Modèle**")
                        chosen_map_model = st.selectbox(
                            "Live map model",
                            options=available_live_models,
                            format_func=lambda k: MODEL_LABELS[k],
                            key="live_map_model",
                            label_visibility="collapsed",
                        )
                        chosen_issue = str(live_payload.get("issued_at", ""))
                        max_live_lead = (
                            int(live_90d_payload.get("horizon_days", 90))
                            if (chosen_map_model == "regional_lstm" and live_90d_payload is not None)
                            else int(live_payload.get("horizon_days", 14))
                        )
                        if "live_map_lead" not in st.session_state:
                            st.session_state["live_map_lead"] = 1
                        if int(st.session_state["live_map_lead"]) > max_live_lead:
                            st.session_state["live_map_lead"] = max_live_lead
                        chosen_lead_map = st.slider(
                            "Échéance de prévision (jours)",
                            min_value=1,
                            max_value=max_live_lead,
                            key="live_map_lead",
                        )
                        if chosen_map_model == "regional_lstm" and live_90d_payload is not None:
                            if chosen_lead_map <= 14:
                                st.caption("Days 1 to 14: OpenMeteo NWP weather forecast.")
                            elif str(live_90d_payload.get("weather_source", "")) == "ecmwf_seas5":
                                n_m = int(live_90d_payload.get("ensemble_members", 51))
                                st.caption(f"Days 15 to 90: ECMWF SEAS5 seasonal weather ({n_m} ensemble members).")
                            else:
                                st.caption("Days 15 to 90: Seasonal ESP (11 historical climate years, 2011 to 2021).")
                        if chosen_map_model != "regional_lstm" and len(all_stations) > len(stations):
                            st.caption(
                                "GR6J models are calibrated on the 30 benchmark stations. "
                                f"Select Regional LSTM to view all {len(all_stations)} CAMELS-FR stations live."
                            )
                        drought_snapshot, target_date_txt = _build_live_drought_snapshot(
                            live_payload,
                            chosen_lead_map,
                            chosen_map_model,
                            live_90d_payload=live_90d_payload,
                        )
                    elif hydro_df is not None:
                        st.markdown("**Modèle**")
                        if st.session_state.get("drought_map_model") not in hist_model_opts:
                            st.session_state["drought_map_model"] = (
                                "regional_lstm_200" if extra_bt_payload is not None else "ensemble_3fam_global"
                            )
                        chosen_map_model = st.selectbox(
                            "Map model",
                            options=hist_model_opts,
                            format_func=lambda k: (
                                "Observed (actual)"
                                if k == OBSERVED_KEY
                                else (
                                    SEASONAL_90D_BT_LABEL
                                    if k == SEASONAL_90D_BT_KEY
                                    else (
                                        "Regional LSTM 200 / EU (120 basins)"
                                        if k == "regional_lstm_200"
                                        else MODEL_LABELS[k]
                                    )
                                )
                            ),
                            key="drought_map_model",
                            label_visibility="collapsed",
                        )
                        if chosen_map_model == SEASONAL_90D_BT_KEY and bt_90d_payload is not None:
                            bt_issues = list(bt_90d_payload.get("issue_dates") or [])
                            if st.session_state.get("drought_bt90_issue") not in bt_issues:
                                st.session_state["drought_bt90_issue"] = "2022-06-01" if "2022-06-01" in bt_issues else bt_issues[0]
                            st.markdown("**Date d'émission (trimestrielle)**")
                            chosen_issue = st.selectbox(
                                "Issue date (90d)",
                                options=bt_issues,
                                key="drought_bt90_issue",
                                label_visibility="collapsed",
                            )
                            if "drought_bt90_lead" not in st.session_state:
                                st.session_state["drought_bt90_lead"] = 30
                            chosen_lead_map = st.slider(
                                "Échéance de prévision (jours)",
                                min_value=1,
                                max_value=int(bt_90d_payload.get("horizon_days", 90)),
                                key="drought_bt90_lead",
                            )
                            st.caption(
                                "Days 1 to 14: observed weather proxy."
                                if chosen_lead_map <= 14
                                else "Days 15 to 90: 11 year historical ESP (2011 to 2021)."
                            )
                            drought_snapshot, target_date_txt = _build_backtest_90d_drought_snapshot(
                                bt_90d_payload, chosen_issue, chosen_lead_map
                            )
                        else:
                            issue_dates_all = sorted(hydro_df["issued_at"].unique().tolist())
                            default_issue = _default_low_flow_issue_date(hydro_df, stations_by_id)
                            if st.session_state.get("drought_map_issue") not in issue_dates_all:
                                st.session_state["drought_map_issue"] = default_issue or issue_dates_all[-1]

                            st.markdown("**Date d'émission (Instant prévu)**")
                            chosen_issue = st.selectbox(
                                "Issue date",
                                options=issue_dates_all,
                                key="drought_map_issue",
                                label_visibility="collapsed",
                            )
                            chosen_lead_map = st.slider(
                                "Échéance de prévision (jours)",
                                min_value=1,
                                max_value=14,
                                value=7,
                                key="drought_map_lead",
                            )
                            if chosen_map_model == "regional_lstm_200" and extra_bt_payload is not None:
                                drought_snapshot, target_date_txt = _build_extra_backtest_snapshot(
                                    extra_bt_payload, chosen_issue, chosen_lead_map
                                )
                                st.caption(
                                    "Showing all 120 backtested stations: 30 FR core (NWP) + 40 unseen FR PUB "
                                    "+ 25 unseen UK NRFA (2024 to 2025) + 25 unseen DE CAMELS-DE (2018 to 2020)."
                                )
                            else:
                                drought_snapshot, target_date_txt = _build_drought_snapshot(
                                    hydro_df, chosen_issue, chosen_lead_map, chosen_map_model
                                )

                if color_mode == "drought" and (use_live_source or hydro_df is not None):
                    st.divider()
                    st.markdown("**Référence des seuils**")
                    thresh_label = st.radio(
                        "Threshold reference",
                        ["Saisonnier (même mois)", "Annuel (étiage d'été)"],
                        index=0,
                        key="drought_threshold_mode",
                        label_visibility="collapsed",
                    )
                    threshold_mode = "seasonal" if thresh_label.startswith("Saisonnier") else "annual"

                st.divider()
                st.markdown("**Fond de carte**")
                map_style_name = st.radio(
                    "Map style",
                    ["Open Map (Labels)", "Editorial Light", "Satellite"],
                    index=0,
                    key="benchmark_map_style",
                    label_visibility="collapsed",
                )

        if use_live_source and color_mode == "drought" and chosen_map_model == "regional_lstm":
            map_stations = list(all_stations) + [s for s in eu_stations if s["station_id"] in eu_station_ids]
        elif (not use_live_source) and color_mode == "drought" and chosen_map_model == "regional_lstm_200" and extra_bt_payload is not None:
            map_stations = list(stations) + extra_bt_stations
        else:
            map_stations = stations
        map_stations_by_id = {s["station_id"]: s for s in map_stations}
        station_ids = [s["station_id"] for s in map_stations]
        valid_ids = set(station_ids)

        current_selected = st.session_state.get("benchmark_station_select", station_ids[0])
        if current_selected not in valid_ids:
            current_selected = station_ids[0]

        with col_map:
            if color_mode == "drought" and target_date_txt:
                model_txt = (
                    "Observed (actual)"
                    if chosen_map_model == OBSERVED_KEY
                    else (SEASONAL_90D_BT_LABEL if chosen_map_model == SEASONAL_90D_BT_KEY else MODEL_LABELS[chosen_map_model])
                )
                banner_prefix = "Prévision en direct" if use_live_source else "Prévision"
                hz_tag = ""
                if use_live_source and chosen_map_model == "regional_lstm" and live_90d_payload is not None:
                    if chosen_lead_map <= 14:
                        hz_tag = " · NWP"
                    elif str(live_90d_payload.get("weather_source", "")) == "ecmwf_seas5":
                        n_m = int(live_90d_payload.get("ensemble_members", 51))
                        hz_tag = f" · SEAS5 {n_m}m"
                    else:
                        hz_tag = " · ESP 11yr"
                count_badge = (
                    f"{len(all_stations)} FR + {len(map_stations) - len(all_stations)} UK/DE"
                    if (use_live_source and len(map_stations) > len(all_stations))
                    else (
                        f"70 FR + {len(map_stations) - 70} UK/DE"
                        if ((not use_live_source) and len(map_stations) > 70)
                        else f"{len(map_stations)} stations"
                    )
                )
                st.markdown(
                    "<div style='background:#0f172a;color:#f8fafc;padding:8px 14px;border-radius:8px;"
                    "margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;"
                    "flex-wrap:wrap;gap:8px;font-size:14px;'>"
                    f"<span><b>{banner_prefix} · Instant prévu : {target_date_txt}</b> "
                    f"(émis le {chosen_issue}, +{chosen_lead_map} j{hz_tag})</span>"
                    f"<span style='display:flex;gap:6px;align-items:center;'>"
                    f"<span style='background:#0369a1;padding:2px 9px;border-radius:999px;font-size:12px;'>"
                    f"{count_badge}</span>"
                    f"<span style='background:#1e293b;padding:2px 9px;border-radius:999px;font-size:12px;'>"
                    f"{model_txt}</span></span></div>",
                    unsafe_allow_html=True,
                )
            elif color_mode == "gain":
                st.markdown("**Ensemble vs open loop GR6J (ΔKGE on held out stations)**")
            elif color_mode == "low_kge":
                st.markdown("**Quantile Ensemble low flow KGE across 30 stations**")
            else:
                st.markdown("**30 stratified CAMELS-FR stations by hydrological regime**")

            deck = build_benchmark_map_deck(
                map_stations,
                piv_kge,
                selected_id=current_selected,
                map_style_name=map_style_name,
                color_mode=color_mode,
                drought_snapshot=drought_snapshot,
                allowed_levels=allowed_levels,
                piv_low_kge=piv_low_kge,
                vigieau_zones=(
                    vigieau_zones
                    if (use_live_source and color_mode == "drought" and show_vigieau_zones)
                    else None
                ),
                vigieau_opacity=0.25 if (use_live_source and chosen_lead_map > 14) else 1.0,
                threshold_mode=threshold_mode,
            )
            map_event = st.pydeck_chart(
                deck,
                height=560,
                width="stretch",
                on_select="rerun",
                selection_mode="single-object",
                key="benchmark_pydeck_map",
            )
            picked_id: str | None = None
            if map_event and getattr(map_event, "selection", None):
                picked = map_event.selection.get("objects", {}).get("benchmark_stations") or []
                if picked and picked[0].get("station_id") in valid_ids:
                    picked_id = str(picked[0]["station_id"])
            if picked_id is not None:
                if picked_id != st.session_state.get("_last_map_picked_id"):
                    st.session_state["benchmark_station_select"] = picked_id
                    st.session_state["_last_map_picked_id"] = picked_id
                    st.session_state["_scroll_to_station_curve"] = True
                    st.session_state["_scroll_nonce"] = int(st.session_state.get("_scroll_nonce", 0)) + 1
            else:
                st.session_state["_last_map_picked_id"] = None

            if color_mode == "drought":
                sq_rows = "".join(
                    (
                        "<div style='display:flex;align-items:center;gap:8px;margin:3px 0;font-size:12px;color:#111827;'>"
                        f"<span style='width:14px;height:14px;background:{DROUGHT_COLORS[lvl]};"
                        "border:1px solid rgba(15,23,42,0.35);display:inline-block;flex-shrink:0;'></span>"
                        f"<span>{lvl}</span></div>"
                    )
                    for lvl in DROUGHT_LEVEL_ORDER
                )
                st.markdown(
                    "<div style='position:relative;height:0;overflow:visible;z-index:20;pointer-events:none;'>"
                    "<div style='position:absolute;right:12px;top:-482px;"
                    "background:rgba(255,255,255,0.96);border:1px solid #cbd5e1;border-radius:6px;"
                    "padding:8px 11px;box-shadow:0 2px 10px rgba(0,0,0,0.22);min-width:148px;'>"
                    "<div style='font-size:12px;font-weight:700;color:#0f172a;margin-bottom:4px;'>"
                    "Seuils de vigilance</div>"
                    f"{sq_rows}</div></div>",
                    unsafe_allow_html=True,
                )
                vig_note = ""
                if use_live_source and live_payload is not None:
                    n_vig = (live_payload.get("coverage") or {}).get("stations_with_vigieau_decree")
                    if n_vig is not None:
                        vig_note = f" Active official VigiEau decrees today: {int(n_vig)}/{len(map_stations)} stations."
                ref_note = (
                    "Seasonal (same month) 2012 to 2019 flow percentile proxies catch winter recharge deficits as well as summer low flows."
                    if threshold_mode == "seasonal"
                    else "Annual (all months) 2012 to 2019 flow percentile proxies highlight summer low flow droughts."
                )
                st.caption(
                    "Each mini pie chart shows the probability split across the 5 alert levels "
                    "derived from the model's p10 to p90 forecast interval (solid circle for "
                    f"deterministic GR6J or Observed). {ref_note} Not official decrees."
                    f"{vig_note} Click any station marker to jump straight to its hydrograph below."
                )
            else:
                if color_mode == "gain":
                    legend_pairs = [
                        ("Ensemble +0.15+", "#16A34A"),
                        ("Ensemble 0 to +0.15", "#4ADE80"),
                        ("GR6J 0 to 0.05", "#FACC15"),
                        ("GR6J +0.05+", "#EF4444"),
                    ]
                    legend_note = "Quantile Ensemble KGE minus open loop GR6J KGE"
                elif color_mode == "low_kge":
                    legend_pairs = [
                        ("0.70+", "#22C55E"),
                        ("0.40 to 0.70", "#38BDF8"),
                        ("0.00 to 0.40", "#F59E0B"),
                        ("Below 0.00", "#EF4444"),
                    ]
                    legend_note = "Quantile Ensemble low flow KGE"
                else:
                    legend_pairs = list(REGIME_COLORS.items())
                    legend_note = "click any dot to inspect"

                legend_items = [
                    (
                        "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:14px;'>"
                        f"<span style='width:9px;height:9px;border-radius:50%;background:{color};"
                        "border:1px solid #0f172a;display:inline-block;'></span>"
                        f"{label}</span>"
                    )
                    for label, color in legend_pairs
                ]
                st.markdown(
                    "<div style='font-size:12px;margin:2px 0 8px 0;display:flex;flex-wrap:wrap;row-gap:4px;'>"
                    + "".join(legend_items)
                    + f"<span style='opacity:0.75;'>{legend_note}</span></div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<div id='station-curve-anchor'></div>", unsafe_allow_html=True)
        selected_id = st.selectbox(
            "Select a station to inspect",
            options=station_ids,
            format_func=lambda sid: (
                f"{map_stations_by_id[sid]['name']} "
                f"({REGIME_LABELS.get(map_stations_by_id[sid]['regime'], map_stations_by_id[sid]['regime'])}"
                f" · {sid})"
            ),
            key="benchmark_station_select",
        )
        meta = map_stations_by_id[selected_id]
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Area (km²)", f"{meta['area_km2']:.0f}", border=True)
        a2.metric("Elev. (m)", f"{meta['elev_median_m']:.0f}", border=True)
        a3.metric("Snow", f"{meta['snow_frac']:.0%}", border=True)
        a4.metric("Karst", f"{meta['karst_frac']:.0%}", border=True)
        a5.metric("BFI", f"{meta['bfi']:.2f}", border=True)

        if use_live_source and live_payload is not None:
            if selected_id in bench_station_ids and chosen_lead_map <= 14:
                agr = _compute_neural_physical_agreement(
                    live_payload, stations, chosen_lead_map, threshold_mode
                )
                st_agr = agr["per_station"].get(selected_id) or {}
                if st_agr.get("lstm_flow") is not None and st_agr.get("gr6j_assim_flow") is not None:
                    badge_col = (
                        "#16A34A"
                        if st_agr["status"] == "Full agreement"
                        else ("#F59E0B" if st_agr["status"] == "1 level apart" else "#EF4444")
                    )
                    st.markdown(
                        f"<div style='border:1px solid {badge_col};border-radius:8px;padding:8px 12px;"
                        "margin:6px 0 10px 0;font-size:13px;background:rgba(15,23,42,0.55);'>"
                        f"<b>Neural vs Physical (+{agr['lead_day']}d): "
                        f"<span style='color:{badge_col};'>{st_agr['status']}</span></b> · "
                        f"Regional LSTM: <b>{float(st_agr['lstm_flow']):.2f} m³/s</b> ({st_agr['lstm_level']}) · "
                        f"GR6J assim.: <b>{float(st_agr['gr6j_assim_flow']):.2f} m³/s</b> ({st_agr['gr6j_assim_level']}) · "
                        f"30 basin consensus: {agr['exact']}/{agr['total']} exact, {agr['close']} within 1 level, "
                        f"{agr['divergent']} divergent</div>",
                        unsafe_allow_html=True,
                    )
            if meta.get("country") in ("UK", "DE"):
                eu_rec = ((live_eu_payload or {}).get("stations") or {}).get(selected_id) or {}
                h_days = int(eu_rec.get("history_days") or 0)
                if meta.get("country") == "UK":
                    st.caption(
                        f"Live England gauge via UK Environment Agency Hydrology API "
                        f"(Pan European Regional LSTM EU, {h_days}d recent observed flow)."
                    )
                else:
                    st.caption(
                        f"Live Germany gauge via PEGELONLINE federal waterways API "
                        f"(Pan European Regional LSTM EU, rolling {h_days}/180d flow history accumulated daily; "
                        "proxy thresholds until a full seasonal record builds)."
                    )
            _render_live_station_hydrograph(
                selected_id,
                live_payload,
                station_meta=meta,
                live_90d_payload=live_90d_payload,
            )
        elif (not use_live_source) and selected_id in extra_bt_ids and extra_bt_payload is not None:
            _render_extra_backtest_hydrograph(selected_id, extra_bt_payload, meta)
        elif not use_live_source and bt_90d_payload is not None and selected_id in bench_station_ids:
            default_bt_hz = "90 day ESP" if chosen_map_model == SEASONAL_90D_BT_KEY else "14 day NWP"
            col_bh, col_bt = st.columns([2.0, 1.5])
            with col_bh:
                st.subheader("Backtest hydrograph", anchor=False)
            with col_bt:
                bt_hz = (
                    st.segmented_control(
                        "Backtest horizon",
                        ["14 day NWP", "90 day ESP"],
                        default=default_bt_hz,
                        label_visibility="collapsed",
                        key="bt_hydro_horizon_toggle",
                    )
                    or default_bt_hz
                )
            if bt_hz == "90 day ESP":
                _render_backtest_90d_hydrograph(
                    selected_id,
                    bt_90d_payload,
                    chosen_issue,
                    station_meta=meta,
                    show_heading=False,
                    show_issue_picker=(chosen_map_model != SEASONAL_90D_BT_KEY),
                )
            elif hydro_df is not None:
                _render_station_hydrograph(
                    selected_id, hydro_df, station_meta=meta, show_heading=False
                )
        elif hydro_df is not None:
            _render_station_hydrograph(selected_id, hydro_df, station_meta=meta)

        if st.session_state.pop("_scroll_to_station_curve", False):
            nonce = int(st.session_state.get("_scroll_nonce", 0))
            components.html(
                f"""<!-- scroll-{nonce} -->
                <script>
                (function() {{
                  setTimeout(function() {{
                    try {{
                      var el = window.parent.document.getElementById('station-curve-anchor');
                      if (el) {{
                        el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
                      }}
                    }} catch (e) {{}}
                  }}, 80);
                }})();
                </script>
                """,
                height=0,
            )

        if selected_id not in bench_station_ids:
            if (not use_live_source) and selected_id in extra_bt_ids:
                st.caption(
                    f"Out of sample backtest cohort: **{meta.get('cohort', 'Zero shot')}**. "
                    "Only the 30 core French stations include all 9 model families and FDC comparisons."
                )
            else:
                st.info(
                    "This station is forecasted live via spatial zero shot Regional LSTM "
                    "using CAMELS-FR catchment attributes and live Hub'Eau flow. "
                    "It was not part of the 30 basin 2022 to 2025 offline benchmark."
                )
        else:
            st.subheader("Station metrics and KGE comparison", anchor=False)
            station_selected = _render_model_tickboxes("station_show")
            if not station_selected:
                st.info("Tick at least one model above to display the station comparison.")
            else:
                st_df = mode_df[(mode_df["station_id"] == selected_id) & (mode_df["model"].isin(station_selected))].copy()
                st_df["order"] = st_df["model"].map({m: i for i, m in enumerate(station_selected)})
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

                model_domain = [MODEL_LABELS[m] for m in station_selected]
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
                    .properties(height=max(120, 30 * len(station_selected)))
                )
                st.altair_chart(st_chart, width="stretch")

            if hydro_diag is not None:
                _render_station_fdc(selected_id, hydro_diag)
