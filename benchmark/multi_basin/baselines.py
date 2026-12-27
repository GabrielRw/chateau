"""Baseline forecasters (GR6J-CemaNeige open loop, assimilated, and zero shot Timestral 28M)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmark import gr6j_cemaneige as gr

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "models_cache"


def _gr6j_cache_path(station_id: str) -> Path:
    return CACHE_DIR / f"mb_gr6j_{station_id}.json"


def _fit_assimilation_tau(obs_train: np.ndarray, sim_train: np.ndarray, warmup: int) -> float:
    """Fit exponential residual decay tau (days) strictly on training residuals."""
    err = obs_train[warmup:] - sim_train[warmup:]
    err = np.where(np.isfinite(err), err, 0.0)
    if len(err) < 20:
        return 3.0
    var = float(np.dot(err, err))
    if var <= 1e-12:
        return 2.0
    # Lag 1 autocorrelation estimates exp(-1 / tau).
    r1 = float(np.dot(err[:-1], err[1:]) / var)
    r1 = min(max(r1, 0.05), 0.96)
    return float(np.clip(-1.0 / np.log(r1), 0.5, 21.0))


def calibrate_gr6j_train(
    df: pd.DataFrame,
    meta: dict[str, Any],
    *,
    warmup_start: str = "2011-01-01",
    train_start: str = "2012-01-01",
    train_end: str = "2019-12-31",
    maxiter: int = 80,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Calibrate GR6J-CemaNeige strictly on 2012 to 2019 (2011 warmup)."""
    path = _gr6j_cache_path(meta["station_id"])
    if use_cache and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    sub = df.loc[warmup_start:train_end].copy()
    p = sub["precip_obs"].interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=float)
    t = sub["temp_obs"].interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=float)
    hypso = meta.get("hypso") or [float(meta.get("elev_median_m", 200.0))] * 101
    if len(hypso) != 101:
        hypso = [float(meta.get("elev_median_m", 200.0))] * 101
    forcing = gr.forcing(sub.index, p, t, np.asarray(hypso, dtype=float), float(meta["lat"]))
    warmup = int((sub.index < pd.Timestamp(train_start)).sum())
    area = max(float(meta["area_km2"]), 1e-3)
    q_mm = sub["flow_m3s"].to_numpy(dtype=float) * 86.4 / area

    params, kge_val = gr.calibrate(forcing, q_mm, warmup, maxiter=maxiter)
    sim_m3s = gr.simulate(params, forcing) / (86.4 / area)
    tau = _fit_assimilation_tau(sub["flow_m3s"].to_numpy(dtype=float), sim_m3s, warmup)

    out = {
        "station_id": meta["station_id"],
        "params": [float(v) for v in params],
        "calib_kge": float(kge_val),
        "mean_an_solid": [float(v) for v in forcing["mean_an_solid"]],
        "tau_days": tau,
        "train_start": train_start,
        "train_end": train_end,
    }
    CACHE_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def forecast_gr6j(
    df: pd.DataFrame,
    meta: dict[str, Any],
    params_dict: dict[str, Any],
    issue_dates: list[date],
    horizon: int = 14,
    *,
    weather_mode: str = "nwp",
    assimilate: bool = False,
) -> dict[str, np.ndarray]:
    """Run GR6J-CemaNeige over every issue date using observed history and nwp or observed future weather."""
    area = max(float(meta["area_km2"]), 1e-3)
    factor = 86.4 / area
    hypso = meta.get("hypso") or [float(meta.get("elev_median_m", 200.0))] * 101
    if len(hypso) != 101:
        hypso = [float(meta.get("elev_median_m", 200.0))] * 101
    hypso_arr = np.asarray(hypso, dtype=float)
    params = np.asarray(params_dict["params"], dtype=float)
    mean_an_solid = np.asarray(params_dict["mean_an_solid"], dtype=float)
    tau = float(params_dict.get("tau_days", 3.0))

    # Open loop observed simulation provides the warm state up to each issue date cleanly.
    p_all = df["precip_obs"].interpolate(limit_direction="both").fillna(0.0)
    t_all = df["temp_obs"].interpolate(limit_direction="both").fillna(0.0)
    obs_forcing = gr.forcing(df.index, p_all.to_numpy(dtype=float), t_all.to_numpy(dtype=float), hypso_arr, float(meta["lat"]))
    obs_forcing["mean_an_solid"] = mean_an_solid
    sim_obs_all = pd.Series(gr.simulate(params, obs_forcing) / factor, index=df.index)

    n = len(issue_dates)
    out = np.full((n, horizon), np.nan, dtype=float)
    leads = np.arange(1, horizon + 1, dtype=float)

    for i, issued in enumerate(issue_dates):
        t0 = pd.Timestamp(issued)
        fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")
        if weather_mode == "observed":
            preds = sim_obs_all.reindex(fut_idx).to_numpy(dtype=float)
        else:
            # Replace only the horizon days with archived NWP weather (falling back to obs only if missing on warm history).
            sub_idx = pd.date_range(df.index[0], fut_idx[-1], freq="D")
            p_sub = p_all.reindex(sub_idx).copy()
            t_sub = t_all.reindex(sub_idx).copy()
            p_nwp = df["precip_nwp"].reindex(fut_idx)
            t_nwp = df["temp_nwp"].reindex(fut_idx)
            if p_nwp.isna().any() or t_nwp.isna().any():
                continue
            p_sub.loc[fut_idx] = p_nwp.to_numpy(dtype=float)
            t_sub.loc[fut_idx] = t_nwp.to_numpy(dtype=float)
            f_sub = gr.forcing(sub_idx, p_sub.to_numpy(dtype=float), t_sub.to_numpy(dtype=float), hypso_arr, float(meta["lat"]))
            f_sub["mean_an_solid"] = mean_an_solid
            sim_sub = gr.simulate(params, f_sub) / factor
            preds = sim_sub[-horizon:]

        if assimilate:
            q0_obs = df["flow_m3s"].get(t0, np.nan)
            q0_sim = sim_obs_all.get(t0, np.nan)
            if np.isfinite(q0_obs) and np.isfinite(q0_sim):
                preds = np.maximum(preds + (float(q0_obs) - float(q0_sim)) * np.exp(-leads / tau), 0.0)
        out[i] = np.clip(preds, 0.0, None)

    return {"p10": out, "p50": out, "p90": out}


def forecast_timestral_zeroshot(
    df: pd.DataFrame,
    issue_dates: list[date],
    horizon: int = 14,
    *,
    weather_mode: str = "nwp",
    context_days: int = 2048,
    batch_size: int = 16,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Run pinned Timestral-28M zero shot on the exact same issue dates and weather inputs."""
    from timestral import TimestralForecaster
    from model.features import MODEL_REVISION, checkpoint

    model = TimestralForecaster.from_pretrained(checkpoint(), device=device, revision=MODEL_REVISION)
    n = len(issue_dates)
    out = {k: np.full((n, horizon), np.nan, dtype=float) for k in ("p10", "p50", "p90")}

    valid_idx: list[int] = []
    ctx_list: list[np.ndarray] = []
    cov_list: list[np.ndarray] = []

    p_obs = df["precip_obs"].interpolate(limit_direction="both").fillna(0.0)
    t_obs = df["temp_obs"].interpolate(limit_direction="both").fillna(0.0)

    for i, issued in enumerate(issue_dates):
        t0 = pd.Timestamp(issued)
        ctx_idx = pd.date_range(t0 - pd.Timedelta(days=context_days - 1), t0, freq="D")
        fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")
        flow_ctx = df["flow_m3s"].reindex(ctx_idx).to_numpy(dtype=np.float64)
        if np.isnan(flow_ctx).all():
            continue

        if weather_mode == "observed":
            p_fut = p_obs.reindex(fut_idx).to_numpy(dtype=np.float64)
            t_fut = t_obs.reindex(fut_idx).to_numpy(dtype=np.float64)
        elif weather_mode == "nwp":
            p_nwp = df["precip_nwp"].reindex(fut_idx)
            t_nwp = df["temp_nwp"].reindex(fut_idx)
            if p_nwp.isna().any() or t_nwp.isna().any():
                continue
            p_fut = p_nwp.to_numpy(dtype=np.float64)
            t_fut = t_nwp.to_numpy(dtype=np.float64)
        else:
            p_fut = t_fut = None

        ctx_list.append(flow_ctx)
        if p_fut is not None and t_fut is not None:
            p_full = np.concatenate([p_obs.reindex(ctx_idx).to_numpy(dtype=np.float64), p_fut])
            t_full = np.concatenate([t_obs.reindex(ctx_idx).to_numpy(dtype=np.float64), t_fut])
            cov_list.append(np.stack([p_full, t_full]))
        valid_idx.append(i)

    for start in range(0, len(valid_idx), batch_size):
        sl = slice(start, start + batch_size)
        y_batch = np.stack(ctx_list[sl])[:, None].copy()
        kwargs: dict[str, Any] = {"prediction_length": horizon}
        if cov_list:
            kwargs["known_covariates"] = np.stack(cov_list[sl]).copy()
        fc = model.forecast(y_batch, **kwargs)
        for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            vals = np.clip(np.asarray(fc.quantile(q)).reshape(-1, horizon), 0.0, None)
            for j, orig_i in enumerate(valid_idx[sl]):
                out[k][orig_i] = vals[j]
    return out


HYDRO_COV_COLS: tuple[str, ...] = (
    "effective_precip_mm",
    "snowmelt_mm",
    "water_balance_mm",
    "ema30",
    "pet_mm",
)
LOG_EPS = 0.01


def forecast_timestral_hydro_zeroshot(
    df: pd.DataFrame,
    meta: dict[str, Any],
    issue_dates: list[date],
    horizon: int = 14,
    *,
    weather_mode: str = "nwp",
    context_days: int = 1024,
    batch_size: int = 16,
    device: str = "cpu",
    log_transform: bool = True,
    hydro_covariates: bool = True,
    model: Any = None,
) -> dict[str, np.ndarray]:
    """Run pinned Timestral-28M zero shot with optional log flow scaling and hydro covariates."""
    from model.hydro.features import build_dynamic_features

    if model is None:
        from timestral import TimestralForecaster
        from model.features import MODEL_REVISION, checkpoint

        model = TimestralForecaster.from_pretrained(
            checkpoint(), device=device, revision=MODEL_REVISION
        )

    n = len(issue_dates)
    out = {k: np.full((n, horizon), np.nan, dtype=float) for k in ("p10", "p50", "p90")}

    q_mean = max(float(meta.get("q_mean_train") or 1.0), 1e-4)
    p_obs = df["precip_obs"].interpolate(limit_direction="both").fillna(0.0)
    t_obs = df["temp_obs"].interpolate(limit_direction="both").fillna(0.0)

    hydro_obs_df = None
    hydro_nwp_df = None
    if hydro_covariates:
        hypso = meta.get("hypso") or []
        lat = float(meta["lat"])
        raw_obs = pd.DataFrame({"precip_mm": p_obs, "temp_c": t_obs}, index=df.index)
        hydro_obs_df = build_dynamic_features(raw_obs, hypso, lat)
        if weather_mode == "nwp":
            p_nwp_full = df["precip_nwp"].combine_first(p_obs)
            t_nwp_full = df["temp_nwp"].combine_first(t_obs)
            raw_nwp = pd.DataFrame({"precip_mm": p_nwp_full, "temp_c": t_nwp_full}, index=df.index)
            hydro_nwp_df = build_dynamic_features(raw_nwp, hypso, lat)

    valid_idx: list[int] = []
    ctx_list: list[np.ndarray] = []
    cov_list: list[np.ndarray] = []

    for i, issued in enumerate(issue_dates):
        t0 = pd.Timestamp(issued)
        ctx_idx = pd.date_range(t0 - pd.Timedelta(days=context_days - 1), t0, freq="D")
        fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon, freq="D")
        flow_ctx = df["flow_m3s"].reindex(ctx_idx).to_numpy(dtype=np.float64)
        if np.isnan(flow_ctx).all():
            continue

        if weather_mode == "nwp":
            if df["precip_nwp"].reindex(fut_idx).isna().any() or df["temp_nwp"].reindex(fut_idx).isna().any():
                continue

        if log_transform:
            y_ctx = np.where(
                np.isfinite(flow_ctx),
                np.log(np.maximum(flow_ctx, 0.0) / q_mean + LOG_EPS),
                np.nan,
            )
        else:
            y_ctx = flow_ctx

        if hydro_covariates:
            assert hydro_obs_df is not None
            fut_source = hydro_nwp_df if weather_mode == "nwp" else hydro_obs_df
            assert fut_source is not None
            past_mat = hydro_obs_df.loc[:, list(HYDRO_COV_COLS)].reindex(ctx_idx).fillna(0.0).to_numpy(dtype=np.float64)
            fut_mat = fut_source.loc[:, list(HYDRO_COV_COLS)].reindex(fut_idx).fillna(0.0).to_numpy(dtype=np.float64)
            cov_mat = np.concatenate([past_mat, fut_mat], axis=0).T
        else:
            p_past = p_obs.reindex(ctx_idx).to_numpy(dtype=np.float64)
            t_past = t_obs.reindex(ctx_idx).to_numpy(dtype=np.float64)
            if weather_mode == "observed":
                p_fut = p_obs.reindex(fut_idx).to_numpy(dtype=np.float64)
                t_fut = t_obs.reindex(fut_idx).to_numpy(dtype=np.float64)
            else:
                p_fut = df["precip_nwp"].reindex(fut_idx).to_numpy(dtype=np.float64)
                t_fut = df["temp_nwp"].reindex(fut_idx).to_numpy(dtype=np.float64)
            cov_mat = np.stack([np.concatenate([p_past, p_fut]), np.concatenate([t_past, t_fut])])

        ctx_list.append(y_ctx)
        cov_list.append(cov_mat)
        valid_idx.append(i)

    for start in range(0, len(valid_idx), batch_size):
        sl = slice(start, start + batch_size)
        y_batch = np.stack(ctx_list[sl])[:, None].copy()
        kwargs: dict[str, Any] = {
            "prediction_length": horizon,
            "known_covariates": np.stack(cov_list[sl]).copy(),
        }
        fc = model.forecast(y_batch, **kwargs)
        for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            raw_vals = np.asarray(fc.quantile(q)).reshape(-1, horizon)
            if log_transform:
                vals = np.maximum((np.exp(np.clip(raw_vals, -10.0, 12.0)) - LOG_EPS) * q_mean, 0.0)
            else:
                vals = np.clip(raw_vals, 0.0, None)
            for j, orig_i in enumerate(valid_idx[sl]):
                out[k][orig_i] = vals[j]
    return out
