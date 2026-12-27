"""Unit tests for multi basin hydro features, protocol, and evaluation metrics."""

from __future__ import annotations

import math
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd

from benchmark.multi_basin.metrics import (
    coverage_80,
    evaluate_forecasts,
    kge,
    log_nse,
    mae,
    nse,
    peak_timing_error,
    pinball_loss,
    quantile_crps,
    rmse,
)
from benchmark.multi_basin import protocol
from benchmark.multi_basin.protocol import (
    HORIZON,
    ISSUE_FREQ_DAYS,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    WARMUP_START,
    issue_dates,
    val_issue_dates,
)
from model.hydro.features import (
    STATIC_FEATURE_NAMES,
    build_dynamic_features,
    elevation_snow_model,
    extract_static_vector,
)


def test_elevation_snow_model_mass_balance_and_nan_handling():
    dates = pd.date_range("2020-01-01", periods=180, freq="D")
    rng = np.random.default_rng(42)
    precip = rng.gamma(shape=1.5, scale=4.0, size=len(dates))
    precip[10] = np.nan
    precip[55] = np.nan
    temp = -8.0 + 20.0 * np.sin(np.linspace(0.0, np.pi, len(dates)))
    temp[20] = np.nan
    hypso = np.linspace(400.0, 2200.0, 101)

    out = elevation_snow_model(dates, precip, temp, hypso)
    assert list(out.columns) == [
        "liquid_precip_mm",
        "snow_precip_mm",
        "snowmelt_mm",
        "effective_precip_mm",
        "snowpack_mm",
    ]
    assert not out.isna().any().any()

    clean_precip = np.where(np.isfinite(precip), precip, 0.0)
    assert np.allclose(
        out["liquid_precip_mm"] + out["snow_precip_mm"],
        clean_precip,
        atol=1e-12,
    )
    total_p = float(clean_precip.sum())
    total_eff = float(out["effective_precip_mm"].sum())
    final_pack = float(out["snowpack_mm"].iloc[-1])
    assert abs(total_p - (total_eff + final_pack)) < 1e-9


def test_elevation_snow_model_cold_accumulation_and_warm_melt():
    dates = pd.date_range("2020-01-01", periods=20, freq="D")
    precip = np.array([10.0] * 10 + [0.0] * 10)
    temp = np.array([-6.0] * 10 + [10.0] * 10)
    hypso = np.array([500.0, 1000.0, 1500.0])

    out = elevation_snow_model(dates, precip, temp, hypso)
    assert out["snowpack_mm"].iloc[9] > 95.0
    assert out["effective_precip_mm"].iloc[:10].sum() == 0.0
    assert out["snowmelt_mm"].iloc[10:].sum() > 90.0
    assert out["snowpack_mm"].iloc[-1] < out["snowpack_mm"].iloc[9]
    assert out["effective_precip_mm"].iloc[10:].sum() > out["liquid_precip_mm"].iloc[10:].sum()


def test_elevation_snow_model_degenerate_hypsometry():
    dates = pd.date_range("2020-06-01", periods=5, freq="D")
    precip = np.array([5.0, 0.0, 2.0, 0.0, 1.0])
    temp = np.array([15.0, 16.0, 14.0, 17.0, 15.0])

    empty_out = elevation_snow_model(dates, precip, temp, [])
    one_out = elevation_snow_model(dates, precip, temp, [1000.0])
    assert np.allclose(empty_out["effective_precip_mm"], precip)
    assert np.allclose(one_out["effective_precip_mm"], precip)


def test_build_dynamic_features_columns_no_nans_and_no_dayofyear_warning():
    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    df = pd.DataFrame(
        {
            "precip_obs": np.linspace(0.0, 10.0, 60),
            "temp_obs": 5.0 + 10.0 * np.sin(np.linspace(0.0, 2.0, 60)),
        },
        index=dates,
    )
    df.iloc[5, df.columns.get_loc("precip_obs")] = np.nan
    df.iloc[12, df.columns.get_loc("temp_obs")] = np.nan
    hypso = np.linspace(300.0, 1500.0, 101)
    upstream = pd.Series(np.linspace(1.0, 20.0, 60), index=dates)
    upstream.iloc[:5] = np.nan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        feats = build_dynamic_features(df, hypso, 46.5, upstream_flow=upstream)

    for w in caught:
        assert "dayofyear" not in str(w.message).lower()

    expected_cols = {
        "precip_mm",
        "temp_c",
        "pet_mm",
        "liquid_precip_mm",
        "snow_precip_mm",
        "snowmelt_mm",
        "effective_precip_mm",
        "snowpack_mm",
        "water_balance_mm",
        "ema7",
        "ema30",
        "ema90",
        "ema180",
        "sin_doy",
        "cos_doy",
        "upstream_flow_norm",
        "has_upstream",
    }
    assert expected_cols.issubset(feats.columns)
    assert not feats.isna().any().any()
    assert feats["has_upstream"].iloc[:5].sum() == 0.0
    assert feats["has_upstream"].iloc[5:].sum() == 55.0
    assert feats["upstream_flow_norm"].iloc[0] == 0.0
    assert feats["sin_doy"].between(-1.0, 1.0).all()
    assert feats["cos_doy"].between(-1.0, 1.0).all()

    no_up = build_dynamic_features(df, hypso, 46.5)
    assert (no_up["has_upstream"] == 0.0).all()
    assert (no_up["upstream_flow_norm"] == 0.0).all()
    assert not no_up.isna().any().any()


def test_extract_static_vector_shape_and_finite_defaults():
    meta = {
        "area_km2": 250.0,
        "lat": 45.2,
        "lon": float("nan"),
        "elev_median_m": 600.0,
        "forest_frac": 0.4,
        "q_mean_train": 12.5,
    }
    vec = extract_static_vector(meta)
    assert vec.shape == (len(STATIC_FEATURE_NAMES),)
    assert vec.dtype == np.float64
    assert np.all(np.isfinite(vec))
    assert math.isclose(vec[0], math.log1p(250.0))
    assert vec[STATIC_FEATURE_NAMES.index("lon")] == 0.0
    assert vec[STATIC_FEATURE_NAMES.index("karst_frac")] == 0.0

    neg_vec = extract_static_vector({"area_km2": -10.0})
    assert neg_vec[0] == 0.0
    assert np.all(np.isfinite(neg_vec))


def test_protocol_chronological_splits_and_non_overlapping_windows():
    assert WARMUP_START < TRAIN_START < TRAIN_END < VAL_START < VAL_END < TEST_START < TEST_END

    val_dates = val_issue_dates()
    test_dates = protocol.test_issue_dates()
    assert len(val_dates) > 0
    assert len(test_dates) > 0

    for issued_list, start_str, end_str in [
        (val_dates, VAL_START, VAL_END),
        (test_dates, TEST_START, TEST_END),
    ]:
        start_d = date.fromisoformat(start_str)
        end_d = date.fromisoformat(end_str)
        prev_win_end = None
        for d in issued_list:
            win_start = d + timedelta(days=1)
            win_end = d + timedelta(days=HORIZON)
            assert d >= start_d
            assert win_start > start_d
            assert win_end <= end_d
            if prev_win_end is not None:
                assert win_start > prev_win_end
            prev_win_end = win_end

    assert max(val_dates) + timedelta(days=HORIZON) < min(test_dates)
    custom = issue_dates("2023-01-01", "2023-01-31", horizon=HORIZON, step_days=ISSUE_FREQ_DAYS)
    assert custom == [date(2023, 1, 1), date(2023, 1, 15)]


def test_metrics_perfect_biased_stratified_and_peak_timing():
    obs = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 4.0, 1.5, 3.0])
    assert math.isclose(mae(obs, obs), 0.0)
    assert math.isclose(rmse(obs, obs), 0.0)
    assert math.isclose(kge(obs, obs), 1.0)
    assert math.isclose(nse(obs, obs), 1.0)
    assert math.isclose(log_nse(obs, obs), 1.0)
    assert math.isclose(pinball_loss(obs, obs, 0.5), 0.0)
    assert math.isclose(quantile_crps(obs, obs, obs, obs), 0.0)
    assert math.isclose(coverage_80(obs, obs, obs), 1.0)

    biased = obs + 2.0
    assert math.isclose(mae(obs, biased), 2.0)
    assert math.isclose(rmse(obs, biased), 2.0)
    assert kge(obs, biased) < 1.0
    assert nse(obs, biased) < 1.0

    const_obs = np.array([5.0, 5.0, 5.0])
    assert math.isnan(kge(const_obs, const_obs))
    assert math.isnan(nse(const_obs, const_obs))
    assert math.isnan(log_nse(np.array([1.0]), np.array([1.0])))

    obs_nan = np.array([1.0, np.nan, 3.0, 5.0])
    sim_nan = np.array([1.0, 2.0, np.nan, 5.0])
    assert math.isclose(mae(obs_nan, sim_nan), 0.0)

    # Stratified evaluation on 1D arrays
    res = evaluate_forecasts(obs, obs - 1.0, obs, obs + 1.0, q20=2.0, q90=9.0)
    assert res["n_obs"] == 8.0
    assert res["low_n"] == 2.0
    assert res["high_n"] == 2.0
    assert math.isclose(res["kge"], 1.0)
    assert math.isclose(res["nse"], 1.0)
    assert math.isclose(res["log_nse"], 1.0)
    assert math.isclose(res["coverage_80"], 1.0)
    assert math.isclose(res["low_mae"], 0.0)
    assert math.isclose(res["high_mae"], 0.0)
    assert "peak_timing_mae_days" not in res

    # Peak timing error and 2D evaluate_forecasts
    assert math.isclose(peak_timing_error([1.0, 5.0, 2.0], [1.0, 2.0, 5.0]), 1.0)
    assert math.isnan(peak_timing_error([np.nan, np.nan], [1.0, 2.0]))

    obs_2d = np.array([
        [1.0, 2.0, 10.0, 3.0],
        [2.0, 8.0, 4.0, 1.0],
        [np.nan, np.nan, np.nan, np.nan],
    ])
    sim_2d = np.array([
        [1.0, 10.0, 2.0, 3.0],  # peak error = 1 day
        [2.0, 4.0, 6.0, 9.0],   # peak error = 2 days
        [1.0, 2.0, 3.0, 4.0],   # ignored all NaN window
    ])
    res_2d = evaluate_forecasts(
        obs_2d,
        sim_2d - 1.0,
        sim_2d,
        sim_2d + 1.0,
        q20=2.0,
        q90=7.0,
    )
    assert res_2d["n_obs"] == 8.0
    assert math.isclose(res_2d["peak_timing_mae_days"], 1.5)


def test_forecast_timestral_hydro_zeroshot_log_and_covariates():
    from benchmark.multi_basin.baselines import (
        HYDRO_COV_COLS,
        LOG_EPS,
        forecast_timestral_hydro_zeroshot,
    )

    idx = pd.date_range("2022-01-01", periods=60, freq="D")
    df = pd.DataFrame(
        {
            "flow_m3s": np.linspace(1.0, 10.0, len(idx)),
            "precip_obs": np.full(len(idx), 2.5),
            "temp_obs": np.full(len(idx), 8.0),
            "precip_nwp": np.full(len(idx), 3.0),
            "temp_nwp": np.full(len(idx), 9.0),
        },
        index=idx,
    )
    meta = {
        "q_mean_train": 5.0,
        "lat": 45.5,
        "hypso": [500.0, 1000.0, 1500.0],
    }
    captured: dict[str, object] = {}

    class FakeForecast:
        def quantile(self, q: float) -> np.ndarray:
            val = math.log(5.0 / 5.0 + LOG_EPS) + (q - 0.5) * 0.2
            return np.full((1, 14), val, dtype=np.float64)

    class FakeModel:
        def forecast(self, y_batch, prediction_length=14, known_covariates=None):
            captured["y_shape"] = y_batch.shape
            captured["y_last"] = float(y_batch[0, 0, -1])
            captured["cov_shape"] = known_covariates.shape
            captured["horizon"] = prediction_length
            return FakeForecast()

    issue = [date(2022, 2, 10)]
    out = forecast_timestral_hydro_zeroshot(
        df,
        meta,
        issue,
        horizon=14,
        weather_mode="nwp",
        context_days=30,
        log_transform=True,
        hydro_covariates=True,
        model=FakeModel(),
    )
    assert captured["y_shape"] == (1, 1, 30)
    assert captured["cov_shape"] == (1, len(HYDRO_COV_COLS), 30 + 14)
    assert captured["horizon"] == 14
    expected_y_last = math.log(df.loc["2022-02-10", "flow_m3s"] / 5.0 + LOG_EPS)
    assert math.isclose(float(captured["y_last"]), expected_y_last, rel_tol=1e-6)
    assert np.allclose(out["p50"], 5.0, atol=1e-4)
    assert np.all(out["p10"] <= out["p50"])
    assert np.all(out["p50"] <= out["p90"])
    assert np.all(out["p10"] >= 0.0)
