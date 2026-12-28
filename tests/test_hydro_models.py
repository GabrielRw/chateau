"""Fast CPU synthetic unit tests for hydrological models and workflow adapter."""

from __future__ import annotations

import ast
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "streamlit_app"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from copilot import fakes, rules, workflow  # noqa: E402
from copilot.ports import LLMResponse, ToolCall  # noqa: E402
from model.hydro.adapter import to_forecast_record  # noqa: E402
from model.hydro.hybrid_residual import (  # noqa: E402
    HybridResidualForecaster,
    build_tabular_samples,
    from_log_norm,
    to_log_norm,
)
from model.hydro.regional_lstm import RegionalLSTMForecaster  # noqa: E402
from model.hydro.timestral_adapter import (  # noqa: E402
    TimestralHydroAdapter,
    build_timestral_adapter_samples,
)


def _make_synthetic_hybrid_data(
    n_windows: int,
    horizon: int = 14,
    n_dyn: int = 4,
    n_static: int = 6,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    q_mean = rng.uniform(5.0, 25.0, size=n_windows)
    base_at_t0 = q_mean * rng.uniform(0.4, 1.8, size=n_windows)
    obs_at_t0 = base_at_t0 * rng.uniform(0.85, 1.15, size=n_windows)
    past7_residual = rng.normal(0.0, 0.2, size=n_windows)
    future_dyn = rng.normal(0.0, 1.0, size=(n_windows, horizon, n_dyn))
    upstream_at_t0 = rng.uniform(0.0, 2.0, size=n_windows)
    static_vec = rng.normal(0.0, 1.0, size=(n_windows, n_static))

    base_pred = np.maximum(
        base_at_t0[:, None] * (1.0 + 0.08 * future_dyn[:, :, 0]),
        0.05,
    )
    y_true = np.maximum(
        base_pred * np.exp(0.15 * future_dyn[:, :, 1] + rng.normal(0.0, 0.1, (n_windows, horizon))),
        0.01,
    )
    samples = build_tabular_samples(
        base_pred=base_pred,
        base_at_t0=base_at_t0,
        obs_at_t0=obs_at_t0,
        past7_residual=past7_residual,
        future_dyn=future_dyn,
        upstream_at_t0=upstream_at_t0,
        static_vec=static_vec,
        q_mean=q_mean,
        y_true=y_true,
    )
    return samples, {"y_true": y_true, "base_pred": base_pred, "q_mean": q_mean}


def _make_synthetic_timestral_data(
    n_windows: int,
    horizon: int = 14,
    n_dyn: int = 4,
    n_static: int = 6,
    seed: int = 11,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_mean = rng.uniform(4.0, 20.0, size=n_windows)
    obs_at_t0 = q_mean * rng.uniform(0.5, 1.5, size=n_windows)
    future_dyn = rng.normal(0.0, 1.0, size=(n_windows, horizon, n_dyn))
    upstream_at_t0 = rng.uniform(0.0, 1.5, size=n_windows)
    static_vec = rng.normal(0.0, 1.0, size=(n_windows, n_static))

    base_p50 = np.maximum(obs_at_t0[:, None] * (1.0 + 0.05 * future_dyn[:, :, 0]), 0.1)
    base_p10 = np.maximum(base_p50 * 0.75, 0.05)
    base_p90 = base_p50 * 1.30
    y_true = np.maximum(
        base_p50 * np.exp(0.12 * future_dyn[:, :, 1] + rng.normal(0.0, 0.08, (n_windows, horizon))),
        0.02,
    )
    return build_timestral_adapter_samples(
        base_p10=base_p10,
        base_p50=base_p50,
        base_p90=base_p90,
        obs_at_t0=obs_at_t0,
        future_dyn=future_dyn,
        upstream_at_t0=upstream_at_t0,
        static_vec=static_vec,
        q_mean=q_mean,
        y_true=y_true,
    )


def test_log_norm_round_trip():
    q = np.array([0.0, 0.5, 4.2, 25.0, 120.0])
    q_mean = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    reconstructed = from_log_norm(to_log_norm(q, q_mean), q_mean)
    assert np.allclose(reconstructed, q, atol=1e-9)


def test_regional_lstm_fit_predict_monotonic(tmp_path: Path):
    horizon = 14
    seq_len = 30
    rng = np.random.default_rng(13)
    dates = pd.date_range("2020-01-01", periods=180, freq="D")

    basin_frames: dict[str, pd.DataFrame] = {}
    basin_metas: dict[str, dict] = {}
    for idx, code in enumerate(("SYN001", "SYN002")):
        precip = rng.gamma(shape=1.2, scale=3.0, size=len(dates))
        temp = 6.0 + 9.0 * np.sin(np.linspace(0.0, 4.0, len(dates)))
        flow = np.maximum(
            5.0 + 2.0 * idx + 1.5 * np.sin(np.linspace(0.0, 8.0, len(dates))),
            0.2,
        )
        basin_frames[code] = pd.DataFrame(
            {
                "precip_obs": precip,
                "temp_obs": temp,
                "precip_nwp": precip,
                "temp_nwp": temp,
                "flow_m3s": flow,
            },
            index=dates,
        )
        basin_metas[code] = {
            "area_km2": 120.0 + 80.0 * idx,
            "lat": 45.5 + idx,
            "lon": 2.0 + idx,
            "elev_median_m": 450.0 + 150.0 * idx,
            "elev_range_m": 300.0,
            "slope_mean": 5.0,
            "aridity": 0.7,
            "forest_frac": 0.4,
            "karst_frac": 0.1,
            "urban_frac": 0.05,
            "q_mean_train": float(np.mean(flow[:120])),
            "q20_train": float(np.quantile(flow[:120], 0.2)),
            "hypso": np.linspace(250.0, 950.0, 11),
        }

    model = RegionalLSTMForecaster(
        hidden_size=16,
        num_layers=1,
        dropout=0.1,
        seq_len=seq_len,
        horizon=horizon,
    )
    summary = model.fit(
        basin_frames,
        basin_metas,
        train_start="2020-02-01",
        train_end="2020-04-30",
        val_start="2020-05-01",
        val_end="2020-06-28",
        seq_len=seq_len,
        horizon=horizon,
        stride_days=5,
        epochs=2,
        batch_size=8,
        device="cpu",
        seed=42,
    )
    assert summary["epochs_run"] == 2
    assert summary["device"] == "cpu"

    issues = [pd.Timestamp("2020-05-05"), pd.Timestamp("2020-05-19"), pd.Timestamp("2020-06-02")]
    preds = model.predict(
        basin_frames["SYN001"],
        basin_metas["SYN001"],
        issues,
        horizon=horizon,
        weather_mode="nwp",
        device="cpu",
    )

    n_windows = len(issues)
    for key in ("p10", "p50", "p90"):
        assert preds[key].shape == (n_windows, horizon)
        assert np.all(np.isfinite(preds[key]))
        assert np.all(preds[key] >= 0.0)
    assert np.all(preds["p10"] <= preds["p50"])
    assert np.all(preds["p50"] <= preds["p90"])

    ckpt = tmp_path / "regional_lstm.pt"
    model.save(ckpt)
    reloaded = RegionalLSTMForecaster.load(ckpt)
    preds_reloaded = reloaded.predict(
        basin_frames["SYN001"],
        basin_metas["SYN001"],
        issues,
        horizon=horizon,
        weather_mode="nwp",
        device="cpu",
    )
    for key in ("p10", "p50", "p90"):
        assert np.allclose(preds[key], preds_reloaded[key], atol=1e-5)


def test_hybrid_residual_fit_predict_monotonic(tmp_path: Path):
    horizon = 14
    train_samples, _ = _make_synthetic_hybrid_data(12, horizon=horizon, seed=1)
    val_samples, _ = _make_synthetic_hybrid_data(6, horizon=horizon, seed=2)

    forecaster = HybridResidualForecaster(hidden_dims=(32, 32, 16), dropout=0.1)
    summary = forecaster.fit(
        train_samples,
        val_samples,
        epochs=2,
        batch_size=32,
        lr=1.5e-3,
        device="cpu",
        seed=42,
    )
    assert summary["epochs"] == 2
    assert summary["device"] == "cpu"
    assert len(summary["conformal_margin"]) == horizon

    preds = forecaster.predict(val_samples, horizon=horizon, device="cpu")
    for key in ("p10", "p50", "p90"):
        assert preds[key].shape == (6, horizon)
        assert np.all(np.isfinite(preds[key]))
        assert np.all(preds[key] >= 0.0)
    assert np.all(preds["p10"] <= preds["p50"])
    assert np.all(preds["p50"] <= preds["p90"])

    # Verify NaN propagation when X or base_log is non finite.
    nan_samples = {k: v.copy() for k, v in val_samples.items()}
    nan_samples["X"][0, 0] = np.nan
    nan_samples["base_log"][15] = np.nan
    nan_preds = forecaster.predict(nan_samples, horizon=horizon, device="cpu")
    for key in ("p10", "p50", "p90"):
        assert np.isnan(nan_preds[key][0, 0])
        assert np.isnan(nan_preds[key][1, 1])
        assert np.isfinite(nan_preds[key][0, 1])

    ckpt = tmp_path / "hybrid_residual.pt"
    forecaster.save(ckpt)
    loaded = HybridResidualForecaster.load(ckpt)
    preds_loaded = loaded.predict(val_samples, horizon=horizon, device="cpu")
    for key in ("p10", "p50", "p90"):
        assert np.allclose(preds[key], preds_loaded[key], atol=1e-6)


def test_timestral_adapter_fit_predict_monotonic(tmp_path: Path):
    horizon = 14
    train_samples = _make_synthetic_timestral_data(12, horizon=horizon, seed=3)
    val_samples = _make_synthetic_timestral_data(6, horizon=horizon, seed=4)

    adapter = TimestralHydroAdapter(hidden_dims=(32, 32, 16), dropout=0.1)
    summary = adapter.fit(
        train_samples,
        val_samples,
        epochs=2,
        batch_size=32,
        lr=1.5e-3,
        device="cpu",
        seed=42,
    )
    assert summary["epochs"] == 2
    assert summary["device"] == "cpu"

    preds = adapter.predict(val_samples, horizon=horizon, device="cpu")
    for key in ("p10", "p50", "p90"):
        assert preds[key].shape == (6, horizon)
        assert np.all(np.isfinite(preds[key]))
        assert np.all(preds[key] >= 0.0)
    assert np.all(preds["p10"] <= preds["p50"])
    assert np.all(preds["p50"] <= preds["p90"])

    ckpt = tmp_path / "timestral_adapter.pt"
    adapter.save(ckpt)
    loaded = TimestralHydroAdapter.load(ckpt)
    preds_loaded = loaded.predict(val_samples, horizon=horizon, device="cpu")
    for key in ("p10", "p50", "p90"):
        assert np.allclose(preds[key], preds_loaded[key], atol=1e-6)


def test_hydro_forecast_record_runs_in_irrigation_workflow():
    horizon = 14
    start = date(2025, 8, 8)
    target_dates = [(start + timedelta(days=i)).isoformat() for i in range(horizon)]

    p50 = np.linspace(3.1, 2.5, horizon)
    p10 = np.maximum(p50 - 0.3, 0.0)
    p90 = p50 + 0.4
    record = to_forecast_record(
        station_id="A105003001",
        forecast_date="2025-08-07",
        target_dates=target_dates,
        quantiles={"p10": p10, "p50": p50, "p90": p90},
        model_name="hybrid-residual-v1",
        last_observation_date="2025-08-07",
        rain_included=True,
    )
    assert rules.validate_forecast_record(record)
    assert record.model == "hybrid-residual-v1"
    assert record.horizon_days == horizon
    assert record.rain_included is True

    plan = {
        "summary": "The river stays steady. Keep your usual water.",
        "days": [
            {"date": d, "action": "water", "advice": "Water early. Low rain."}
            for d in target_dates
        ],
        "evidence": [
            {
                "date": record.days[0].date,
                "p10": record.days[0].p10,
                "p90": record.days[0].p90,
            }
        ],
        "data_gaps": [],
        "extra_withdrawal_m3": 0,
    }
    responses = [
        LLMResponse(
            content=json.dumps({"specialists": ["data", "forecast_anomaly"], "focus": "Low flow."}),
            prompt_tokens=10,
            completion_tokens=5,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r1", "submit_report", json.dumps({"findings": "No ban.", "risks": []})),),
            prompt_tokens=12,
            completion_tokens=6,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("r2", "submit_report", json.dumps({"findings": "Steady flow.", "risks": []})),),
            prompt_tokens=12,
            completion_tokens=6,
        ),
        LLMResponse(
            content=json.dumps({"concerns": [], "focus": "Stay within baseline."}),
            prompt_tokens=15,
            completion_tokens=8,
        ),
        LLMResponse(
            content=json.dumps(plan),
            prompt_tokens=20,
            completion_tokens=15,
        ),
        LLMResponse(
            content="",
            tool_calls=(ToolCall("s1", "submit_plan", json.dumps(plan)),),
            prompt_tokens=25,
            completion_tokens=18,
        ),
        LLMResponse(
            content=json.dumps(
                {"groundedness": 1, "clarity": 0.9, "no_extra_withdrawal": 1, "reason": "Matches."}
            ),
            prompt_tokens=14,
            completion_tokens=7,
        ),
    ]
    conn = fakes.make_fake_connections(
        responses,
        forecasts=record,
        observations={"unit": "m3/s", "days": [{"date": "2025-08-07", "flow_m3s": 3.2}]},
        anomaly_scores={"meaning": "0 inside p10 to p90", "days": [{"date": "2025-08-07", "score": -0.2}]},
        rain={"source": "fake", "unit": "mm", "days": [{"date": d, "precipitation": 0.0} for d in target_dates]},
        restrictions={"source": "VigiEau", "zones": []},
    )
    draft = workflow.run_irrigation(
        "A105003001",
        {"crop": "Vegetables"},
        conn,
        forecast_record=record,
        retry_delay_s=0.0,
    )
    assert draft["plan_type"] == "water"
    assert draft["status"] == "draft"
    assert draft["forecast_model"] == "hybrid-residual-v1"
    assert draft["horizon_days"] == horizon
    assert draft["forecast_rain_included"] is True
    assert set(draft["checks"].values()) == {1.0}
    assert set(draft["gates"].values()) == {1.0}


def test_model_hydro_has_no_gpl_imports():
    hydro_dir = REPO_ROOT / "model" / "hydro"
    py_files = sorted(hydro_dir.glob("*.py"))
    assert py_files, "Expected Python modules in model/hydro"

    forbidden_prefixes = ("benchmark.gr6j_cemaneige", "airgr", "rpy2")
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if any(name == p or name.startswith(f"{p}.") for p in forbidden_prefixes) or "gr6j_cemaneige" in name:
                        violations.append(f"{path.name}:{node.lineno}: import {name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if any(module == p or module.startswith(f"{p}.") for p in forbidden_prefixes) or "gr6j_cemaneige" in module:
                    violations.append(f"{path.name}:{node.lineno}: from {module} import ...")
    assert not violations, f"Forbidden GPL imports found: {violations}"


def test_timestral_seq_adapter_fit_predict_monotonic():
    from model.hydro import TimestralSeqAdapter

    rng = np.random.default_rng(7)
    n_train, n_val, past_days, horizon = 24, 10, 30, 14
    past_dim, fut_dim = 19, 25

    def make_split(n: int):
        return {
            "past_x": rng.normal(size=(n, past_days, past_dim)).astype(np.float32),
            "fut_x": rng.normal(size=(n, horizon, fut_dim)).astype(np.float32),
            "base_log_p50": rng.normal(loc=0.0, scale=0.4, size=(n, horizon)).astype(np.float32),
            "q_mean": np.full(n, 8.0, dtype=np.float64),
            "y_true_log": rng.normal(loc=0.0, scale=0.4, size=(n, horizon)).astype(np.float32),
        }

    tr, va = make_split(n_train), make_split(n_val)
    adapter = TimestralSeqAdapter(past_hidden=16, seq_hidden=16, num_layers=1, dropout=0.0)
    hist = adapter.fit(
        tr,
        va,
        nwp_noise=True,
        weather_fut_idx=(6, 7),
        precip_fut_idx=(6,),
        temp_fut_idx=(7,),
        epochs=2,
        batch_size=8,
        device="cpu",
        seed=42,
    )
    assert hist["epochs"] == 2
    assert hist["nwp_noise"] is True
    preds = adapter.predict(va, device="cpu")
    for k in ("p10", "p50", "p90"):
        assert preds[k].shape == (n_val, horizon)
        assert np.all(np.isfinite(preds[k]))
        assert np.all(preds[k] >= 0.0)
    assert np.all(preds["p10"] <= preds["p50"])
    assert np.all(preds["p50"] <= preds["p90"])


def test_quantile_ensemble_global_and_per_regime():
    from model.hydro import QuantileEnsemble

    rng = np.random.default_rng(19)
    n_val, horizon = 40, 14
    q_means = np.full(n_val, 10.0)
    regimes = np.array(["alpine"] * 20 + ["oceanic"] * 20)
    y_val = np.maximum(10.0 + rng.normal(0.0, 1.5, size=(n_val, horizon)), 0.1)

    good = {
        "p10": np.maximum(y_val - 0.8 + rng.normal(0.0, 0.15, (n_val, horizon)), 0.05),
        "p50": np.maximum(y_val + rng.normal(0.0, 0.15, (n_val, horizon)), 0.05),
        "p90": np.maximum(y_val + 0.8 + rng.normal(0.0, 0.15, (n_val, horizon)), 0.05),
    }
    noisy = {
        "p10": np.maximum(y_val + rng.normal(0.0, 4.0, (n_val, horizon)) - 0.5, 0.05),
        "p50": np.maximum(y_val + rng.normal(0.0, 4.0, (n_val, horizon)), 0.05),
        "p90": np.maximum(y_val + rng.normal(0.0, 4.0, (n_val, horizon)) + 0.5, 0.05),
    }
    specialist = {
        "p10": np.where(regimes[:, None] == "alpine", good["p10"], noisy["p10"]),
        "p50": np.where(regimes[:, None] == "alpine", good["p50"], noisy["p50"]),
        "p90": np.where(regimes[:, None] == "alpine", good["p90"], noisy["p90"]),
    }

    ens_g = QuantileEnsemble(coverage_target=0.80)
    info_g = ens_g.fit([good, noisy, specialist], y_val, q_means, per_regime=False)
    assert np.isclose(sum(info_g["global_weights"]), 1.0, atol=1e-5)
    assert info_g["global_weights"][1] < 0.1
    preds_g = ens_g.predict([good, noisy, specialist], q_means)
    assert np.all(preds_g["p10"] <= preds_g["p50"])
    assert np.all(preds_g["p50"] <= preds_g["p90"])
    assert float(np.mean(np.abs(preds_g["p50"] - y_val))) < float(np.mean(np.abs(noisy["p50"] - y_val)))

    ens_r = QuantileEnsemble(coverage_target=0.80)
    info_r = ens_r.fit([good, noisy, specialist], y_val, q_means, regimes=regimes, per_regime=True)
    for reg, w in info_r["regime_weights"].items():
        assert np.isclose(sum(w), 1.0, atol=1e-5), f"weights for {reg} do not sum to 1"
    preds_r = ens_r.predict([good, noisy, specialist], q_means, regimes=regimes)
    assert np.all(preds_r["p10"] <= preds_r["p50"])
    assert np.all(preds_r["p50"] <= preds_r["p90"])


def test_lora_linear_and_inject_lora():
    import torch
    import torch.nn as nn

    from model.hydro import LoRALinear, inject_lora

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wQKV = nn.Linear(8, 24, bias=False)
            self.wO = nn.Linear(8, 8, bias=False)
            self.other = nn.Linear(8, 4, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            qkv = self.wQKV(x)[..., :8]
            return self.other(self.wO(qkv))

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = TinyBlock()

    torch.manual_seed(0)
    model = TinyModel()
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        y_before = model.transformer(x).clone()

    trainable, total = inject_lora(model, rank=2, alpha=4.0, dropout=0.0)
    assert isinstance(model.transformer.wQKV, LoRALinear)
    assert isinstance(model.transformer.wO, LoRALinear)
    assert isinstance(model.transformer.other, nn.Linear)
    assert 0 < trainable < total

    # Zero initialized lora_b preserves exact initial forward output.
    with torch.no_grad():
        y_after = model.transformer(x)
    assert torch.allclose(y_before, y_after, atol=1e-6)

    # Gradients flow only into LoRA parameters, never base weights.
    loss = model.transformer(x).sum()
    loss.backward()
    assert model.transformer.wQKV.base.weight.grad is None
    assert model.transformer.wO.base.weight.grad is None
    assert model.transformer.other.weight.grad is None
    assert model.transformer.wQKV.lora_b.grad is not None
    assert model.transformer.wO.lora_b.grad is not None


def test_pack_hydro_batch_supports_three_covariates():
    import torch

    from model.hydro.timestral_lora import pack_hydro_batch

    bsz, ctx_len, horizon, patch_size, n_cov = 4, 64, 14, 32, 3
    flow_ctx = torch.randn(bsz, ctx_len)
    flow_obs = torch.ones(bsz, ctx_len, dtype=torch.bool)
    cov_ctx = torch.randn(bsz, n_cov, ctx_len)
    cov_fut = torch.randn(bsz, n_cov, horizon)

    inputs, obs, gids, rids, kfut, kmask = pack_hydro_batch(
        flow_ctx,
        flow_obs,
        cov_ctx,
        cov_fut,
        horizon=horizon,
        patch_size=patch_size,
        role_target=0,
        role_known_cov=2,
    )
    rows = bsz * (1 + n_cov)
    assert inputs.shape == (rows, ctx_len)
    assert obs.shape == (rows, ctx_len)
    assert gids.shape == (rows,)
    assert rids.shape == (rows,)
    assert kfut.shape == (rows, patch_size)
    assert kmask.shape == (rows, patch_size)
    assert int((rids == 0).sum().item()) == bsz
    assert int((rids == 2).sum().item()) == bsz * n_cov
    assert not bool(kmask[rids == 0].any().item())
    assert bool(kmask[rids == 2, :horizon].all().item())
    assert not bool(kmask[rids == 2, horizon:].any().item())


def test_static_features_v2_and_deterministic_roundtrip(tmp_path: Path):
    from model.hydro.features import STATIC_FEATURE_NAMES, STATIC_FEATURE_NAMES_V2, extract_static_vector

    meta = {
        "area_km2": 243.9,
        "lat": 48.5,
        "lon": -2.6,
        "elev_median_m": 120.0,
        "elev_range_m": 200.0,
        "slope_mean": 3.5,
        "aridity": 0.55,
        "forest_frac": 0.15,
        "karst_frac": 0.0,
        "urban_frac": 0.05,
        "bfi": 0.62,
        "snow_frac": 0.02,
        "dam_influence": 1.5,
        "q_mean_train": 2.4,
        "q20_train": 0.6,
        "hypso": [40.0, 70.0, 100.0, 120.0, 150.0, 190.0, 240.0],
    }
    vec_v1 = extract_static_vector(meta)
    vec_v2 = extract_static_vector(meta, feature_names=STATIC_FEATURE_NAMES_V2)
    assert vec_v1.shape == (len(STATIC_FEATURE_NAMES),)
    assert vec_v2.shape == (len(STATIC_FEATURE_NAMES_V2),) == (17,)
    assert np.all(np.isfinite(vec_v2))
    assert np.isclose(vec_v2[STATIC_FEATURE_NAMES_V2.index("hypso_iqr_m")], 120.0)
    assert np.isclose(vec_v2[STATIC_FEATURE_NAMES_V2.index("q20_ratio")], 0.25)
    assert np.isclose(
        vec_v2[STATIC_FEATURE_NAMES_V2.index("specific_runoff_mm")],
        2.4 * 86.4 / 243.9,
    )

    # Fit tiny V2 model with mass balance loss, verify save/load and determinism.
    horizon = 14
    seq_len = 30
    rng = np.random.default_rng(17)
    dates = pd.date_range("2020-01-01", periods=160, freq="D")
    df = pd.DataFrame(
        {
            "flow_m3s": np.maximum(0.2, 2.0 + rng.normal(0.0, 0.3, len(dates))),
            "precip_obs": np.maximum(0.0, rng.gamma(1.5, 2.0, len(dates))),
            "temp_obs": 12.0 + rng.normal(0.0, 4.0, len(dates)),
        },
        index=dates,
    )
    model = RegionalLSTMForecaster(
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
        seq_len=seq_len,
        horizon=horizon,
        static_feature_names=STATIC_FEATURE_NAMES_V2,
    )
    model.fit(
        {"s1": df},
        {"s1": meta},
        train_start="2020-02-15",
        train_end="2020-04-30",
        val_start="2020-05-01",
        val_end="2020-06-05",
        seq_len=seq_len,
        horizon=horizon,
        stride_days=7,
        epochs=2,
        batch_size=8,
        bias_weight=0.15,
        device="cpu",
        seed=5,
    )
    ckpt = tmp_path / "regional_v2.pt"
    model.save(ckpt)
    loaded = RegionalLSTMForecaster.load(ckpt)
    assert loaded.static_feature_names == STATIC_FEATURE_NAMES_V2

    issues = [date(2020, 5, 10)]
    pred_a = loaded.predict(df, meta, issues, horizon=horizon, weather_mode="observed", device="cpu")
    pred_b = loaded.predict(df, meta, issues, horizon=horizon, weather_mode="observed", device="cpu")
    assert np.allclose(pred_a["p50"], pred_b["p50"], atol=1e-7)
    assert np.all(pred_a["p10"] <= pred_a["p50"])
    assert np.all(pred_a["p50"] <= pred_a["p90"])


def test_lyne_hollick_baseflow_bounds_and_nan_handling():
    from model.hydro.features import lyne_hollick_baseflow

    # Constant flow -> baseflow equals input cleanly
    const = np.full(40, 5.0)
    assert np.allclose(lyne_hollick_baseflow(const), const, atol=1e-6)

    # Storm hydrograph with a NaN -> 0 <= baseflow <= q and NaN preserved
    q = np.array([2.0] * 10 + [15.0, 20.0, 12.0, 7.0, 4.0, np.nan] + [2.0] * 10)
    bf = lyne_hollick_baseflow(q)
    assert bf.shape == q.shape
    assert np.isnan(bf[15])
    valid = np.isfinite(q)
    assert np.all(bf[valid] >= 0.0)
    assert np.all(bf[valid] <= q[valid] + 1e-9)
    assert bf[11] < q[11]  # peak attenuated into baseflow + quickflow
