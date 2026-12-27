"""MIT clean domain adaptation adapter on top of frozen Timestral base quantiles.

Reuses the residual MLP and split conformal calibrator from hybrid_residual to
refine Timestral river flow quantiles using observed flow at issue time,
weather forcings, optional upstream flow, and static catchment attributes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from model.hydro.hybrid_residual import (
    LOG_NORM_EPS,
    HybridResidualForecaster,
    _as_static_matrix,
    _as_window_vector,
    to_log_norm,
)


def build_timestral_adapter_samples(
    base_p10: object,
    base_p50: object,
    base_p90: object,
    obs_at_t0: object,
    future_dyn: object,
    upstream_at_t0: object,
    static_vec: object,
    q_mean: object,
    y_true: object | None = None,
    *,
    eps: float = LOG_NORM_EPS,
) -> dict[str, np.ndarray]:
    """Build tabular adaptation features around frozen Timestral quantile forecasts."""
    p10_arr = np.asarray(base_p10, dtype=np.float64)
    p50_arr = np.asarray(base_p50, dtype=np.float64)
    p90_arr = np.asarray(base_p90, dtype=np.float64)
    if p50_arr.ndim != 2:
        raise ValueError(f"base_p50 must have shape (W, H), got {p50_arr.shape}")
    if p10_arr.shape != p50_arr.shape or p90_arr.shape != p50_arr.shape:
        raise ValueError("base_p10, base_p50, and base_p90 must have matching shapes")

    n_windows, horizon = p50_arr.shape
    dyn_arr = np.asarray(future_dyn, dtype=np.float64)
    if dyn_arr.ndim != 3 or dyn_arr.shape[:2] != (n_windows, horizon):
        raise ValueError(
            f"future_dyn must have shape ({n_windows}, {horizon}, D), got {dyn_arr.shape}"
        )

    obs_t0 = _as_window_vector(obs_at_t0, n_windows, "obs_at_t0")
    upstream = _as_window_vector(upstream_at_t0, n_windows, "upstream_at_t0")
    q_mean_vec = _as_window_vector(q_mean, n_windows, "q_mean")
    static_mat = _as_static_matrix(static_vec, n_windows)

    log_p10 = to_log_norm(p10_arr, q_mean_vec[:, None], eps=eps)
    log_p50 = to_log_norm(p50_arr, q_mean_vec[:, None], eps=eps)
    log_p90 = to_log_norm(p90_arr, q_mean_vec[:, None], eps=eps)
    log_spread = log_p90 - log_p10

    log_obs_t0 = to_log_norm(obs_t0, q_mean_vec, eps=eps)[:, None]
    log_obs_t0_grid = np.broadcast_to(log_obs_t0, (n_windows, horizon))
    log_delta_t0 = log_p50 - log_obs_t0_grid

    upstream_grid = np.broadcast_to(upstream[:, None], (n_windows, horizon))
    static_grid = np.broadcast_to(
        static_mat[:, None, :], (n_windows, horizon, static_mat.shape[1])
    )

    lead_indices = np.arange(horizon, dtype=np.int64)
    lead_grid = np.broadcast_to(lead_indices[None, :], (n_windows, horizon))
    lead_frac = (lead_grid.astype(np.float64) + 1.0) / float(max(horizon, 1))

    features = np.concatenate(
        [
            log_p10[..., None],
            log_p50[..., None],
            log_p90[..., None],
            log_spread[..., None],
            log_obs_t0_grid[..., None],
            log_delta_t0[..., None],
            dyn_arr,
            upstream_grid[..., None],
            static_grid,
            lead_frac[..., None],
        ],
        axis=2,
    )

    n_samples = n_windows * horizon
    q_mean_flat = np.broadcast_to(q_mean_vec[:, None], (n_windows, horizon)).reshape(n_samples)

    if y_true is None:
        y_true_log = np.full(n_samples, np.nan, dtype=np.float32)
    else:
        y_arr = np.asarray(y_true, dtype=np.float64)
        if y_arr.shape != (n_windows, horizon):
            raise ValueError(
                f"y_true must have shape ({n_windows}, {horizon}), got {y_arr.shape}"
            )
        y_true_log = (
            to_log_norm(y_arr, q_mean_vec[:, None], eps=eps)
            .reshape(n_samples)
            .astype(np.float32)
        )

    return {
        "X": features.reshape(n_samples, features.shape[2]).astype(np.float32),
        "base_log": log_p50.reshape(n_samples).astype(np.float32),
        "y_true_log": y_true_log,
        "lead_idx": lead_grid.reshape(n_samples).astype(np.int64),
        "q_mean": q_mean_flat.astype(np.float32),
    }


class TimestralHydroAdapter:
    """Residual calibration adapter sitting on top of frozen Timestral base quantiles."""

    def __init__(
        self,
        *,
        hidden_dims: tuple[int, int, int] = (128, 128, 64),
        dropout: float = 0.1,
        eps: float = LOG_NORM_EPS,
        forecaster: HybridResidualForecaster | None = None,
    ) -> None:
        self.forecaster = (
            forecaster
            if forecaster is not None
            else HybridResidualForecaster(
                hidden_dims=hidden_dims,
                dropout=dropout,
                eps=eps,
            )
        )

    @property
    def conformal_margin(self) -> np.ndarray | None:
        return self.forecaster.conformal_margin

    def fit(
        self,
        train_samples: dict[str, np.ndarray],
        val_samples: dict[str, np.ndarray],
        *,
        epochs: int = 40,
        batch_size: int = 512,
        lr: float = 1.5e-3,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train the residual adaptation head and calibrate per lead intervals."""
        return self.forecaster.fit(
            train_samples,
            val_samples,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed,
        )

    def predict(
        self,
        samples: dict[str, np.ndarray],
        *,
        horizon: int = 14,
        device: str | torch.device | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict adapted monotonic discharge quantiles reshaped to (W, horizon)."""
        return self.forecaster.predict(samples, horizon=horizon, device=device)

    def save(self, path: str | Path) -> Path:
        """Save the fitted adapter checkpoint."""
        return self.forecaster.save(path)

    @classmethod
    def load(cls, path: str | Path) -> TimestralHydroAdapter:
        """Load a fitted adapter checkpoint from disk."""
        return cls(forecaster=HybridResidualForecaster.load(path))


__all__ = [
    "TimestralHydroAdapter",
    "build_timestral_adapter_samples",
]
