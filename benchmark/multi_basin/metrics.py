"""Deterministic and probabilistic metrics for multi basin streamflow evaluation."""

from __future__ import annotations

import numpy as np


def _valid_pairs(obs: object, sim: object) -> tuple[np.ndarray, np.ndarray]:
    o = np.asarray(obs, dtype=np.float64).ravel()
    s = np.asarray(sim, dtype=np.float64).ravel()
    if o.shape != s.shape:
        raise ValueError(f"Shape mismatch: {o.shape} vs {s.shape}")
    mask = np.isfinite(o) & np.isfinite(s)
    return o[mask], s[mask]


def mae(obs: object, sim: object) -> float:
    """Mean absolute error over finite pairs."""
    o, s = _valid_pairs(obs, sim)
    if o.size == 0:
        return float("nan")
    return float(np.mean(np.abs(o - s)))


def rmse(obs: object, sim: object) -> float:
    """Root mean squared error over finite pairs."""
    o, s = _valid_pairs(obs, sim)
    if o.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((o - s) ** 2)))


def kge(obs: object, sim: object) -> float:
    """Kling Gupta Efficiency (2009) over finite pairs."""
    o, s = _valid_pairs(obs, sim)
    if o.size < 2:
        return float("nan")
    std_o = float(np.std(o))
    std_s = float(np.std(s))
    mean_o = float(np.mean(o))
    if std_o == 0.0 or std_s == 0.0 or mean_o == 0.0:
        return float("nan")
    r = float(np.corrcoef(o, s)[0, 1])
    if not np.isfinite(r):
        return float("nan")
    alpha = std_s / std_o
    beta = float(np.mean(s)) / mean_o
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def nse(obs: object, sim: object) -> float:
    """Nash Sutcliffe Efficiency over finite pairs."""
    o, s = _valid_pairs(obs, sim)
    if o.size < 2:
        return float("nan")
    denom = float(np.sum((o - np.mean(o)) ** 2))
    if denom == 0.0:
        return float("nan")
    return float(1.0 - np.sum((o - s) ** 2) / denom)


def log_nse(obs: object, sim: object, eps: float | None = None) -> float:
    """Nash Sutcliffe Efficiency on log transformed flows over finite pairs."""
    o, s = _valid_pairs(obs, sim)
    if o.size < 2:
        return float("nan")
    if eps is None:
        pos = o[o > 0.0]
        shift = 0.01 * float(np.mean(pos)) if pos.size > 0 else 1e-3
    else:
        shift = float(eps)
    lo = np.log(np.maximum(o, 0.0) + shift)
    ls = np.log(np.maximum(s, 0.0) + shift)
    return nse(lo, ls)


def pinball_loss(obs: object, pred: object, q: float) -> float:
    """Mean pinball (quantile) loss at quantile level q."""
    o, p = _valid_pairs(obs, pred)
    if o.size == 0:
        return float("nan")
    err = o - p
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def quantile_crps(obs: object, p10: object, p50: object, p90: object) -> float:
    """CRPS approximation equal to 2.0 times the mean pinball loss across (0.1, 0.5, 0.9)."""
    o = np.asarray(obs, dtype=np.float64).ravel()
    q10 = np.asarray(p10, dtype=np.float64).ravel()
    q50 = np.asarray(p50, dtype=np.float64).ravel()
    q90 = np.asarray(p90, dtype=np.float64).ravel()
    if not (o.shape == q10.shape == q50.shape == q90.shape):
        raise ValueError("obs, p10, p50, and p90 must have the same shape")
    mask = np.isfinite(o) & np.isfinite(q10) & np.isfinite(q50) & np.isfinite(q90)
    if not np.any(mask):
        return float("nan")
    om = o[mask]
    losses = (
        pinball_loss(om, q10[mask], 0.1),
        pinball_loss(om, q50[mask], 0.5),
        pinball_loss(om, q90[mask], 0.9),
    )
    return float(2.0 * np.mean(losses))


def coverage_80(obs: object, p10: object, p90: object) -> float:
    """Empirical coverage of the central 80 percent prediction interval [p10, p90]."""
    o = np.asarray(obs, dtype=np.float64).ravel()
    q10 = np.asarray(p10, dtype=np.float64).ravel()
    q90 = np.asarray(p90, dtype=np.float64).ravel()
    if not (o.shape == q10.shape == q90.shape):
        raise ValueError("obs, p10, and p90 must have the same shape")
    mask = np.isfinite(o) & np.isfinite(q10) & np.isfinite(q90)
    if not np.any(mask):
        return float("nan")
    inside = (o[mask] >= q10[mask]) & (o[mask] <= q90[mask])
    return float(np.mean(inside))


def peak_timing_error(obs_window: object, sim_window: object) -> float:
    """Absolute index difference between observed and simulated peaks in one window."""
    o = np.asarray(obs_window, dtype=np.float64).ravel()
    s = np.asarray(sim_window, dtype=np.float64).ravel()
    if o.shape != s.shape:
        raise ValueError(f"Shape mismatch: {o.shape} vs {s.shape}")
    valid_idx = np.flatnonzero(np.isfinite(o) & np.isfinite(s))
    if valid_idx.size == 0:
        return float("nan")
    obs_peak = int(valid_idx[int(np.argmax(o[valid_idx]))])
    sim_peak = int(valid_idx[int(np.argmax(s[valid_idx]))])
    return float(abs(obs_peak - sim_peak))


def _subset_metrics(
    prefix: str,
    o: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
) -> dict[str, float]:
    return {
        f"{prefix}_mae": mae(o, q50),
        f"{prefix}_kge": kge(o, q50),
        f"{prefix}_nse": nse(o, q50),
        f"{prefix}_crps": quantile_crps(o, q10, q50, q90),
        f"{prefix}_coverage_80": coverage_80(o, q10, q90),
        f"{prefix}_n": float(o.size),
    }


def evaluate_forecasts(
    obs: object,
    p10: object,
    p50: object,
    p90: object,
    *,
    q20: float,
    q90: float,
) -> dict[str, float]:
    """Compute overall and flow regime stratified forecast metrics."""
    obs_arr = np.asarray(obs, dtype=np.float64)
    p10_arr = np.asarray(p10, dtype=np.float64)
    p50_arr = np.asarray(p50, dtype=np.float64)
    p90_arr = np.asarray(p90, dtype=np.float64)
    if not (obs_arr.shape == p10_arr.shape == p50_arr.shape == p90_arr.shape):
        raise ValueError("obs, p10, p50, and p90 must have identical shapes")

    peak_timing_mae_days: float | None = None
    if obs_arr.ndim == 2:
        errors = [
            peak_timing_error(obs_arr[i], p50_arr[i])
            for i in range(obs_arr.shape[0])
        ]
        finite_errors = [e for e in errors if np.isfinite(e)]
        peak_timing_mae_days = (
            float(np.mean(finite_errors)) if finite_errors else float("nan")
        )

    o_flat = obs_arr.ravel()
    q10_flat = p10_arr.ravel()
    q50_flat = p50_arr.ravel()
    q90_flat = p90_arr.ravel()
    valid = (
        np.isfinite(o_flat)
        & np.isfinite(q10_flat)
        & np.isfinite(q50_flat)
        & np.isfinite(q90_flat)
    )

    o = o_flat[valid]
    c10 = q10_flat[valid]
    c50 = q50_flat[valid]
    c90 = q90_flat[valid]

    result: dict[str, float] = {
        "mae": mae(o, c50),
        "rmse": rmse(o, c50),
        "kge": kge(o, c50),
        "nse": nse(o, c50),
        "log_nse": log_nse(o, c50),
        "crps": quantile_crps(o, c10, c50, c90),
        "coverage_80": coverage_80(o, c10, c90),
        "n_obs": float(o.size),
    }

    low_mask = o < float(q20)
    high_mask = o > float(q90)
    result.update(_subset_metrics("low", o[low_mask], c10[low_mask], c50[low_mask], c90[low_mask]))
    result.update(_subset_metrics("high", o[high_mask], c10[high_mask], c50[high_mask], c90[high_mask]))

    if peak_timing_mae_days is not None:
        result["peak_timing_mae_days"] = peak_timing_mae_days

    return result
