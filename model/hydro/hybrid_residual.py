"""MIT clean residual neural forecaster in log normalized flow space.

Trains a compact MLP residual head on top of any base river flow forecast,
outputs pinball loss quantile predictions (p10, p50, p90), and calibrates
per lead split conformal margins for 80 percent interval coverage.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

LOG_NORM_EPS = 0.01
QUANTILES: tuple[float, float, float] = (0.1, 0.5, 0.9)
COVERAGE_TARGET = 0.80


def _safe_scale(q_mean: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(q_mean, dtype=np.float64)
    return np.where(np.isfinite(arr) & (arr > 0.0), arr, 1.0)


def to_log_norm(
    q: np.ndarray | float,
    q_mean: np.ndarray | float,
    *,
    eps: float = LOG_NORM_EPS,
) -> np.ndarray:
    """Transform discharge values in m3/s into log normalized space."""
    arr = np.asarray(q, dtype=np.float64)
    scale = _safe_scale(q_mean)
    return np.log(np.maximum(arr, 0.0) / scale + eps)


def from_log_norm(
    y: np.ndarray | float,
    q_mean: np.ndarray | float,
    *,
    eps: float = LOG_NORM_EPS,
) -> np.ndarray:
    """Invert log normalized values back to non negative discharge in m3/s."""
    arr = np.asarray(y, dtype=np.float64)
    scale = _safe_scale(q_mean)
    q = (np.exp(np.clip(arr, -20.0, 20.0)) - eps) * scale
    return np.maximum(q, 0.0)


def _as_window_vector(value: object, n_windows: int, name: str) -> np.ndarray:
    if value is None:
        return np.zeros(n_windows, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_windows, float(arr), dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.shape[0] != n_windows:
        raise ValueError(f"{name} must have length {n_windows}, got {arr.shape[0]}")
    return arr


def _as_static_matrix(static_vec: object, n_windows: int) -> np.ndarray:
    arr = np.asarray(static_vec, dtype=np.float64)
    if arr.ndim == 1:
        return np.broadcast_to(arr[None, :], (n_windows, arr.shape[0])).copy()
    if arr.ndim == 2 and arr.shape[0] == n_windows:
        return arr
    raise ValueError(
        f"static_vec must have shape (S,) or ({n_windows}, S), got {arr.shape}"
    )


def build_tabular_samples(
    base_pred: object,
    base_at_t0: object,
    obs_at_t0: object,
    past7_residual: object,
    future_dyn: object,
    upstream_at_t0: object,
    static_vec: object,
    q_mean: object,
    y_true: object | None = None,
    *,
    eps: float = LOG_NORM_EPS,
) -> dict[str, np.ndarray]:
    """Build flat tabular residual learning samples across windows and leads."""
    base_arr = np.asarray(base_pred, dtype=np.float64)
    if base_arr.ndim != 2:
        raise ValueError(f"base_pred must have shape (W, H), got {base_arr.shape}")
    n_windows, horizon = base_arr.shape

    dyn_arr = np.asarray(future_dyn, dtype=np.float64)
    if dyn_arr.ndim != 3 or dyn_arr.shape[:2] != (n_windows, horizon):
        raise ValueError(
            f"future_dyn must have shape ({n_windows}, {horizon}, D), got {dyn_arr.shape}"
        )

    base_t0 = _as_window_vector(base_at_t0, n_windows, "base_at_t0")
    obs_t0 = _as_window_vector(obs_at_t0, n_windows, "obs_at_t0")
    past7 = _as_window_vector(past7_residual, n_windows, "past7_residual")
    upstream = _as_window_vector(upstream_at_t0, n_windows, "upstream_at_t0")
    q_mean_vec = _as_window_vector(q_mean, n_windows, "q_mean")
    static_mat = _as_static_matrix(static_vec, n_windows)

    log_base = to_log_norm(base_arr, q_mean_vec[:, None], eps=eps)
    log_base_t0 = to_log_norm(base_t0, q_mean_vec, eps=eps)[:, None]
    log_obs_t0 = to_log_norm(obs_t0, q_mean_vec, eps=eps)[:, None]

    log_base_t0_grid = np.broadcast_to(log_base_t0, (n_windows, horizon))
    log_obs_t0_grid = np.broadcast_to(log_obs_t0, (n_windows, horizon))
    log_res_t0_grid = log_obs_t0_grid - log_base_t0_grid
    log_base_delta = log_base - log_base_t0_grid

    past7_grid = np.broadcast_to(past7[:, None], (n_windows, horizon))
    upstream_grid = np.broadcast_to(upstream[:, None], (n_windows, horizon))
    static_grid = np.broadcast_to(
        static_mat[:, None, :], (n_windows, horizon, static_mat.shape[1])
    )

    lead_indices = np.arange(horizon, dtype=np.int64)
    lead_grid = np.broadcast_to(lead_indices[None, :], (n_windows, horizon))
    lead_frac = (lead_grid.astype(np.float64) + 1.0) / float(max(horizon, 1))

    features = np.concatenate(
        [
            log_base[..., None],
            log_base_t0_grid[..., None],
            log_obs_t0_grid[..., None],
            log_res_t0_grid[..., None],
            log_base_delta[..., None],
            past7_grid[..., None],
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
        y_true_log = to_log_norm(y_arr, q_mean_vec[:, None], eps=eps).reshape(n_samples).astype(np.float32)

    return {
        "X": features.reshape(n_samples, features.shape[2]).astype(np.float32),
        "base_log": log_base.reshape(n_samples).astype(np.float32),
        "y_true_log": y_true_log,
        "lead_idx": lead_grid.reshape(n_samples).astype(np.int64),
        "q_mean": q_mean_flat.astype(np.float32),
    }


def _pinball_loss(
    y_true: torch.Tensor,
    y_p10: torch.Tensor,
    y_p50: torch.Tensor,
    y_p90: torch.Tensor,
) -> torch.Tensor:
    total = y_true.new_tensor(0.0)
    for q, pred in zip(QUANTILES, (y_p10, y_p50, y_p90)):
        err = y_true - pred
        total = total + torch.maximum(q * err, (q - 1.0) * err).mean()
    return total / float(len(QUANTILES))


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class HybridResidualNet(nn.Module):
    """Three layer MLP predicting residual quantiles around a base log norm flow."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, int, int] = (128, 128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        d1, d2, d3 = hidden_dims
        head = nn.Linear(d3, 3)
        nn.init.zeros_(head.bias)
        self.net = nn.Sequential(
            nn.Linear(in_dim, d1),
            nn.LayerNorm(d1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d1, d2),
            nn.LayerNorm(d2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d2, d3),
            nn.LayerNorm(d3),
            nn.SiLU(),
            nn.Dropout(dropout),
            head,
        )
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.dropout = float(dropout)

    def forward(
        self, x: torch.Tensor, base_y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(x)
        dp50 = raw[:, 0]
        raw_lo = raw[:, 1]
        raw_hi = raw[:, 2]
        y_p50 = base_y + dp50
        y_p10 = y_p50 - F.softplus(raw_lo)
        y_p90 = y_p50 + F.softplus(raw_hi)
        return y_p10, y_p50, y_p90


class HybridResidualForecaster:
    """Trainer and predictor for residual quantile correction over base forecasts."""

    def __init__(
        self,
        *,
        hidden_dims: tuple[int, int, int] = (128, 128, 64),
        dropout: float = 0.1,
        eps: float = LOG_NORM_EPS,
    ) -> None:
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.dropout = float(dropout)
        self.eps = float(eps)
        self.model: HybridResidualNet | None = None
        self.in_dim: int | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.conformal_margin: np.ndarray | None = None

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        if self.x_mean is None or self.x_std is None:
            raise RuntimeError("Forecaster scaler is not fitted")
        return ((x - self.x_mean) / self.x_std).astype(np.float32)

    def _predict_log_raw(
        self,
        x_scaled: np.ndarray,
        base_log: np.ndarray,
        dev: torch.device,
        batch_size: int = 4096,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Forecaster model is not fitted")
        n = x_scaled.shape[0]
        p10_out = np.empty(n, dtype=np.float64)
        p50_out = np.empty(n, dtype=np.float64)
        p90_out = np.empty(n, dtype=np.float64)
        self.model.eval()
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                xb = torch.from_numpy(x_scaled[start:end]).to(dev)
                bb = torch.from_numpy(base_log[start:end]).to(dev)
                q10, q50, q90 = self.model(xb, bb)
                p10_out[start:end] = q10.cpu().numpy()
                p50_out[start:end] = q50.cpu().numpy()
                p90_out[start:end] = q90.cpu().numpy()
        return p10_out, p50_out, p90_out

    def _calibrate_conformal(
        self,
        p10_val: np.ndarray,
        p90_val: np.ndarray,
        y_val: np.ndarray,
        lead_val: np.ndarray,
        target: float = COVERAGE_TARGET,
    ) -> tuple[np.ndarray, float, float]:
        max_lead = int(np.max(lead_val))
        scores_all = np.maximum(p10_val - y_val, y_val - p90_val)
        global_sorted = np.sort(scores_all)
        k_global = min(max(int(math.ceil((global_sorted.size + 1) * target)), 1), global_sorted.size)
        global_margin = float(global_sorted[k_global - 1])

        margins = np.full(max_lead + 1, global_margin, dtype=np.float64)
        for lead in range(max_lead + 1):
            mask = lead_val == lead
            count = int(np.sum(mask))
            if count == 0:
                continue
            lead_scores = np.sort(scores_all[mask])
            k = min(max(int(math.ceil((count + 1) * target)), 1), count)
            margins[lead] = float(lead_scores[k - 1])

        cov_before = float(np.mean((y_val >= p10_val) & (y_val <= p90_val)))
        m_row = margins[lead_val]
        cov_after = float(np.mean((y_val >= p10_val - m_row) & (y_val <= p90_val + m_row)))
        return margins, cov_before, cov_after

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
        """Fit the residual MLP, restore best validation weights, and calibrate margins."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = _resolve_device(device)

        x_tr_raw = np.asarray(train_samples["X"], dtype=np.float32)
        base_tr_raw = np.asarray(train_samples["base_log"], dtype=np.float32)
        y_tr_raw = np.asarray(train_samples["y_true_log"], dtype=np.float32)
        tr_valid = (
            np.all(np.isfinite(x_tr_raw), axis=1)
            & np.isfinite(base_tr_raw)
            & np.isfinite(y_tr_raw)
        )
        if not np.any(tr_valid):
            raise ValueError("train_samples contains no finite rows")

        x_tr = x_tr_raw[tr_valid]
        base_tr = base_tr_raw[tr_valid]
        y_tr = y_tr_raw[tr_valid]

        self.in_dim = int(x_tr.shape[1])
        self.x_mean = x_tr.mean(axis=0).astype(np.float32)
        std = x_tr.std(axis=0)
        self.x_std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        x_tr_scaled = self._standardize(x_tr)

        x_va_raw = np.asarray(val_samples["X"], dtype=np.float32)
        base_va_raw = np.asarray(val_samples["base_log"], dtype=np.float32)
        y_va_raw = np.asarray(val_samples["y_true_log"], dtype=np.float32)
        lead_va_raw = np.asarray(val_samples["lead_idx"], dtype=np.int64)
        va_valid = (
            np.all(np.isfinite(x_va_raw), axis=1)
            & np.isfinite(base_va_raw)
            & np.isfinite(y_va_raw)
        )
        if not np.any(va_valid):
            raise ValueError("val_samples contains no finite rows")

        x_va_scaled = self._standardize(x_va_raw[va_valid])
        base_va = base_va_raw[va_valid]
        y_va = y_va_raw[va_valid]
        lead_va = lead_va_raw[va_valid]

        self.model = HybridResidualNet(
            in_dim=self.in_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(dev)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(epochs))
        )

        train_ds = TensorDataset(
            torch.from_numpy(x_tr_scaled),
            torch.from_numpy(base_tr),
            torch.from_numpy(y_tr),
        )
        loader = DataLoader(
            train_ds,
            batch_size=max(1, int(batch_size)),
            shuffle=True,
        )

        x_va_t = torch.from_numpy(x_va_scaled).to(dev)
        base_va_t = torch.from_numpy(base_va).to(dev)
        y_va_t = torch.from_numpy(y_va).to(dev)

        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        train_losses: list[float] = []
        val_losses: list[float] = []

        for epoch in range(1, max(1, int(epochs)) + 1):
            self.model.train()
            running = 0.0
            seen = 0
            for xb, bb, yb in loader:
                xb = xb.to(dev)
                bb = bb.to(dev)
                yb = yb.to(dev)
                optimizer.zero_grad(set_to_none=True)
                p10, p50, p90 = self.model(xb, bb)
                loss = _pinball_loss(yb, p10, p50, p90)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                optimizer.step()
                n_b = int(xb.shape[0])
                running += float(loss.item()) * n_b
                seen += n_b
            scheduler.step()
            train_loss = running / float(max(seen, 1))
            train_losses.append(train_loss)

            self.model.eval()
            with torch.no_grad():
                vp10, vp50, vp90 = self.model(x_va_t, base_va_t)
                val_loss = float(_pinball_loss(y_va_t, vp10, vp50, vp90).item())
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(dev)

        p10_va, _, p90_va = self._predict_log_raw(x_va_scaled, base_va, dev)
        margins, cov_before, cov_after = self._calibrate_conformal(
            p10_va, p90_va, y_va.astype(np.float64), lead_va
        )
        self.conformal_margin = margins

        return {
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs": max(1, int(epochs)),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "device": str(dev),
            "n_train": int(x_tr.shape[0]),
            "n_val": int(x_va_scaled.shape[0]),
            "conformal_margin": margins.tolist(),
            "val_coverage_before": cov_before,
            "val_coverage_after": cov_after,
        }

    def predict(
        self,
        samples: dict[str, np.ndarray],
        *,
        horizon: int = 14,
        device: str | torch.device | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict calibrated monotonic discharge quantiles reshaped to (W, horizon)."""
        if self.model is None or self.conformal_margin is None:
            raise RuntimeError("Forecaster must be fitted before predict")
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")

        x_raw = np.asarray(samples["X"], dtype=np.float32)
        base_log = np.asarray(samples["base_log"], dtype=np.float32)
        lead_idx = np.asarray(samples["lead_idx"], dtype=np.int64)
        q_mean = np.asarray(samples["q_mean"], dtype=np.float64)

        n_samples = int(x_raw.shape[0])
        if n_samples % horizon != 0:
            raise ValueError(
                f"Sample count {n_samples} is not divisible by horizon {horizon}"
            )
        n_windows = n_samples // horizon

        valid = (
            np.all(np.isfinite(x_raw), axis=1)
            & np.isfinite(base_log)
            & np.isfinite(q_mean)
        )

        p10_log = np.full(n_samples, np.nan, dtype=np.float64)
        p50_log = np.full(n_samples, np.nan, dtype=np.float64)
        p90_log = np.full(n_samples, np.nan, dtype=np.float64)

        if np.any(valid):
            dev = _resolve_device(device)
            self.model.to(dev)
            x_scaled = self._standardize(x_raw[valid])
            base_valid = base_log[valid]
            raw_p10, raw_p50, raw_p90 = self._predict_log_raw(x_scaled, base_valid, dev)

            clipped_lead = np.clip(lead_idx[valid], 0, self.conformal_margin.shape[0] - 1)
            margins = self.conformal_margin[clipped_lead]

            p50_log[valid] = raw_p50
            p10_log[valid] = np.minimum(raw_p10 - margins, raw_p50)
            p90_log[valid] = np.maximum(raw_p90 + margins, raw_p50)

        p50_q = from_log_norm(p50_log, q_mean, eps=self.eps)
        p10_q = from_log_norm(p10_log, q_mean, eps=self.eps)
        p90_q = from_log_norm(p90_log, q_mean, eps=self.eps)

        p50_q = np.where(valid, np.maximum(p50_q, 0.0), np.nan)
        p10_q = np.where(valid, np.clip(p10_q, 0.0, p50_q), np.nan)
        p90_q = np.where(valid, np.maximum(p90_q, p50_q), np.nan)

        return {
            "p10": p10_q.reshape(n_windows, horizon),
            "p50": p50_q.reshape(n_windows, horizon),
            "p90": p90_q.reshape(n_windows, horizon),
        }

    def save(self, path: str | Path) -> Path:
        """Persist fitted weights, scaler statistics, and conformal margins."""
        if (
            self.model is None
            or self.in_dim is None
            or self.x_mean is None
            or self.x_std is None
            or self.conformal_margin is None
        ):
            raise RuntimeError("Cannot save an unfitted HybridResidualForecaster")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "in_dim": self.in_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "eps": self.eps,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "conformal_margin": self.conformal_margin.tolist(),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> HybridResidualForecaster:
        """Restore a fitted HybridResidualForecaster from disk."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        hidden_dims = tuple(int(d) for d in payload["hidden_dims"])
        obj = cls(
            hidden_dims=hidden_dims,  # type: ignore[arg-type]
            dropout=float(payload["dropout"]),
            eps=float(payload["eps"]),
        )
        obj.in_dim = int(payload["in_dim"])
        obj.x_mean = np.asarray(payload["x_mean"], dtype=np.float32)
        obj.x_std = np.asarray(payload["x_std"], dtype=np.float32)
        obj.conformal_margin = np.asarray(payload["conformal_margin"], dtype=np.float64)
        obj.model = HybridResidualNet(
            in_dim=obj.in_dim,
            hidden_dims=obj.hidden_dims,  # type: ignore[arg-type]
            dropout=obj.dropout,
        )
        obj.model.load_state_dict(payload["state_dict"])
        obj.model.eval()
        return obj


__all__ = [
    "COVERAGE_TARGET",
    "LOG_NORM_EPS",
    "QUANTILES",
    "HybridResidualForecaster",
    "HybridResidualNet",
    "build_tabular_samples",
    "from_log_norm",
    "to_log_norm",
]
