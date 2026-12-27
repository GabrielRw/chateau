"""MIT clean 14 day sequence aware residual adapter for frozen Timestral outputs.

Encodes 30 days of past river flow, weather, snow, and upstream context with a
unidirectional GRU, then refines all 14 future days jointly with a 2 layer
bidirectional GRU over frozen Timestral quantiles (p10, p50, p90), future
hydrological covariates, static catchment attributes, and lead fraction.

Optional training time NWP noise injection adds lead dependent rainfall scale
noise, temperature noise, and random +/-1 day weather timing jitter so the
adapter hedges uncertain medium range precipitation forecasts.
"""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from model.hydro.hybrid_residual import LOG_NORM_EPS, from_log_norm, to_log_norm

QUANTILES: tuple[float, float, float] = (0.1, 0.5, 0.9)
COVERAGE_TARGET = 0.80


def _select_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pinball_loss(
    y_true: torch.Tensor,
    pred_p10: torch.Tensor,
    pred_p50: torch.Tensor,
    pred_p90: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    preds = (pred_p10, pred_p50, pred_p90)
    total = torch.zeros((), device=y_true.device, dtype=y_true.dtype)
    for q, pred in zip(QUANTILES, preds):
        diff = y_true - pred
        loss = torch.maximum(q * diff, (q - 1.0) * diff)
        total = total + (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return total / float(len(QUANTILES))


class TimestralSeqAdapterNet(nn.Module):
    """Past context GRU + 14 day bidirectional GRU outputting log residual quantiles."""

    def __init__(
        self,
        past_dim: int,
        fut_dim: int,
        *,
        past_hidden: int = 64,
        seq_hidden: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.past_encoder = nn.GRU(
            input_size=past_dim,
            hidden_size=past_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.fut_gru = nn.GRU(
            input_size=fut_dim + past_hidden,
            hidden_size=seq_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(seq_hidden * 2)
        self.head = nn.Linear(seq_hidden * 2, 3)

    def forward(
        self,
        past_x: torch.Tensor,
        fut_x: torch.Tensor,
        base_log_p50: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, h_past = self.past_encoder(past_x)
        h_last = h_past[-1]  # (B, past_hidden)
        h_rep = h_last.unsqueeze(1).expand(-1, fut_x.shape[1], -1)
        seq_in = torch.cat([fut_x, h_rep], dim=-1)
        seq_out, _ = self.fut_gru(seq_in)
        raw = self.head(self.norm(seq_out))

        y_p50 = base_log_p50 + raw[..., 0]
        y_p10 = y_p50 - F.softplus(raw[..., 1])
        y_p90 = y_p50 + F.softplus(raw[..., 2])
        return y_p10, y_p50, y_p90


def _sanitize_array(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _apply_nwp_noise(
    fut_raw: torch.Tensor,
    *,
    weather_idx: tuple[int, ...],
    precip_idx: tuple[int, ...],
    temp_idx: tuple[int, ...],
    jitter_prob: float = 0.25,
) -> torch.Tensor:
    """Inject lead dependent NWP uncertainty and +/-1 day timing jitter on raw future channels."""
    out = fut_raw.clone()
    bsz, horizon, _ = out.shape
    device = out.device
    lead_frac = torch.linspace(1.0 / max(horizon, 1), 1.0, steps=horizon, device=device)

    # Random +/-1 day timing shift on future weather channels per sample.
    if weather_idx and jitter_prob > 0.0:
        u = torch.rand(bsz, device=device)
        shift_left = (u < jitter_prob * 0.5).nonzero(as_tuple=False).reshape(-1)
        shift_right = (
            ((u >= jitter_prob * 0.5) & (u < jitter_prob)).nonzero(as_tuple=False).reshape(-1)
        )
        idx_t = torch.tensor(weather_idx, device=device, dtype=torch.long)
        if shift_left.numel() > 0 and horizon > 1:
            sub = out[shift_left][:, :, idx_t]
            shifted = torch.cat([sub[:, 1:, :], sub[:, -1:, :]], dim=1)
            out[shift_left[:, None, None], torch.arange(horizon, device=device)[None, :, None], idx_t[None, None, :]] = shifted
        if shift_right.numel() > 0 and horizon > 1:
            sub = out[shift_right][:, :, idx_t]
            shifted = torch.cat([sub[:, :1, :], sub[:, :-1, :]], dim=1)
            out[shift_right[:, None, None], torch.arange(horizon, device=device)[None, :, None], idx_t[None, None, :]] = shifted

    # Multiplicative log normal noise on precipitation and water balance channels.
    if precip_idx:
        sigma = (0.12 + 0.30 * lead_frac).view(1, horizon, 1)
        z = torch.randn((bsz, horizon, len(precip_idx)), device=device)
        mult = torch.exp(torch.clamp(sigma * z - 0.5 * sigma * sigma, -2.0, 2.0))
        for j, ch in enumerate(precip_idx):
            out[:, :, ch] = out[:, :, ch] * mult[:, :, j]

    # Additive Gaussian noise on temperature channels.
    if temp_idx:
        sigma_t = (0.5 + 1.0 * lead_frac).view(1, horizon, 1)
        z_t = torch.randn((bsz, horizon, len(temp_idx)), device=device)
        for j, ch in enumerate(temp_idx):
            out[:, :, ch] = out[:, :, ch] + sigma_t[:, :, 0] * z_t[:, :, j]

    return out


class TimestralSeqAdapter:
    """Sequence aware residual adapter with optional NWP noise and split conformal calibration."""

    def __init__(
        self,
        *,
        past_hidden: int = 64,
        seq_hidden: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
        coverage_target: float = COVERAGE_TARGET,
        eps: float = LOG_NORM_EPS,
    ) -> None:
        self.past_hidden = int(past_hidden)
        self.seq_hidden = int(seq_hidden)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.coverage_target = float(coverage_target)
        self.eps = float(eps)

        self.model: TimestralSeqAdapterNet | None = None
        self.past_mean: np.ndarray | None = None
        self.past_std: np.ndarray | None = None
        self.fut_mean: np.ndarray | None = None
        self.fut_std: np.ndarray | None = None
        self.conformal_margin: np.ndarray | None = None

    def _fit_scalers(self, past_x: np.ndarray, fut_x: np.ndarray) -> None:
        pm = past_x.reshape(-1, past_x.shape[-1]).mean(axis=0)
        ps = past_x.reshape(-1, past_x.shape[-1]).std(axis=0)
        fm = fut_x.reshape(-1, fut_x.shape[-1]).mean(axis=0)
        fs = fut_x.reshape(-1, fut_x.shape[-1]).std(axis=0)
        self.past_mean = pm.astype(np.float32)
        self.past_std = np.where(ps > 1e-6, ps, 1.0).astype(np.float32)
        self.fut_mean = fm.astype(np.float32)
        self.fut_std = np.where(fs > 1e-6, fs, 1.0).astype(np.float32)

    def _scale_past(self, past_x: np.ndarray) -> np.ndarray:
        assert self.past_mean is not None and self.past_std is not None
        return (past_x - self.past_mean) / self.past_std

    def _scale_fut(self, fut_x: np.ndarray) -> np.ndarray:
        assert self.fut_mean is not None and self.fut_std is not None
        return (fut_x - self.fut_mean) / self.fut_std

    @torch.no_grad()
    def _predict_log_raw(
        self,
        past_x: np.ndarray,
        fut_x: np.ndarray,
        base_log_p50: np.ndarray,
        *,
        batch_size: int = 256,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.model is not None
        self.model.eval()
        p_s = self._scale_past(_sanitize_array(past_x))
        f_s = self._scale_fut(_sanitize_array(fut_x))
        b_s = _sanitize_array(base_log_p50)

        p10_list, p50_list, p90_list = [], [], []
        for start in range(0, len(p_s), batch_size):
            sl = slice(start, start + batch_size)
            pt = torch.from_numpy(p_s[sl]).to(device)
            ft = torch.from_numpy(f_s[sl]).to(device)
            bt = torch.from_numpy(b_s[sl]).to(device)
            o10, o50, o90 = self.model(pt, ft, bt)
            p10_list.append(o10.cpu().numpy())
            p50_list.append(o50.cpu().numpy())
            p90_list.append(o90.cpu().numpy())
        return (
            np.concatenate(p10_list, axis=0),
            np.concatenate(p50_list, axis=0),
            np.concatenate(p90_list, axis=0),
        )

    def _calibrate_conformal(
        self,
        y_true: np.ndarray,
        p10: np.ndarray,
        p90: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        horizon = y_true.shape[1]
        alpha = 1.0 - self.coverage_target
        margins = np.zeros(horizon, dtype=np.float32)

        valid_all = np.isfinite(y_true)
        cov_before = (
            float(((y_true[valid_all] >= p10[valid_all]) & (y_true[valid_all] <= p90[valid_all])).mean())
            if valid_all.any()
            else float("nan")
        )

        for h in range(horizon):
            m = np.isfinite(y_true[:, h])
            if m.sum() < 5:
                margins[h] = 0.0
                continue
            scores = np.maximum(p10[m, h] - y_true[m, h], y_true[m, h] - p90[m, h])
            n = len(scores)
            q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
            margins[h] = float(np.quantile(scores, q_level))

        adj_p10 = np.minimum(p10 - margins[None, :], p90 + margins[None, :])
        adj_p90 = np.maximum(p90 + margins[None, :], adj_p10)
        cov_after = (
            float(((y_true[valid_all] >= adj_p10[valid_all]) & (y_true[valid_all] <= adj_p90[valid_all])).mean())
            if valid_all.any()
            else float("nan")
        )
        return margins, cov_before, cov_after

    def fit(
        self,
        train_data: dict[str, np.ndarray],
        val_data: dict[str, np.ndarray],
        *,
        nwp_noise: bool = True,
        weather_fut_idx: tuple[int, ...] = (),
        precip_fut_idx: tuple[int, ...] = (),
        temp_fut_idx: tuple[int, ...] = (),
        jitter_prob: float = 0.25,
        epochs: int = 40,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        dev = _select_device(device)

        tr_past = _sanitize_array(train_data["past_x"])
        tr_fut = _sanitize_array(train_data["fut_x"])
        tr_base = _sanitize_array(train_data["base_log_p50"])
        tr_y = np.asarray(train_data["y_true_log"], dtype=np.float32)

        va_past = _sanitize_array(val_data["past_x"])
        va_fut = _sanitize_array(val_data["fut_x"])
        va_base = _sanitize_array(val_data["base_log_p50"])
        va_y = np.asarray(val_data["y_true_log"], dtype=np.float32)

        # Keep only windows with finite base forecasts and at least one observed target.
        tr_keep = np.isfinite(train_data["base_log_p50"]).all(axis=1) & np.isfinite(tr_y).any(axis=1)
        va_keep = np.isfinite(val_data["base_log_p50"]).all(axis=1) & np.isfinite(va_y).any(axis=1)
        tr_past, tr_fut, tr_base, tr_y = tr_past[tr_keep], tr_fut[tr_keep], tr_base[tr_keep], tr_y[tr_keep]
        va_past, va_fut, va_base, va_y = va_past[va_keep], va_fut[va_keep], va_base[va_keep], va_y[va_keep]

        self._fit_scalers(tr_past, tr_fut)
        assert self.fut_mean is not None and self.fut_std is not None
        fut_mean_t = torch.from_numpy(self.fut_mean).to(dev)
        fut_std_t = torch.from_numpy(self.fut_std).to(dev)

        self.model = TimestralSeqAdapterNet(
            past_dim=tr_past.shape[-1],
            fut_dim=tr_fut.shape[-1],
            past_hidden=self.past_hidden,
            seq_hidden=self.seq_hidden,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(dev)

        tr_mask = np.isfinite(tr_y).astype(np.float32)
        tr_y_clean = np.nan_to_num(tr_y, nan=0.0)
        va_mask = np.isfinite(va_y).astype(np.float32)
        va_y_clean = np.nan_to_num(va_y, nan=0.0)

        tr_ds = TensorDataset(
            torch.from_numpy(self._scale_past(tr_past)),
            torch.from_numpy(tr_fut),  # raw so NWP noise acts in physical units
            torch.from_numpy(tr_base),
            torch.from_numpy(tr_y_clean),
            torch.from_numpy(tr_mask),
        )
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

        va_past_t = torch.from_numpy(self._scale_past(va_past)).to(dev)
        va_fut_t = torch.from_numpy(self._scale_fut(va_fut)).to(dev)
        va_base_t = torch.from_numpy(va_base).to(dev)
        va_y_t = torch.from_numpy(va_y_clean).to(dev)
        va_mask_t = torch.from_numpy(va_mask).to(dev)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        best_val = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        train_losses: list[float] = []
        val_losses: list[float] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            ep_loss = 0.0
            n_batches = 0
            for bp, bf_raw, bb, by, bm in tr_loader:
                bp = bp.to(dev)
                bf_raw = bf_raw.to(dev)
                bb = bb.to(dev)
                by = by.to(dev)
                bm = bm.to(dev)
                if nwp_noise:
                    bf_raw = _apply_nwp_noise(
                        bf_raw,
                        weather_idx=weather_fut_idx,
                        precip_idx=precip_fut_idx,
                        temp_idx=temp_fut_idx,
                        jitter_prob=jitter_prob,
                    )
                bf = (bf_raw - fut_mean_t) / fut_std_t
                optimizer.zero_grad()
                o10, o50, o90 = self.model(bp, bf, bb)
                loss = _pinball_loss(by, o10, o50, o90, bm)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_batches += 1
            scheduler.step()
            train_losses.append(ep_loss / max(n_batches, 1))

            self.model.eval()
            with torch.no_grad():
                v10, v50, v90 = self.model(va_past_t, va_fut_t, va_base_t)
                v_loss = float(_pinball_loss(va_y_t, v10, v50, v90, va_mask_t).item())
            val_losses.append(v_loss)
            if v_loss < best_val:
                best_val = v_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())

        if best_state is not None:
            self.model.load_state_dict(best_state)

        p10_va, _, p90_va = self._predict_log_raw(va_past, va_fut, va_base, device=dev)
        margins, cov_before, cov_after = self._calibrate_conformal(va_y, p10_va, p90_va)
        self.conformal_margin = margins

        return {
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "epochs": epochs,
            "nwp_noise": nwp_noise,
            "device": str(dev),
            "n_train_windows": int(len(tr_past)),
            "n_val_windows": int(len(va_past)),
            "val_coverage_before": cov_before,
            "val_coverage_after": cov_after,
            "conformal_margin": margins.tolist(),
        }

    def predict(
        self,
        data: dict[str, np.ndarray],
        *,
        device: str | torch.device | None = None,
    ) -> dict[str, np.ndarray]:
        if self.model is None or self.conformal_margin is None:
            raise RuntimeError("TimestralSeqAdapter must be fitted before predict()")
        dev = _select_device(device)
        raw_base = np.asarray(data["base_log_p50"], dtype=np.float64)
        valid_mask = np.isfinite(raw_base).all(axis=1)

        n_windows, horizon = raw_base.shape
        out_p10 = np.full((n_windows, horizon), np.nan, dtype=np.float64)
        out_p50 = np.full((n_windows, horizon), np.nan, dtype=np.float64)
        out_p90 = np.full((n_windows, horizon), np.nan, dtype=np.float64)

        if valid_mask.any():
            p10_l, p50_l, p90_l = self._predict_log_raw(
                data["past_x"][valid_mask],
                data["fut_x"][valid_mask],
                raw_base[valid_mask],
                device=dev,
            )
            margins = self.conformal_margin[None, :]
            p10_l = np.minimum(p10_l - margins, p50_l)
            p90_l = np.maximum(p90_l + margins, p50_l)
            qm = np.asarray(data["q_mean"], dtype=np.float64)[valid_mask, None]
            out_p10[valid_mask] = from_log_norm(p10_l, qm, eps=self.eps)
            out_p50[valid_mask] = from_log_norm(p50_l, qm, eps=self.eps)
            out_p90[valid_mask] = from_log_norm(p90_l, qm, eps=self.eps)

        return {"p10": out_p10, "p50": out_p50, "p90": out_p90}

    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted TimestralSeqAdapter")
        torch.save(
            {
                "config": {
                    "past_hidden": self.past_hidden,
                    "seq_hidden": self.seq_hidden,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                    "coverage_target": self.coverage_target,
                    "eps": self.eps,
                    "past_dim": self.model.past_encoder.input_size,
                    "fut_dim": self.model.fut_gru.input_size - self.past_hidden,
                },
                "state_dict": self.model.state_dict(),
                "past_mean": self.past_mean,
                "past_std": self.past_std,
                "fut_mean": self.fut_mean,
                "fut_std": self.fut_std,
                "conformal_margin": self.conformal_margin,
            },
            Path(path),
        )
