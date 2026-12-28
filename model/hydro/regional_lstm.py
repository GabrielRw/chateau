"""MIT clean regional multi basin LSTM forecaster with monotonic quantiles.

Depends only on the standard library, NumPy, Pandas, PyTorch, and
model.hydro.features.
"""

from __future__ import annotations

import copy
import gzip
import io
import math
import random
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.hydro.features import STATIC_FEATURE_NAMES, build_dynamic_features, extract_static_vector

LOG_EPS: float = 0.01

DYNAMIC_COLS: tuple[str, ...] = (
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
)

_UPSTREAM_IDX: tuple[int, ...] = (
    DYNAMIC_COLS.index("upstream_flow_norm"),
    DYNAMIC_COLS.index("has_upstream"),
)


def to_log_norm(q: object, q_mean: float, eps: float = LOG_EPS) -> np.ndarray:
    """Transform discharge to normalized log space relative to basin mean flow."""
    denom = max(float(q_mean), 1e-4)
    return np.log(np.maximum(q, 0.0) / denom + eps)


def from_log_norm(y: object, q_mean: float, eps: float = LOG_EPS) -> np.ndarray:
    """Invert normalized log discharge back to physical flow units."""
    denom = max(float(q_mean), 1e-4)
    return np.maximum(0.0, (np.exp(np.clip(y, -10.0, 12.0)) - eps) * denom)


def _select_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mask_upstream_features(dyn_arr: np.ndarray) -> np.ndarray:
    """Zero upstream flow channels in place on a copy so future flow never leaks."""
    out = np.array(dyn_arr, copy=True)
    for idx in _UPSTREAM_IDX:
        out[..., idx] = 0.0
    return out


def _prepare_weather_frame(
    df: pd.DataFrame,
    precip_col: str,
    temp_col: str,
    *,
    fallback_precip: str | None = None,
    fallback_temp: str | None = None,
) -> pd.DataFrame:
    if precip_col in df.columns:
        p = df[precip_col]
    elif fallback_precip is not None and fallback_precip in df.columns:
        p = df[fallback_precip]
    else:
        raise KeyError(f"Expected column {precip_col!r} in input DataFrame")

    if temp_col in df.columns:
        t = df[temp_col]
    elif fallback_temp is not None and fallback_temp in df.columns:
        t = df[fallback_temp]
    else:
        raise KeyError(f"Expected column {temp_col!r} in input DataFrame")

    out = pd.DataFrame({"precip_mm": p, "temp_c": t}, index=pd.DatetimeIndex(df.index))
    return out


def _resolve_q_mean(df: pd.DataFrame, meta: Mapping[str, object], train_end: str | None = None) -> float:
    raw_mean = meta.get("q_mean_train")
    if raw_mean is not None:
        try:
            val = float(raw_mean)
            if math.isfinite(val) and val > 0.0:
                return max(val, 1e-4)
        except (TypeError, ValueError):
            pass

    if "flow_m3s" in df.columns:
        flow = df["flow_m3s"]
        if train_end is not None:
            flow = flow.loc[: pd.Timestamp(train_end)]
        arr = flow.to_numpy(dtype=np.float64)
        finite = arr[np.isfinite(arr) & (arr >= 0.0)]
        if finite.size > 0:
            return max(float(finite.mean()), 1e-4)

    return 1.0


def _last_valid_value(values: np.ndarray, valid_mask: np.ndarray, default: float = 0.0) -> float:
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        return default
    return float(values[valid_idx[-1]])


def _conformal_margin_per_lead(
    y_true: np.ndarray,
    y_p10: np.ndarray,
    y_p90: np.ndarray,
    mask: np.ndarray,
    coverage: float = 0.80,
) -> np.ndarray:
    """Compute per lead finite sample split conformal margins in log norm space."""
    horizon = y_true.shape[1]
    margins = np.zeros(horizon, dtype=np.float64)
    for h in range(horizon):
        valid = (mask[:, h] > 0.5) & np.isfinite(y_true[:, h]) & np.isfinite(y_p10[:, h]) & np.isfinite(y_p90[:, h])
        if not np.any(valid):
            margins[h] = 0.0
            continue
        scores = np.maximum(y_p10[valid, h] - y_true[valid, h], y_true[valid, h] - y_p90[valid, h])
        scores_sorted = np.sort(scores)
        n_h = scores_sorted.shape[0]
        rank = math.ceil((n_h + 1) * coverage) - 1
        rank = min(max(rank, 0), n_h - 1)
        margins[h] = max(0.0, float(scores_sorted[rank]))
    return margins


class RegionalHydroLSTM(nn.Module):
    """Encoder decoder LSTM with monotonic residual quantile heads."""

    def __init__(
        self,
        dyn_dim: int = len(DYNAMIC_COLS),
        static_dim: int = len(STATIC_FEATURE_NAMES),
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.dyn_dim = int(dyn_dim)
        self.static_dim = int(static_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        lstm_dropout = self.dropout if self.num_layers > 1 else 0.0
        enc_input_dim = self.dyn_dim + 2 + self.static_dim
        dec_input_dim = self.dyn_dim + self.static_dim + 1

        self.encoder = nn.LSTM(
            input_size=enc_input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.decoder = nn.LSTM(
            input_size=dec_input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Linear(self.hidden_size, 3)

    def forward(
        self,
        enc_dyn: torch.Tensor,
        enc_y: torch.Tensor,
        enc_has_y: torch.Tensor,
        static: torch.Tensor,
        dec_dyn: torch.Tensor,
        y_last: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = enc_dyn.shape
        horizon = dec_dyn.shape[1]

        if enc_y.dim() == 2:
            enc_y_col = enc_y.unsqueeze(-1)
        else:
            enc_y_col = enc_y
        if enc_has_y.dim() == 2:
            enc_has_y_col = enc_has_y.unsqueeze(-1)
        else:
            enc_has_y_col = enc_has_y

        static_enc = static.unsqueeze(1).expand(batch_size, seq_len, self.static_dim)
        enc_in = torch.cat([enc_dyn, enc_y_col, enc_has_y_col, static_enc], dim=-1)
        _, (h_n, c_n) = self.encoder(enc_in)

        static_dec = static.unsqueeze(1).expand(batch_size, horizon, self.static_dim)
        lead_frac = (
            torch.arange(1, horizon + 1, device=dec_dyn.device, dtype=dec_dyn.dtype)
            .div(float(max(horizon, 1)))
            .view(1, horizon, 1)
            .expand(batch_size, horizon, 1)
        )
        dec_in = torch.cat([dec_dyn, static_dec, lead_frac], dim=-1)
        dec_out, _ = self.decoder(dec_in, (h_n, c_n))

        raw = self.head(dec_out)
        delta_mid = raw[..., 0]
        raw_lo = raw[..., 1]
        raw_hi = raw[..., 2]

        if y_last is None:
            y_base = enc_y_col[:, -1, 0:1]
        elif y_last.dim() == 1:
            y_base = y_last.unsqueeze(-1)
        else:
            y_base = y_last

        y_p50 = y_base + delta_mid
        y_p10 = y_p50 - F.softplus(raw_lo)
        y_p90 = y_p50 + F.softplus(raw_hi)
        return y_p10, y_p50, y_p90


def pinball_quantile_loss(
    y_true: torch.Tensor,
    y_p10: torch.Tensor,
    y_p50: torch.Tensor,
    y_p90: torch.Tensor,
    mask: torch.Tensor | None = None,
    q_mean: object | None = None,
    bias_weight: float = 0.0,
) -> torch.Tensor:
    """Mean pinball loss over (0.1, 0.5, 0.9) plus optional normalized linear L1 and mass balance terms."""
    finite_mask = torch.isfinite(y_true)
    if mask is not None:
        valid = finite_mask & (mask > 0.5)
    else:
        valid = finite_mask

    valid_f = valid.to(dtype=y_p50.dtype)
    denom = valid_f.sum().clamp_min(1.0)
    y_safe = torch.where(valid, y_true.to(dtype=y_p50.dtype), torch.zeros_like(y_p50))

    total_pinball = torch.zeros((), device=y_p50.device, dtype=y_p50.dtype)
    for tau, pred in ((0.1, y_p10), (0.5, y_p50), (0.9, y_p90)):
        diff = y_safe - pred
        loss_q = torch.maximum(tau * diff, (tau - 1.0) * diff)
        total_pinball = total_pinball + (loss_q * valid_f).sum() / denom
    loss = total_pinball / 3.0

    if q_mean is not None:
        q_true_norm = torch.clamp(torch.exp(torch.clamp(y_safe, -10.0, 8.0)) - LOG_EPS, min=0.0)
        q_p50_norm = torch.clamp(torch.exp(torch.clamp(y_p50, -10.0, 8.0)) - LOG_EPS, min=0.0)
        aux_l1 = (torch.abs(q_p50_norm - q_true_norm) * valid_f).sum() / denom
        loss = loss + 0.15 * aux_l1

        if bias_weight > 0.0:
            q_true_clip = torch.clamp(q_true_norm, max=15.0)
            q_p50_clip = torch.clamp(q_p50_norm, max=15.0)
            mean_true = (q_true_clip * valid_f).sum() / denom
            mean_pred = (q_p50_clip * valid_f).sum() / denom
            batch_mean_bias = torch.abs(mean_pred - mean_true)
            aux_huber = (
                F.smooth_l1_loss(q_p50_clip, q_true_clip, reduction="none", beta=0.5) * valid_f
            ).sum() / denom
            loss = loss + float(bias_weight) * (batch_mean_bias + 0.5 * aux_huber)

    return loss


class RegionalLSTMForecaster:
    """Trainer, conformal calibrator, and predictor for RegionalHydroLSTM."""

    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
        seq_len: int = 180,
        horizon: int = 14,
        static_feature_names: Sequence[str] = STATIC_FEATURE_NAMES,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.static_feature_names: tuple[str, ...] = tuple(static_feature_names)

        self.model = RegionalHydroLSTM(
            dyn_dim=len(DYNAMIC_COLS),
            static_dim=len(self.static_feature_names),
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )
        self.dyn_mean = np.zeros(len(DYNAMIC_COLS), dtype=np.float64)
        self.dyn_std = np.ones(len(DYNAMIC_COLS), dtype=np.float64)
        self.static_mean = np.zeros(len(self.static_feature_names), dtype=np.float64)
        self.static_std = np.ones(len(self.static_feature_names), dtype=np.float64)
        self.conformal_margin = np.zeros(self.horizon, dtype=np.float64)

    @staticmethod
    def _select_device(device: str | torch.device | None) -> torch.device:
        return _select_device(device)

    def _standardize_dyn(self, arr: np.ndarray) -> np.ndarray:
        return ((arr - self.dyn_mean) / self.dyn_std).astype(np.float32)

    def _standardize_static(self, vec: np.ndarray) -> np.ndarray:
        return ((vec - self.static_mean) / self.static_std).astype(np.float32)

    def _assemble_batch(
        self,
        basin_data: list[dict[str, np.ndarray]],
        indices: Sequence[tuple[int, int]],
        seq_len: int,
        horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = len(indices)
        enc_dyn = np.empty((batch_size, seq_len, len(DYNAMIC_COLS)), dtype=np.float32)
        enc_y = np.empty((batch_size, seq_len), dtype=np.float32)
        enc_has_y = np.empty((batch_size, seq_len), dtype=np.float32)
        static = np.empty((batch_size, len(self.static_feature_names)), dtype=np.float32)
        dec_dyn = np.empty((batch_size, horizon, len(DYNAMIC_COLS)), dtype=np.float32)
        y_last = np.empty((batch_size,), dtype=np.float32)
        y_true = np.empty((batch_size, horizon), dtype=np.float32)
        y_mask = np.empty((batch_size, horizon), dtype=np.float32)

        for i, (b_idx, t) in enumerate(indices):
            b = basin_data[b_idx]
            s0 = t - seq_len + 1
            s1 = t + 1
            f1 = s1 + horizon

            enc_dyn[i] = b["dyn_z"][s0:s1]
            enc_y[i] = b["y_clean"][s0:s1]
            enc_has_y[i] = b["has_y"][s0:s1]
            static[i] = b["static_z"]
            dec_dyn[i] = b["dyn_dec_z"][s1:f1]
            y_last[i] = _last_valid_value(b["y_clean"][s0:s1], b["has_y"][s0:s1] > 0.5, default=0.0)
            y_true[i] = b["y_clean"][s1:f1]
            y_mask[i] = b["has_y"][s1:f1]

        return (
            torch.from_numpy(enc_dyn),
            torch.from_numpy(enc_y),
            torch.from_numpy(enc_has_y),
            torch.from_numpy(static),
            torch.from_numpy(dec_dyn),
            torch.from_numpy(y_last),
            torch.from_numpy(y_true),
            torch.from_numpy(y_mask),
        )

    def _eval_windows(
        self,
        basin_data: list[dict[str, np.ndarray]],
        windows: list[tuple[int, int]],
        seq_len: int,
        horizon: int,
        batch_size: int,
        dev: torch.device,
        bias_weight: float = 0.0,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        p10_list: list[np.ndarray] = []
        p50_list: list[np.ndarray] = []
        p90_list: list[np.ndarray] = []
        yt_list: list[np.ndarray] = []
        ym_list: list[np.ndarray] = []
        total_loss = 0.0
        total_valid = 0.0

        with torch.no_grad():
            for start in range(0, len(windows), batch_size):
                chunk = windows[start : start + batch_size]
                enc_dyn, enc_y, enc_has_y, static, dec_dyn, y_last, y_true, y_mask = self._assemble_batch(
                    basin_data, chunk, seq_len, horizon
                )
                enc_dyn = enc_dyn.to(dev)
                enc_y = enc_y.to(dev)
                enc_has_y = enc_has_y.to(dev)
                static = static.to(dev)
                dec_dyn = dec_dyn.to(dev)
                y_last = y_last.to(dev)
                y_true = y_true.to(dev)
                y_mask = y_mask.to(dev)

                p10, p50, p90 = self.model(enc_dyn, enc_y, enc_has_y, static, dec_dyn, y_last)
                loss = pinball_quantile_loss(
                    y_true, p10, p50, p90, mask=y_mask, q_mean=1.0, bias_weight=bias_weight
                )
                n_valid = float(y_mask.sum().item())
                total_loss += float(loss.item()) * max(n_valid, 1.0)
                total_valid += max(n_valid, 1.0)

                p10_list.append(p10.cpu().numpy())
                p50_list.append(p50.cpu().numpy())
                p90_list.append(p90.cpu().numpy())
                yt_list.append(y_true.cpu().numpy())
                ym_list.append(y_mask.cpu().numpy())

        mean_loss = total_loss / max(total_valid, 1.0)
        return (
            float(mean_loss),
            np.concatenate(p10_list, axis=0),
            np.concatenate(p50_list, axis=0),
            np.concatenate(p90_list, axis=0),
            np.concatenate(yt_list, axis=0),
            np.concatenate(ym_list, axis=0),
        )

    def fit(
        self,
        basin_frames: dict[str, pd.DataFrame],
        basin_metas: dict[str, dict],
        *,
        train_start: str = "2012-01-01",
        train_end: str = "2019-12-31",
        val_start: str = "2020-01-01",
        val_end: str = "2021-12-31",
        seq_len: int = 180,
        horizon: int = 14,
        stride_days: int = 5,
        epochs: int = 25,
        batch_size: int = 256,
        lr: float = 1.5e-3,
        bias_weight: float = 0.0,
        device: str | None = None,
        seed: int = 42,
    ) -> dict:
        """Fit the regional LSTM strictly on training splits and calibrate on validation."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        stride = max(1, int(stride_days))
        dev = self._select_device(device)

        train_start_ts = pd.Timestamp(train_start)
        train_end_ts = pd.Timestamp(train_end)
        val_start_ts = pd.Timestamp(val_start)
        val_end_ts = pd.Timestamp(val_end)

        raw_basins: list[dict[str, object]] = []
        train_dyn_chunks: list[np.ndarray] = []
        train_static_rows: list[np.ndarray] = []

        for sid, df in basin_frames.items():
            if df is None or len(df) == 0:
                continue
            meta = basin_metas.get(sid, {})
            frame = df.sort_index()
            idx = pd.DatetimeIndex(frame.index)

            weather_df = _prepare_weather_frame(
                frame,
                "precip_obs",
                "temp_obs",
                fallback_precip="precip_mm",
                fallback_temp="temp_c",
            )
            lat_deg = float(meta.get("lat", 46.0)) if meta.get("lat") is not None else 46.0
            if not math.isfinite(lat_deg):
                lat_deg = 46.0
            hypso = meta.get("hypso")
            upstream = frame.get("upstream_flow_m3s")
            dyn_df = build_dynamic_features(weather_df, hypso, lat_deg, upstream_flow=upstream)
            dyn_arr = dyn_df.loc[:, list(DYNAMIC_COLS)].to_numpy(dtype=np.float64)
            dyn_arr = np.where(np.isfinite(dyn_arr), dyn_arr, 0.0)

            q_mean = _resolve_q_mean(frame, meta, train_end=train_end)
            flow_vals = frame["flow_m3s"].to_numpy(dtype=np.float64)
            has_y = np.isfinite(flow_vals) & (flow_vals >= 0.0)
            y_norm = np.where(has_y, to_log_norm(np.where(has_y, flow_vals, 0.0), q_mean), 0.0)

            static_vec = extract_static_vector(meta, feature_names=self.static_feature_names)
            train_row_mask = idx <= train_end_ts
            if np.any(train_row_mask):
                train_dyn_chunks.append(dyn_arr[train_row_mask])
                train_static_rows.append(static_vec)

            raw_basins.append(
                {
                    "sid": sid,
                    "idx": idx,
                    "dyn": dyn_arr,
                    "y_clean": y_norm.astype(np.float32),
                    "has_y": has_y.astype(np.float32),
                    "static": static_vec,
                }
            )

        if not train_dyn_chunks:
            raise ValueError("No training rows found on or before train_end")

        all_train_dyn = np.concatenate(train_dyn_chunks, axis=0)
        self.dyn_mean = all_train_dyn.mean(axis=0)
        dyn_std = all_train_dyn.std(axis=0)
        self.dyn_std = np.where(dyn_std > 1e-6, dyn_std, 1.0)

        all_train_static = np.stack(train_static_rows, axis=0)
        self.static_mean = all_train_static.mean(axis=0)
        static_std = all_train_static.std(axis=0)
        self.static_std = np.where(static_std > 1e-6, static_std, 1.0)

        basin_data: list[dict[str, np.ndarray]] = []
        train_windows: list[tuple[int, int]] = []
        val_windows: list[tuple[int, int]] = []

        for b_idx, rb in enumerate(raw_basins):
            idx = rb["idx"]
            assert isinstance(idx, pd.DatetimeIndex)
            dyn_z = self._standardize_dyn(rb["dyn"])  # type: ignore[arg-type]
            dyn_dec_z = _mask_upstream_features(dyn_z)
            static_z = self._standardize_static(rb["static"])  # type: ignore[arg-type]
            has_y = rb["has_y"]
            assert isinstance(has_y, np.ndarray)

            basin_data.append(
                {
                    "dyn_z": dyn_z,
                    "dyn_dec_z": dyn_dec_z,
                    "y_clean": rb["y_clean"],  # type: ignore[dict-item]
                    "has_y": has_y,
                    "static_z": static_z,
                }
            )

            n_days = len(idx)
            max_t = n_days - self.horizon - 1
            for t in range(self.seq_len - 1, max_t + 1, stride):
                issue_ts = idx[t]
                end_ts = idx[t + self.horizon]
                fut_valid = bool(np.any(has_y[t + 1 : t + 1 + self.horizon] > 0.5))
                if not fut_valid:
                    continue
                if issue_ts >= train_start_ts and end_ts <= train_end_ts:
                    if np.any(has_y[t - self.seq_len + 1 : t + 1] > 0.5):
                        train_windows.append((b_idx, t))
                elif issue_ts >= val_start_ts and end_ts <= val_end_ts:
                    val_windows.append((b_idx, t))

        if not train_windows:
            raise ValueError("No valid training windows constructed for the given dates and seq_len/horizon")

        self.model = RegionalHydroLSTM(
            dyn_dim=len(DYNAMIC_COLS),
            static_dim=len(self.static_feature_names),
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(dev)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        n_epochs = max(1, int(epochs))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        rng = np.random.default_rng(seed)

        best_val_loss = float("inf")
        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
        bs = max(1, int(batch_size))

        for _ in range(n_epochs):
            self.model.train()
            order = rng.permutation(len(train_windows))
            for start in range(0, len(order), bs):
                batch_idx = order[start : start + bs]
                chunk = [train_windows[int(j)] for j in batch_idx]
                enc_dyn, enc_y, enc_has_y, static, dec_dyn, y_last, y_true, y_mask = self._assemble_batch(
                    basin_data, chunk, self.seq_len, self.horizon
                )
                enc_dyn = enc_dyn.to(dev)
                enc_y = enc_y.to(dev)
                enc_has_y = enc_has_y.to(dev)
                static = static.to(dev)
                dec_dyn = dec_dyn.to(dev)
                y_last = y_last.to(dev)
                y_true = y_true.to(dev)
                y_mask = y_mask.to(dev)

                optimizer.zero_grad(set_to_none=True)
                p10, p50, p90 = self.model(enc_dyn, enc_y, enc_has_y, static, dec_dyn, y_last)
                loss = pinball_quantile_loss(
                    y_true, p10, p50, p90, mask=y_mask, q_mean=1.0, bias_weight=bias_weight
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()

            if val_windows:
                val_loss, _, _, _, _, _ = self._eval_windows(
                    basin_data, val_windows, self.seq_len, self.horizon, bs, dev, bias_weight=bias_weight
                )
                if math.isfinite(val_loss) and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
            else:
                train_loss, _, _, _, _, _ = self._eval_windows(
                    basin_data, train_windows, self.seq_len, self.horizon, bs, dev, bias_weight=bias_weight
                )
                if math.isfinite(train_loss) and train_loss < best_val_loss:
                    best_val_loss = train_loss
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})

        self.model.load_state_dict(best_state)
        self.model.to(dev)

        if val_windows:
            best_val_loss, vp10, _, vp90, vyt, vym = self._eval_windows(
                basin_data, val_windows, self.seq_len, self.horizon, bs, dev, bias_weight=bias_weight
            )
            self.conformal_margin = _conformal_margin_per_lead(vyt, vp10, vp90, vym, coverage=0.80)
        else:
            best_val_loss = float("nan")
            self.conformal_margin = np.zeros(self.horizon, dtype=np.float64)

        return {
            "best_val_loss": float(best_val_loss),
            "epochs_run": int(n_epochs),
            "train_windows": int(len(train_windows)),
            "val_windows": int(len(val_windows)),
            "device": str(dev),
        }

    def _margin_for_horizon(self, horizon: int) -> np.ndarray:
        if len(self.conformal_margin) == 0:
            return np.zeros(horizon, dtype=np.float64)
        if len(self.conformal_margin) >= horizon:
            return np.asarray(self.conformal_margin[:horizon], dtype=np.float64)
        pad = np.full(horizon - len(self.conformal_margin), float(self.conformal_margin[-1]), dtype=np.float64)
        return np.concatenate([self.conformal_margin, pad])

    def predict(
        self,
        df: pd.DataFrame,
        meta: dict,
        issue_dates: list,
        *,
        horizon: int = 14,
        weather_mode: str = "nwp",
        device: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Generate probabilistic forecasts for each issue date."""
        if weather_mode not in ("nwp", "observed"):
            raise ValueError(f"weather_mode must be 'nwp' or 'observed', got {weather_mode!r}")

        n_issues = len(issue_dates)
        h_len = int(horizon)
        out_p10 = np.full((n_issues, h_len), np.nan, dtype=np.float64)
        out_p50 = np.full((n_issues, h_len), np.nan, dtype=np.float64)
        out_p90 = np.full((n_issues, h_len), np.nan, dtype=np.float64)
        if n_issues == 0 or h_len == 0 or len(df) == 0:
            return {"p10": out_p10, "p50": out_p50, "p90": out_p90}

        frame = df.sort_index()
        frame_idx = pd.DatetimeIndex(frame.index)
        obs_weather = _prepare_weather_frame(
            frame,
            "precip_obs",
            "temp_obs",
            fallback_precip="precip_mm",
            fallback_temp="temp_c",
        )
        lat_deg = float(meta.get("lat", 46.0)) if meta.get("lat") is not None else 46.0
        if not math.isfinite(lat_deg):
            lat_deg = 46.0
        hypso = meta.get("hypso")
        upstream = frame.get("upstream_flow_m3s")

        obs_dyn_df = build_dynamic_features(obs_weather, hypso, lat_deg, upstream_flow=upstream)
        obs_dyn_df = obs_dyn_df.loc[:, list(DYNAMIC_COLS)]

        q_mean = _resolve_q_mean(frame, meta)
        static_z = self._standardize_static(extract_static_vector(meta, feature_names=self.static_feature_names))

        if "flow_m3s" in frame.columns:
            flow_series = frame["flow_m3s"].astype(np.float64)
        else:
            flow_series = pd.Series(np.nan, index=frame_idx, dtype=np.float64)

        valid_rows: list[int] = []
        enc_dyn_list: list[np.ndarray] = []
        enc_y_list: list[np.ndarray] = []
        enc_has_list: list[np.ndarray] = []
        dec_dyn_list: list[np.ndarray] = []
        y_last_list: list[float] = []

        warmup_days = max(self.seq_len, 365)

        for i, issued in enumerate(issue_dates):
            t0 = pd.Timestamp(issued)
            past_idx = pd.date_range(t0 - pd.Timedelta(days=self.seq_len - 1), t0, freq="D")
            fut_idx = pd.date_range(t0 + pd.Timedelta(days=1), periods=h_len, freq="D")

            if weather_mode == "nwp":
                if "precip_nwp" not in frame.columns or "temp_nwp" not in frame.columns:
                    continue
                p_nwp = frame["precip_nwp"].reindex(fut_idx).to_numpy(dtype=np.float64)
                t_nwp = frame["temp_nwp"].reindex(fut_idx).to_numpy(dtype=np.float64)
                if np.any(~np.isfinite(p_nwp)) or np.any(~np.isfinite(t_nwp)):
                    continue

                warm_start = t0 - pd.Timedelta(days=warmup_days - 1)
                hist_idx = pd.date_range(warm_start, t0, freq="D")
                hist_weather = obs_weather.reindex(hist_idx)
                fut_weather = pd.DataFrame({"precip_mm": p_nwp, "temp_c": t_nwp}, index=fut_idx)
                comb_weather = pd.concat([hist_weather, fut_weather], axis=0)
                comb_dyn = build_dynamic_features(comb_weather, hypso, lat_deg, upstream_flow=None)
                fut_raw = comb_dyn.loc[fut_idx, list(DYNAMIC_COLS)].to_numpy(dtype=np.float64)
            else:
                fut_raw = obs_dyn_df.reindex(fut_idx).to_numpy(dtype=np.float64)

            past_raw = obs_dyn_df.reindex(past_idx).to_numpy(dtype=np.float64)
            past_raw = np.where(np.isfinite(past_raw), past_raw, 0.0)
            fut_raw = np.where(np.isfinite(fut_raw), fut_raw, 0.0)

            enc_dyn_z = self._standardize_dyn(past_raw)
            dec_dyn_z = _mask_upstream_features(self._standardize_dyn(fut_raw))

            q_past = flow_series.reindex(past_idx).to_numpy(dtype=np.float64)
            has_y = np.isfinite(q_past) & (q_past >= 0.0)
            y_past = np.where(has_y, to_log_norm(np.where(has_y, q_past, 0.0), q_mean), 0.0).astype(np.float32)

            valid_rows.append(i)
            enc_dyn_list.append(enc_dyn_z)
            enc_y_list.append(y_past)
            enc_has_list.append(has_y.astype(np.float32))
            dec_dyn_list.append(dec_dyn_z)
            y_last_list.append(_last_valid_value(y_past, has_y, default=0.0))

        if not valid_rows:
            return {"p10": out_p10, "p50": out_p50, "p90": out_p90}

        dev = self._select_device(device)
        self.model.to(dev)
        self.model.eval()

        enc_dyn_t = torch.from_numpy(np.stack(enc_dyn_list, axis=0)).to(dev)
        enc_y_t = torch.from_numpy(np.stack(enc_y_list, axis=0)).to(dev)
        enc_has_t = torch.from_numpy(np.stack(enc_has_list, axis=0)).to(dev)
        static_t = torch.from_numpy(np.repeat(static_z[None, :], len(valid_rows), axis=0)).to(dev)
        dec_dyn_t = torch.from_numpy(np.stack(dec_dyn_list, axis=0)).to(dev)
        y_last_t = torch.from_numpy(np.asarray(y_last_list, dtype=np.float32)).to(dev)

        with torch.no_grad():
            yp10_t, yp50_t, yp90_t = self.model(enc_dyn_t, enc_y_t, enc_has_t, static_t, dec_dyn_t, y_last_t)

        yp10 = yp10_t.cpu().numpy().astype(np.float64)
        yp50 = yp50_t.cpu().numpy().astype(np.float64)
        yp90 = yp90_t.cpu().numpy().astype(np.float64)

        margin = self._margin_for_horizon(h_len)[None, :]
        p10 = from_log_norm(yp10 - margin, q_mean)
        p50 = from_log_norm(yp50, q_mean)
        p90 = from_log_norm(yp90 + margin, q_mean)

        p10 = np.maximum(0.0, p10)
        p50 = np.maximum(0.0, p50)
        p90 = np.maximum(0.0, p90)
        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)

        for row_pos, out_idx in enumerate(valid_rows):
            out_p10[out_idx] = p10[row_pos]
            out_p50[out_idx] = p50[row_pos]
            out_p90[out_idx] = p90[row_pos]

        return {"p10": out_p10, "p50": out_p50, "p90": out_p90}

    def save(self, path: str | Path) -> None:
        """Save model weights, config, scalers, and conformal margins."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "seq_len": self.seq_len,
                "horizon": self.horizon,
                "dyn_dim": len(DYNAMIC_COLS),
                "static_dim": len(self.static_feature_names),
                "static_feature_names": list(self.static_feature_names),
                "dynamic_cols": list(DYNAMIC_COLS),
                "log_eps": LOG_EPS,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "dyn_mean": self.dyn_mean.tolist(),
            "dyn_std": self.dyn_std.tolist(),
            "static_mean": self.static_mean.tolist(),
            "static_std": self.static_std.tolist(),
            "conformal_margin": self.conformal_margin.tolist(),
        }
        torch.save(payload, target)

    @classmethod
    def load(cls, path: str | Path) -> RegionalLSTMForecaster:
        """Load a saved RegionalLSTMForecaster checkpoint (.pt or .pt.gz, fp32 or fp16)."""
        ckpt_path = Path(path)
        if ckpt_path.suffix == ".gz":
            raw = gzip.decompress(ckpt_path.read_bytes())
            payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        else:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        static_names = tuple(cfg.get("static_feature_names", STATIC_FEATURE_NAMES))
        obj = cls(
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"]),
            seq_len=int(cfg["seq_len"]),
            horizon=int(cfg["horizon"]),
            static_feature_names=static_names,
        )
        state_dict = {
            k: (v.float() if torch.is_tensor(v) and v.dtype in (torch.float16, torch.bfloat16) else v)
            for k, v in payload["state_dict"].items()
        }
        obj.model.load_state_dict(state_dict)
        obj.dyn_mean = np.asarray(payload["dyn_mean"], dtype=np.float64)
        obj.dyn_std = np.asarray(payload["dyn_std"], dtype=np.float64)
        obj.static_mean = np.asarray(payload["static_mean"], dtype=np.float64)
        obj.static_std = np.asarray(payload["static_std"], dtype=np.float64)
        obj.conformal_margin = np.asarray(payload["conformal_margin"], dtype=np.float64)
        return obj
