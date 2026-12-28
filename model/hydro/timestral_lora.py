"""MIT clean LoRA fine tuning wrapper for Timestral-28M in hydrology.

Injects low rank adapters into transformer linear projections (wQKV, wO, w12, w3),
freezes base weights, patches causal normalization to float32 on Apple Silicon MPS,
and trains in log normalized flow space with pinball quantile loss and per lead
split conformal calibration.
"""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model.hydro.hybrid_residual import LOG_NORM_EPS, from_log_norm, to_log_norm

TRAIN_QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
COVERAGE_TARGET = 0.80
TARGET_MODULES: tuple[str, ...] = ("wQKV", "wO", "w12", "w3")


class LoRALinear(nn.Module):
    """Frozen nn.Linear augmented with zero initialized low rank adapters."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (self.dropout(x) @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + self.scaling * lora_out


def _replace_matching_linears(
    root: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: tuple[str, ...],
) -> int:
    replaced = 0
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear) and name in target_modules:
            setattr(root, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        elif not isinstance(child, LoRALinear):
            replaced += _replace_matching_linears(
                child,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
            )
    return replaced


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules: tuple[str, ...] = TARGET_MODULES,
) -> tuple[int, int]:
    """Freeze all model weights and inject LoRA adapters into target linear layers.

    Applies to model.transformer when present, otherwise across model.
    Returns (trainable_params, total_params).
    """
    for param in model.parameters():
        param.requires_grad_(False)
    scope = getattr(model, "transformer", model)
    _replace_matching_linears(
        scope,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a CPU cloned state dict containing only LoRA adapter parameters."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if "lora_a" in k or "lora_b" in k
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load saved LoRA adapter tensors into an already injected model."""
    model.load_state_dict(state, strict=False)


def enable_mps_float32_scaler() -> None:
    """Patch Timestral causal statistics to use float32 on Apple Silicon MPS."""
    import timestral.scaler as ts_scaler

    if getattr(ts_scaler.compute_causal_statistics, "_mps_patched", False):
        return
    orig_fn = ts_scaler.compute_causal_statistics

    def mps_safe_causal_stats(
        data: torch.Tensor,
        observation_mask: torch.Tensor,
        minimum_scale: float,
        stabilize_with_global: bool,
        scale_factor_exponent: float = 10.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if data.device.type != "mps":
            return orig_fn(
                data,
                observation_mask,
                minimum_scale,
                stabilize_with_global,
                scale_factor_exponent,
            )
        weights = torch.ones_like(data) * observation_mask
        with torch.no_grad():
            x = data.to(torch.float32)
            w = weights.to(torch.float32)
            weighted = w * x
            cum_w = torch.cumsum(w, dim=-1)
            cum_x = torch.cumsum(weighted, dim=-1)
            denominator = cum_w.clamp_min(1.0)
            means = cum_x / denominator
            shifted = torch.zeros_like(means)
            shifted[..., 1:] = means[..., :-1]
            increment = (x - shifted) * (x - means) * w
            m2 = torch.cumsum(increment, dim=-1)
            variance = (m2 / torch.clamp(denominator - 1.0, min=1.0)).clamp_min(0.0)
            scales = torch.sqrt(variance).clamp(min=minimum_scale)
            if stabilize_with_global:
                lo, hi = 10.0 ** (-scale_factor_exponent), 10.0**scale_factor_exponent
                global_den = (weights * observation_mask).sum(-1, keepdim=True).clamp_min(1.0)
                global_means = torch.nan_to_num(weighted.sum(-1, keepdim=True) / global_den)
                global_var = (
                    ((x - global_means) * weights * observation_mask) ** 2
                ).sum(-1, keepdim=True) / global_den
                global_scale = torch.sqrt(global_var + minimum_scale).expand_as(scales)
                floor = torch.max(
                    torch.tensor(minimum_scale, device=scales.device, dtype=scales.dtype),
                    global_scale * lo,
                )
                scales = torch.clamp(scales, min=floor, max=global_scale * hi)
            return means.to(data.dtype), scales.to(data.dtype)

    mps_safe_causal_stats._mps_patched = True  # type: ignore[attr-defined]
    ts_scaler.compute_causal_statistics = mps_safe_causal_stats


def pack_hydro_batch(
    flow_ctx: torch.Tensor,
    flow_obs: torch.Tensor,
    cov_ctx: torch.Tensor,
    cov_fut: torch.Tensor,
    *,
    horizon: int,
    patch_size: int,
    role_target: int,
    role_known_cov: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack (B, T) log flow and (B, C, T) / (B, C, H) weather covariates for predict_block."""
    bsz, ctx_len = flow_ctx.shape
    n_cov = int(cov_ctx.shape[1])
    rows_per_sample = 1 + n_cov
    h_len = patch_size
    device = flow_ctx.device
    dtype = flow_ctx.dtype

    # Interleave (1 + C) rows per sample: [target flow, cov_0, ..., cov_{C-1}]
    inputs = torch.cat([flow_ctx.unsqueeze(1), cov_ctx], dim=1).reshape(bsz * rows_per_sample, ctx_len)
    cov_obs = torch.ones((bsz, n_cov, ctx_len), device=device, dtype=torch.bool)
    observed = torch.cat([flow_obs.unsqueeze(1), cov_obs], dim=1).reshape(bsz * rows_per_sample, ctx_len)

    group_ids = torch.arange(bsz, device=device, dtype=torch.long).repeat_interleave(rows_per_sample)
    role_ids = torch.tensor(
        [role_target] + [role_known_cov] * n_cov, device=device, dtype=torch.long
    ).repeat(bsz)

    known_future = torch.zeros((bsz, rows_per_sample, h_len), device=device, dtype=dtype)
    known_future[:, 1:, :horizon] = cov_fut[:, :, :horizon]
    known_future = known_future.reshape(bsz * rows_per_sample, h_len)

    known_future_mask = torch.zeros((bsz, rows_per_sample, h_len), device=device, dtype=torch.bool)
    known_future_mask[:, 1:, :horizon] = True
    known_future_mask = known_future_mask.reshape(bsz * rows_per_sample, h_len)

    return inputs, observed, group_ids, role_ids, known_future, known_future_mask


def _pinball_loss_multi(
    y_true: torch.Tensor,
    preds: torch.Tensor,
    mask: torch.Tensor,
    quantiles: tuple[float, ...],
) -> torch.Tensor:
    """Mean pinball loss over preds shaped (B, H, Q)."""
    q_t = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype).view(1, 1, -1)
    diff = y_true.unsqueeze(-1) - preds
    loss = torch.maximum(q_t * diff, (q_t - 1.0) * diff)
    m = mask.unsqueeze(-1)
    return (loss * m).sum() / (m.sum() * len(quantiles)).clamp_min(1.0)


def _select_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TimestralLoRAFineTuner:
    """LoRA fine tuner wrapping a TimestralModel in log normalized flow space."""

    def __init__(
        self,
        model: nn.Module,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        horizon: int = 14,
        coverage_target: float = COVERAGE_TARGET,
        eps: float = LOG_NORM_EPS,
    ) -> None:
        self.model = model
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.dropout = float(dropout)
        self.horizon = int(horizon)
        self.coverage_target = float(coverage_target)
        self.eps = float(eps)

        self.trainable_params, self.total_params = inject_lora(
            self.model,
            rank=self.rank,
            alpha=self.alpha,
            dropout=self.dropout,
        )
        knots = tuple(float(q) for q in self.model.config.quantile_knots)
        self.train_q_idx = tuple(knots.index(q) for q in TRAIN_QUANTILES)
        self.q10_idx = knots.index(0.1)
        self.q50_idx = knots.index(0.5)
        self.q90_idx = knots.index(0.9)
        self.conformal_margin: np.ndarray | None = None

    def _calibrate_conformal(
        self,
        y_log: np.ndarray,
        p10_log: np.ndarray,
        p90_log: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        horizon = y_log.shape[1]
        alpha = 1.0 - self.coverage_target
        margins = np.zeros(horizon, dtype=np.float64)
        valid_all = np.isfinite(y_log) & np.isfinite(p10_log) & np.isfinite(p90_log)
        cov_before = (
            float(((y_log[valid_all] >= p10_log[valid_all]) & (y_log[valid_all] <= p90_log[valid_all])).mean())
            if valid_all.any()
            else float("nan")
        )
        for h in range(horizon):
            m = valid_all[:, h]
            if int(m.sum()) < 5:
                margins[h] = 0.0
                continue
            scores = np.maximum(p10_log[m, h] - y_log[m, h], y_log[m, h] - p90_log[m, h])
            n = len(scores)
            q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
            margins[h] = float(np.quantile(scores, q_level))

        adj_p10 = np.minimum(p10_log - margins[None, :], p90_log + margins[None, :])
        adj_p90 = np.maximum(p90_log + margins[None, :], adj_p10)
        cov_after = (
            float(((y_log[valid_all] >= adj_p10[valid_all]) & (y_log[valid_all] <= adj_p90[valid_all])).mean())
            if valid_all.any()
            else float("nan")
        )
        return margins, cov_before, cov_after

    @torch.no_grad()
    def _predict_log_raw(
        self,
        data: dict[str, np.ndarray],
        *,
        batch_size: int = 32,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from timestral.model import ROLE_KNOWN_COV, ROLE_TARGET

        self.model.eval()
        flow_ctx = data["flow_ctx"]
        flow_obs = data["flow_obs"]
        cov_ctx = data["cov_ctx"]
        cov_fut = data["cov_fut"]
        valid = data["valid"].astype(bool)
        n = len(flow_ctx)
        ps = int(self.model.config.patch_size)

        p10 = np.full((n, self.horizon), np.nan, dtype=np.float64)
        p50 = np.full((n, self.horizon), np.nan, dtype=np.float64)
        p90 = np.full((n, self.horizon), np.nan, dtype=np.float64)

        idx_valid = np.where(valid)[0]
        for start in range(0, len(idx_valid), batch_size):
            ids = idx_valid[start : start + batch_size]
            fc = torch.from_numpy(flow_ctx[ids]).to(device=device, dtype=torch.float32)
            fo = torch.from_numpy(flow_obs[ids]).to(device=device, dtype=torch.bool)
            cc = torch.from_numpy(cov_ctx[ids]).to(device=device, dtype=torch.float32)
            cf = torch.from_numpy(cov_fut[ids]).to(device=device, dtype=torch.float32)
            inputs, obs, gids, rids, kfut, kmask = pack_hydro_batch(
                fc, fo, cc, cf,
                horizon=self.horizon,
                patch_size=ps,
                role_target=ROLE_TARGET,
                role_known_cov=ROLE_KNOWN_COV,
            )
            preds = self.model.predict_block(
                inputs, obs, gids, 1, role_ids=rids, known_future=kfut, known_future_mask=kmask
            )
            tgt = preds[rids == ROLE_TARGET, : self.horizon, :].detach().cpu().numpy()
            p10[ids] = tgt[:, :, self.q10_idx]
            p50[ids] = tgt[:, :, self.q50_idx]
            p90[ids] = tgt[:, :, self.q90_idx]
        return p10, p50, p90

    def fit(
        self,
        train_data: dict[str, np.ndarray],
        val_data: dict[str, np.ndarray],
        *,
        epochs: int = 6,
        max_epoch1_seconds: float = 180.0,
        batch_size: int = 16,
        lr: float = 2e-4,
        weight_decay: float = 1e-2,
        device: str | torch.device | None = None,
        ckpt_path: str | Path | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        from timestral.model import ROLE_KNOWN_COV, ROLE_TARGET

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        dev = _select_device(device)
        if dev.type == "mps":
            enable_mps_float32_scaler()
        self.model.to(dev)
        ps = int(self.model.config.patch_size)

        tr_keep = train_data["valid"].astype(bool) & np.isfinite(train_data["y_true_log"]).any(axis=1)
        va_keep = val_data["valid"].astype(bool) & np.isfinite(val_data["y_true_log"]).any(axis=1)

        tr_ds = TensorDataset(
            torch.from_numpy(train_data["flow_ctx"][tr_keep].astype(np.float32)),
            torch.from_numpy(train_data["flow_obs"][tr_keep].astype(bool)),
            torch.from_numpy(train_data["cov_ctx"][tr_keep].astype(np.float32)),
            torch.from_numpy(train_data["cov_fut"][tr_keep].astype(np.float32)),
            torch.from_numpy(np.nan_to_num(train_data["y_true_log"][tr_keep], nan=0.0).astype(np.float32)),
            torch.from_numpy(np.isfinite(train_data["y_true_log"][tr_keep]).astype(np.float32)),
        )
        va_sub = {k: v[va_keep] for k, v in val_data.items()}
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        planned_epochs = int(epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(planned_epochs, 1))

        best_val = float("inf")
        best_epoch = 0
        best_lora_state: dict[str, torch.Tensor] | None = None
        train_losses: list[float] = []
        val_losses: list[float] = []
        epoch_seconds: list[float] = []

        # Baseline zero shot val loss before LoRA updates.
        va_y = va_sub["y_true_log"]
        va_mask = np.isfinite(va_y)
        p10_0, p50_0, p90_0 = self._predict_log_raw(va_sub, batch_size=32, device=dev)
        zs_val_pinball = float(
            np.mean([
                np.mean(np.maximum(q * (va_y[va_mask] - arr[va_mask]), (q - 1.0) * (va_y[va_mask] - arr[va_mask])))
                for q, arr in ((0.1, p10_0), (0.5, p50_0), (0.9, p90_0))
            ])
        )
        print(f"  LoRA epoch 0 (zero shot log space) val_pinball={zs_val_pinball:.5f}", flush=True)

        ep = 0
        while ep < planned_epochs:
            ep += 1
            t_ep = time.perf_counter()
            self.model.train()
            ep_loss = 0.0
            n_batches = 0
            for fc, fo, cc, cf, by, bm in tr_loader:
                fc = fc.to(dev)
                fo = fo.to(dev)
                cc = cc.to(dev)
                cf = cf.to(dev)
                by = by.to(dev)
                bm = bm.to(dev)
                inputs, obs, gids, rids, kfut, kmask = pack_hydro_batch(
                    fc, fo, cc, cf,
                    horizon=self.horizon,
                    patch_size=ps,
                    role_target=ROLE_TARGET,
                    role_known_cov=ROLE_KNOWN_COV,
                )
                optimizer.zero_grad()
                preds = self.model.predict_block(
                    inputs, obs, gids, 1, role_ids=rids, known_future=kfut, known_future_mask=kmask
                )
                tgt = preds[rids == ROLE_TARGET, : self.horizon, :][:, :, self.train_q_idx]
                loss = _pinball_loss_multi(by, tgt, bm, TRAIN_QUANTILES)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non finite LoRA loss encountered at epoch {ep}, batch {n_batches}")
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_batches += 1
            if dev.type == "mps":
                torch.mps.synchronize()
            scheduler.step()

            tr_loss = ep_loss / max(n_batches, 1)
            train_losses.append(round(tr_loss, 6))

            p10_v, p50_v, p90_v = self._predict_log_raw(va_sub, batch_size=32, device=dev)
            v_loss = float(
                np.mean([
                    np.mean(np.maximum(q * (va_y[va_mask] - arr[va_mask]), (q - 1.0) * (va_y[va_mask] - arr[va_mask])))
                    for q, arr in ((0.1, p10_v), (0.5, p50_v), (0.9, p90_v))
                ])
            )
            val_losses.append(round(v_loss, 6))
            dt_ep = time.perf_counter() - t_ep
            epoch_seconds.append(round(dt_ep, 2))
            print(f"  LoRA epoch {ep}/{planned_epochs}: train={tr_loss:.5f} val_pinball={v_loss:.5f} ({dt_ep:.1f}s)", flush=True)

            if v_loss < best_val:
                best_val = v_loss
                best_epoch = ep
                best_lora_state = copy.deepcopy(extract_lora_state_dict(self.model))
                if ckpt_path is not None:
                    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(best_lora_state, Path(ckpt_path))

            if ep == 1 and dt_ep > max_epoch1_seconds and planned_epochs > 4:
                planned_epochs = 4
                print(f"  Epoch 1 took {dt_ep:.1f}s > {max_epoch1_seconds:.0f}s; adjusting total epochs to {planned_epochs}.", flush=True)

        if best_lora_state is not None:
            load_lora_state_dict(self.model, best_lora_state)

        p10_va, _, p90_va = self._predict_log_raw(va_sub, batch_size=32, device=dev)
        margins, cov_before, cov_after = self._calibrate_conformal(va_y, p10_va, p90_va)
        self.conformal_margin = margins

        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "trainable_params": self.trainable_params,
            "total_params": self.total_params,
            "trainable_pct": round(100.0 * self.trainable_params / max(self.total_params, 1), 3),
            "epochs_run": len(train_losses),
            "best_epoch": best_epoch,
            "zero_shot_val_pinball_log": round(zs_val_pinball, 6),
            "best_val_pinball_log": round(best_val, 6),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "epoch_seconds": epoch_seconds,
            "n_train_windows": int(tr_keep.sum()),
            "n_val_windows": int(va_keep.sum()),
            "val_coverage_before": round(cov_before, 4),
            "val_coverage_after": round(cov_after, 4),
            "conformal_margin": [round(float(x), 6) for x in margins],
            "device": str(dev),
        }

    def predict(
        self,
        data: dict[str, np.ndarray],
        *,
        batch_size: int = 32,
        device: str | torch.device | None = None,
    ) -> dict[str, np.ndarray]:
        if self.conformal_margin is None:
            raise RuntimeError("TimestralLoRAFineTuner must be fitted before predict()")
        dev = _select_device(device)
        p10_l, p50_l, p90_l = self._predict_log_raw(data, batch_size=batch_size, device=dev)
        margins = self.conformal_margin[None, :]
        p10_l = np.minimum(p10_l - margins, p50_l)
        p90_l = np.maximum(p90_l + margins, p50_l)
        qm = np.maximum(np.asarray(data["q_mean"], dtype=np.float64), 1e-4)[:, None]

        out: dict[str, np.ndarray] = {}
        for key, arr_l in (("p10", p10_l), ("p50", p50_l), ("p90", p90_l)):
            finite = np.isfinite(arr_l)
            vals = np.full_like(arr_l, np.nan, dtype=np.float64)
            if finite.any():
                vals_full = from_log_norm(np.where(finite, arr_l, 0.0), qm, eps=self.eps)
                vals[finite] = vals_full[finite]
            out[key] = vals
        return out
