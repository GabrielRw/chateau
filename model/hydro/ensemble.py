"""MIT clean convex quantile ensemble with split conformal calibration.

Combines quantile forecasts (p10, p50, p90) from multiple model families in
log normalized flow space using non negative simplex weights learned on
validation pinball loss, followed by per lead split conformal calibration
targeting the requested coverage level.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from model.hydro.hybrid_residual import LOG_NORM_EPS, from_log_norm, to_log_norm

QUANTILES: tuple[tuple[str, float], ...] = (
    ("p10", 0.1),
    ("p50", 0.5),
    ("p90", 0.9),
)


def _mean_pinball_np(
    y_true: np.ndarray,
    preds_by_q: dict[str, np.ndarray],
    mask: np.ndarray,
) -> float:
    if not mask.any():
        return float("inf")
    total = 0.0
    for key, q in QUANTILES:
        diff = y_true[mask] - preds_by_q[key][mask]
        loss = np.maximum(q * diff, (q - 1.0) * diff)
        total += float(np.mean(loss))
    return total / float(len(QUANTILES))


def _fit_simplex_weights(
    member_logs: dict[str, np.ndarray],
    y_log: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Solve convex simplex optimization minimizing mean pinball loss."""
    k_models = member_logs["p50"].shape[0]
    if k_models == 1:
        return np.array([1.0], dtype=np.float64)
    if not mask.any():
        return np.full(k_models, 1.0 / float(k_models), dtype=np.float64)

    p_flat = {key: member_logs[key][:, mask] for key, _ in QUANTILES}
    y_flat = y_log[mask]

    def objective(weights: np.ndarray) -> float:
        total = 0.0
        for key, q in QUANTILES:
            blend = weights @ p_flat[key]
            diff = y_flat - blend
            loss = np.maximum(q * diff, (q - 1.0) * diff)
            total += float(np.mean(loss))
        return total / float(len(QUANTILES))

    w0 = np.full(k_models, 1.0 / float(k_models), dtype=np.float64)
    bounds = [(0.0, 1.0)] * k_models
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 300},
    )
    w = np.clip(res.x if res.success else w0, 0.0, None)
    s = float(np.sum(w))
    if not np.isfinite(s) or s <= 0.0:
        return np.full(k_models, 1.0 / float(k_models), dtype=np.float64)
    return w / s


def _to_log_stack(
    preds_list: Sequence[dict[str, np.ndarray]],
    q_means: np.ndarray,
    eps: float,
) -> dict[str, np.ndarray]:
    qm = np.maximum(np.asarray(q_means, dtype=np.float64), 1e-4)[:, None]
    out: dict[str, np.ndarray] = {}
    for key, _ in QUANTILES:
        mats = []
        for pred in preds_list:
            arr = np.asarray(pred[key], dtype=np.float64)
            finite = np.isfinite(arr)
            clean = np.where(finite, np.maximum(arr, 0.0), 0.0)
            log_arr = np.where(finite, to_log_norm(clean, qm, eps=eps), np.nan)
            mats.append(log_arr)
        out[key] = np.stack(mats, axis=0)  # (K, N, H)
    return out


class QuantileEnsemble:
    """Convex quantile blend in log normalized space with split conformal margins."""

    def __init__(
        self,
        *,
        coverage_target: float = 0.80,
        eps: float = LOG_NORM_EPS,
    ) -> None:
        self.coverage_target = float(coverage_target)
        self.eps = float(eps)
        self.global_weights: np.ndarray | None = None
        self.regime_weights: dict[str, np.ndarray] = {}
        self.per_regime: bool = False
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

    def _blend_logs(
        self,
        member_logs: dict[str, np.ndarray],
        regimes: Sequence[str] | np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        assert self.global_weights is not None
        _, n_samples, horizon = member_logs["p50"].shape
        blended = {key: np.full((n_samples, horizon), np.nan, dtype=np.float64) for key, _ in QUANTILES}

        if not self.per_regime or regimes is None:
            w = self.global_weights
            for key, _ in QUANTILES:
                blended[key] = np.tensordot(w, member_logs[key], axes=(0, 0))
        else:
            reg_arr = np.asarray(regimes)
            for reg in np.unique(reg_arr):
                idx = np.where(reg_arr == reg)[0]
                w = self.regime_weights.get(str(reg), self.global_weights)
                for key, _ in QUANTILES:
                    blended[key][idx] = np.tensordot(w, member_logs[key][:, idx, :], axes=(0, 0))

        # Enforce non crossing quantiles after blending.
        blended["p10"] = np.minimum(blended["p10"], blended["p50"])
        blended["p90"] = np.maximum(blended["p90"], blended["p50"])
        return blended

    def fit(
        self,
        val_preds_list: Sequence[dict[str, np.ndarray]],
        y_val: np.ndarray,
        q_means: np.ndarray,
        *,
        regimes: Sequence[str] | np.ndarray | None = None,
        per_regime: bool = False,
    ) -> dict[str, Any]:
        if not val_preds_list:
            raise ValueError("val_preds_list must contain at least one model")

        self.per_regime = bool(per_regime and regimes is not None)
        qm = np.maximum(np.asarray(q_means, dtype=np.float64), 1e-4)
        y_arr = np.asarray(y_val, dtype=np.float64)
        y_finite = np.isfinite(y_arr)
        y_log = np.where(
            y_finite,
            to_log_norm(np.where(y_finite, np.maximum(y_arr, 0.0), 0.0), qm[:, None], eps=self.eps),
            np.nan,
        )

        member_logs = _to_log_stack(val_preds_list, qm, eps=self.eps)
        all_finite = np.ones_like(y_finite, dtype=bool)
        for key, _ in QUANTILES:
            all_finite &= np.isfinite(member_logs[key]).all(axis=0)
        valid_mask = y_finite & all_finite

        self.global_weights = _fit_simplex_weights(member_logs, y_log, valid_mask)
        self.regime_weights = {}
        if self.per_regime and regimes is not None:
            reg_arr = np.asarray(regimes)
            for reg in sorted({str(r) for r in reg_arr}):
                rmask = valid_mask & (reg_arr[:, None] == reg)
                if int(rmask.sum()) >= 5:
                    self.regime_weights[reg] = _fit_simplex_weights(member_logs, y_log, rmask)
                else:
                    self.regime_weights[reg] = self.global_weights.copy()

        blended = self._blend_logs(member_logs, regimes)
        margins, cov_before, cov_after = self._calibrate_conformal(
            y_log,
            blended["p10"],
            blended["p90"],
        )
        self.conformal_margin = margins
        val_pinball = _mean_pinball_np(y_log, blended, valid_mask)

        return {
            "per_regime": self.per_regime,
            "global_weights": [round(float(x), 6) for x in self.global_weights],
            "regime_weights": {
                reg: [round(float(x), 6) for x in w]
                for reg, w in self.regime_weights.items()
            },
            "val_pinball_log": round(float(val_pinball), 6),
            "val_coverage_before": round(float(cov_before), 4),
            "val_coverage_after": round(float(cov_after), 4),
            "conformal_margin": [round(float(x), 6) for x in margins],
        }

    def predict(
        self,
        preds_list: Sequence[dict[str, np.ndarray]],
        q_means: np.ndarray,
        *,
        regimes: Sequence[str] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        if self.global_weights is None or self.conformal_margin is None:
            raise RuntimeError("QuantileEnsemble must be fitted before predict()")

        qm = np.maximum(np.asarray(q_means, dtype=np.float64), 1e-4)
        member_logs = _to_log_stack(preds_list, qm, eps=self.eps)
        blended = self._blend_logs(member_logs, regimes)
        margins = self.conformal_margin[None, :]

        p50_l = blended["p50"]
        p10_l = np.minimum(blended["p10"] - margins, p50_l)
        p90_l = np.maximum(blended["p90"] + margins, p50_l)

        out: dict[str, np.ndarray] = {}
        for key, arr_l in (("p10", p10_l), ("p50", p50_l), ("p90", p90_l)):
            finite = np.isfinite(arr_l)
            vals = np.full_like(arr_l, np.nan, dtype=np.float64)
            if finite.any():
                clean_l = np.where(finite, arr_l, 0.0)
                vals_full = from_log_norm(clean_l, qm[:, None], eps=self.eps)
                vals[finite] = vals_full[finite]
            out[key] = vals
        return out
