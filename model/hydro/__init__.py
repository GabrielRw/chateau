"""MIT clean hydrological features and probabilistic forecasting models.

Exports are resolved lazily via PEP 562 so lightweight callers (for example,
importing ``model.hydro.features`` from Streamlit Community Cloud) do not pull
in ``torch`` or optional training dependencies.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DYNAMIC_COLS": ("model.hydro.regional_lstm", "DYNAMIC_COLS"),
    "HybridResidualForecaster": (
        "model.hydro.hybrid_residual",
        "HybridResidualForecaster",
    ),
    "HybridResidualNet": ("model.hydro.hybrid_residual", "HybridResidualNet"),
    "LoRALinear": ("model.hydro.timestral_lora", "LoRALinear"),
    "QuantileEnsemble": ("model.hydro.ensemble", "QuantileEnsemble"),
    "RegionalHydroLSTM": ("model.hydro.regional_lstm", "RegionalHydroLSTM"),
    "RegionalLSTMForecaster": (
        "model.hydro.regional_lstm",
        "RegionalLSTMForecaster",
    ),
    "STATIC_FEATURE_NAMES": ("model.hydro.features", "STATIC_FEATURE_NAMES"),
    "TimestralHydroAdapter": (
        "model.hydro.timestral_adapter",
        "TimestralHydroAdapter",
    ),
    "TimestralLoRAFineTuner": (
        "model.hydro.timestral_lora",
        "TimestralLoRAFineTuner",
    ),
    "TimestralSeqAdapter": (
        "model.hydro.timestral_seq_adapter",
        "TimestralSeqAdapter",
    ),
    "TimestralSeqAdapterNet": (
        "model.hydro.timestral_seq_adapter",
        "TimestralSeqAdapterNet",
    ),
    "build_dynamic_features": (
        "model.hydro.features",
        "build_dynamic_features",
    ),
    "build_tabular_samples": (
        "model.hydro.hybrid_residual",
        "build_tabular_samples",
    ),
    "build_timestral_adapter_samples": (
        "model.hydro.timestral_adapter",
        "build_timestral_adapter_samples",
    ),
    "elevation_snow_model": ("model.hydro.features", "elevation_snow_model"),
    "enable_mps_float32_scaler": (
        "model.hydro.timestral_lora",
        "enable_mps_float32_scaler",
    ),
    "extract_static_vector": ("model.hydro.features", "extract_static_vector"),
    "inject_lora": ("model.hydro.timestral_lora", "inject_lora"),
    "to_forecast_record": ("model.hydro.adapter", "to_forecast_record"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
