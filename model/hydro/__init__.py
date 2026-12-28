"""MIT clean hydrological features and probabilistic forecasting models."""

from model.hydro.adapter import to_forecast_record
from model.hydro.ensemble import QuantileEnsemble
from model.hydro.features import (
    STATIC_FEATURE_NAMES,
    build_dynamic_features,
    elevation_snow_model,
    extract_static_vector,
)
from model.hydro.hybrid_residual import (
    HybridResidualForecaster,
    HybridResidualNet,
    build_tabular_samples,
)
from model.hydro.regional_lstm import (
    DYNAMIC_COLS,
    RegionalHydroLSTM,
    RegionalLSTMForecaster,
)
from model.hydro.timestral_adapter import (
    TimestralHydroAdapter,
    build_timestral_adapter_samples,
)
from model.hydro.timestral_lora import (
    LoRALinear,
    TimestralLoRAFineTuner,
    enable_mps_float32_scaler,
    inject_lora,
)
from model.hydro.timestral_seq_adapter import (
    TimestralSeqAdapter,
    TimestralSeqAdapterNet,
)

__all__ = [
    "DYNAMIC_COLS",
    "HybridResidualForecaster",
    "HybridResidualNet",
    "LoRALinear",
    "QuantileEnsemble",
    "RegionalHydroLSTM",
    "RegionalLSTMForecaster",
    "STATIC_FEATURE_NAMES",
    "TimestralHydroAdapter",
    "TimestralLoRAFineTuner",
    "TimestralSeqAdapter",
    "TimestralSeqAdapterNet",
    "build_dynamic_features",
    "build_tabular_samples",
    "build_timestral_adapter_samples",
    "elevation_snow_model",
    "enable_mps_float32_scaler",
    "extract_static_vector",
    "inject_lora",
    "to_forecast_record",
]
