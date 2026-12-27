# 30 Basin CAMELS-FR Benchmark Report

Preregistered evaluation on 30 stratified French gauging stations across 5 regimes:
`alpine_snow`, `karst_groundwater`, `mediterranean_dry`, `large_mainstem`, and `oceanic_pluvial` (6 stations each).

* Train period: `2012-01-01` to `2019-12-31` (warmup from `2011-01-01`)
* Validation and conformal calibration period: `2020-01-01` to `2021-12-31`
* Held out test period: `2022-06-01` to `2025-11-30` (non overlapping 14 day windows)
* Weather inputs on held out test: **archived operational OpenMeteo NWP forecasts** (primary operational comparison) and **observed oracle weather** (diagnostic).

## Primary Comparison: Archived NWP Forecasts (Median across 30 stations)

| Model | KGE ↑ | NSE ↑ | log NSE ↑ | MAE ↓ | CRPS ↓ | 80% Cov (target 0.80) | Peak Timing MAE (d) ↓ | Low KGE ↑ | High KGE ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gr6j_cemaneige` | 0.510 | 0.379 | 0.400 | 0.903 | 0.903 | 0.00 | 3.08 | -1.855 | 0.237 |
| `gr6j_assimilated` | 0.687 | 0.603 | 0.602 | 0.799 | 0.799 | 0.00 | 3.55 | -1.263 | 0.313 |
| `timestral_28m_zs` | 0.749 | 0.747 | 0.865 | 0.452 | 0.320 | 0.80 | 2.59 | 0.533 | 0.349 |
| `timestral_28m_adapted` | 0.771 | 0.769 | 0.891 | 0.435 | 0.307 | 0.77 | 2.45 | 0.633 | 0.400 |
| `regional_lstm` | 0.827 | 0.821 | 0.904 | 0.374 | 0.266 | 0.77 | 2.35 | 0.496 | 0.478 |
| `hybrid_gr6j_residual` | 0.833 | 0.756 | 0.878 | 0.488 | 0.318 | 0.74 | 2.59 | 0.279 | 0.436 |

## Observed Oracle Weather (Diagnostic) (Median across 30 stations)

| Model | KGE ↑ | NSE ↑ | log NSE ↑ | MAE ↓ | CRPS ↓ | 80% Cov | Peak Timing MAE (d) ↓ | Low KGE ↑ | High KGE ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gr6j_cemaneige` | 0.506 | 0.472 | 0.367 | 1.007 | 1.007 | 0.00 | 2.97 | -1.591 | 0.298 |
| `gr6j_assimilated` | 0.689 | 0.654 | 0.588 | 0.834 | 0.834 | 0.00 | 3.36 | -1.273 | 0.366 |
| `timestral_28m_zs` | 0.806 | 0.786 | 0.871 | 0.441 | 0.291 | 0.82 | 2.64 | 0.573 | 0.384 |
| `timestral_28m_adapted` | 0.875 | 0.823 | 0.900 | 0.404 | 0.277 | 0.78 | 2.37 | 0.657 | 0.482 |
| `regional_lstm` | 0.865 | 0.831 | 0.918 | 0.378 | 0.260 | 0.78 | 2.34 | 0.475 | 0.528 |
| `hybrid_gr6j_residual` | 0.837 | 0.787 | 0.892 | 0.521 | 0.340 | 0.77 | 2.58 | 0.342 | 0.430 |

## Per Regime Median KGE (Archived NWP)

| Regime | `gr6j_cemaneige` | `gr6j_assimilated` | `timestral_28m_zs` | `timestral_28m_adapted` | `regional_lstm` | `hybrid_gr6j_residual` | Winner |
|---|---:|---:|---:|---:|---:|---:|---|
| `alpine_snow` | 0.337 | 0.605 | 0.733 | 0.680 | 0.847 | 0.663 | `regional_lstm` |
| `karst_groundwater` | 0.623 | 0.804 | 0.867 | 0.901 | 0.910 | 0.893 | `regional_lstm` |
| `large_mainstem` | 0.551 | 0.732 | 0.816 | 0.836 | 0.866 | 0.834 | `regional_lstm` |
| `mediterranean_dry` | 0.467 | 0.525 | 0.292 | 0.337 | 0.525 | 0.695 | `hybrid_gr6j_residual` |
| `oceanic_pluvial` | 0.775 | 0.812 | 0.761 | 0.821 | 0.820 | 0.922 | `hybrid_gr6j_residual` |

## Where GR6J Still Wins (Archived NWP KGE)

* **`timestral_28m_zs` vs `gr6j_cemaneige`**: `timestral_28m_zs` wins 21/30 basins, `gr6j_cemaneige` wins 9/30 basins.
* **`timestral_28m_adapted` vs `gr6j_cemaneige`**: `timestral_28m_adapted` wins 23/30 basins, `gr6j_cemaneige` wins 7/30 basins.
* **`regional_lstm` vs `gr6j_cemaneige`**: `regional_lstm` wins 26/30 basins, `gr6j_cemaneige` wins 4/30 basins.
* **`hybrid_gr6j_residual` vs `gr6j_cemaneige`**: `hybrid_gr6j_residual` wins 26/30 basins, `gr6j_cemaneige` wins 4/30 basins.
* **`gr6j_assimilated` vs `gr6j_cemaneige`**: `gr6j_assimilated` wins 30/30 basins, `gr6j_cemaneige` wins 0/30 basins.

## Head to Head vs Assimilated GR6J (Archived NWP KGE)

* `regional_lstm` wins **23/30** basins (`gr6j_assimilated` wins 7/30).
* `hybrid_gr6j_residual` wins **22/30** basins (`gr6j_assimilated` wins 8/30).
* `timestral_28m_adapted` wins **19/30** basins (`gr6j_assimilated` wins 11/30).
* `timestral_28m_zs` wins **18/30** basins (`gr6j_assimilated` wins 12/30).

Four basins where open loop `gr6j_cemaneige` still beats `regional_lstm` on archived NWP KGE:

* `Y532501001` (`mediterranean_dry`): GR6J `0.653` vs LSTM `0.452`
* `M068061010` (`large_mainstem`): GR6J `0.741` vs LSTM `0.661`
* `J320571001` (`oceanic_pluvial`): GR6J `0.854` vs LSTM `0.829`
* `J272301001` (`oceanic_pluvial`): GR6J `0.865` vs LSTM `0.777`

## Methodological Caveats

* Deterministic models (`gr6j_cemaneige` and `gr6j_assimilated`) output a point forecast (`p10 == p50 == p90`), so their 80% coverage is `0.00` and their quantile CRPS equals their MAE.
* GR6J uses the Python port in `benchmark/gr6j_cemaneige.py` calibrated with `maxiter=40` on KGE over `2012` to `2019` using single point OpenMeteo weather, not catchment averaged SAFRAN forcing or full `airGR` log NSE optimization. Note that on `mediterranean_dry`, open loop GR6J (`0.467`) beats both zero shot Timestral (`0.292`) and adapted Timestral (`0.337`).
* All neural challengers (`regional_lstm`, `hybrid_gr6j_residual`, `timestral_28m_adapted`) were trained on `2012` to `2019` (or `2015` to `2019` for the Timestral adapter) and calibrated on `2020` to `2021` using observed weather, then tested out of sample on `2022-06-01` to `2025-11-30` with **archived OpenMeteo NWP forecasts** (91 non overlapping 14 day windows per basin).
* Coverage on the held out NWP test lands near the 0.80 target: `timestral_28m_zs` `0.80`, `timestral_28m_adapted` `0.77`, `regional_lstm` `0.77`, `hybrid_gr6j_residual` `0.74`.

