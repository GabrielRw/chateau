<p align="center">
  <img src="streamlit_app/static/chateau-logo.png" alt="Chat'eau logo" width="120">
</p>

<h1 align="center">Chat'eau</h1>

<p align="center">
  <strong>Seamless 1 to 90 day river flow and drought forecasting across 654 French gauging stations, built on CAMELS FR, Hub'Eau, OpenMeteo NWP, ECMWF SEAS5, and VigiEau.</strong>
  <br>
  <a href="https://chateau-pesnjbgxqrsnjhtddzdah4.streamlit.app/"><strong>Open the live app</strong></a> · <a href="docs/TIMESTRAL_TECHNICAL_NOTE.md"><strong>Timestral-28M technical note</strong></a> · <a href="#verified-benchmarks-and-measurement-files">Benchmarks and data files</a> · <a href="#complete-experiment-and-ablation-catalog">Experiments</a> · <a href="#data-sources-and-public-apis">Sources</a> · <a href="#adapting-chateau-to-other-countries">Reuse globally</a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.12" src="https://shieldcn.dev/badge/Python-3.12-3776ab.svg?variant=secondary&amp;logo=python"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch CPU" src="https://shieldcn.dev/badge/PyTorch-CPU_Inference-ee4c2c.svg?variant=secondary&amp;logo=pytorch"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit" src="https://shieldcn.dev/badge/Streamlit-Live_App-ff4b4b.svg?variant=secondary&amp;logo=streamlit"></a>
  <a href="https://www.ecmwf.int/en/forecasts/dataset/ecmwf-seasonal-forecast"><img alt="ECMWF SEAS5" src="https://shieldcn.dev/badge/ECMWF-SEAS5_51m-006699.svg?variant=secondary"></a>
  <a href="https://hubeau.eaufrance.fr/"><img alt="Hub'Eau and VigiEau" src="https://shieldcn.dev/badge/Hub%27Eau_%2B_VigiEau-Open_APIs-009688.svg?variant=secondary"></a>
  <a href="LICENSE"><img alt="MIT Core License" src="https://shieldcn.dev/badge/License-MIT_Core-2ea44f.svg?variant=secondary"></a>
</p>

> Originally forked from [kacigaya/mistral-hackathon](https://github.com/kacigaya/mistral-hackathon) (base commit `2692f39`, built on 5 December 2026), Chat'eau has evolved into a standalone, zero secret, open hydrological forecasting platform and reproducible multi model benchmark for metropolitan France.

<p align="center">
  <img src="docs/screenshots/france-map-live.png" alt="Live global map of 654 French river gauging stations with drought alert mini pie charts and VigiEau decree polygons" width="100%">
  <br>
  <em>Live metropolitan France map covering all 654 gauging stations with probability mini pie charts, active official VigiEau drought decrees (165 of 654 stations on 2026 12 28), floating legend, and 1 to 90 day controls.</em>
</p>

## Why Chat'eau exists

Operational French low flow forecasting, such as INRAE's `PREMHYCE` and `CIPRHES` platforms, relies on conceptual rainfall runoff models (`GR6J` and `CemaNeige`) calibrated individually on each catchment. That design is physically transparent and trusted, but calibrating and maintaining hundreds of separate basin parameter sets makes scaling to ungauged or newly instrumented stations slow.

Chat'eau asks a concrete scientific and engineering question:

> Can a single deterministic regional neural model (`Regional LSTM 200` v2, zero per station calibration) alongside foundation model adapters (`Timestral-28M`) and ensembles produce accurate, well calibrated, mass balanced forecasts seamlessly from Day 1 to Day 90 across all 654 `CAMELS-FR` stations, including completely unseen basins?

Every measurement, ablation, negative result, daily verification ledger, and model checkpoint (`benchmark/multi_basin/artifacts/` stays under `5 MB`) is committed directly in this repository so any hydrologist or engineer can audit, challenge, or reproduce every claim.

### Key findings from adapting Mistral's `Timestral-28M`

* **Zero shot calibration:** `timestral_28m_zs` reaches `0.749` archived NWP KGE and `80.3%` empirical coverage (target `80%`), beating open loop `gr6j_cemaneige` (`0.510`) on `21/30` catchments with zero French training days.
* **Sequence adapter scaling:** `TimestralSeqAdapter` (`5,905` training windows) lifts `Timestral-28M` to `0.823` NWP KGE and `0.892` observed weather KGE (`0.851` NSE), beating the 30 basin `regional_lstm` on oracle weather and winning #1 in `karst_groundwater` (`0.938` NWP KGE).
* **Best drought low flow skill across every model:** Rank 8 LoRA v2 (`645,120` trainable params, `2.27%` of backbone, `512`d context, 3 hydro covariates) achieves **`0.671` Low KGE** under archived NWP (`0.673` observed, `0.0518` Low MAE, and `0.867` in `oceanic_pluvial`), ahead of every LSTM, hybrid, and ensemble variant.
* **Orthogonal ensemble signal:** In 4 family convex quantile ensembles, validation optimization assigns **`52.8%` combined weight** to `Timestral-28M` variants globally (`74.1%` in `karst_groundwater`), pushing NWP NSE to `0.848`, log NSE to `0.918`, MAE to `0.336`, and CRPS to `0.242`.

Read the full writeup, regime breakdowns, and honest failure modes in [Adapting Mistral's `Timestral-28M` to 654 French Rivers](docs/TIMESTRAL_TECHNICAL_NOTE.md).

## How it works

### Zero secret daily pipeline (1 to 90 days)

Chat'eau runs completely free on public French and European APIs with zero runtime API keys or cloud databases required. Once per day at `06:15 UTC`, GitHub Actions ([daily-live-forecasts.yml](.github/workflows/daily-live-forecasts.yml)) fetches fresh observations and weather forecasts, runs CPU inference, updates a rolling 45 day verification ledger, and commits compact artifacts read instantly by Streamlit Community Cloud.

```mermaid
flowchart LR
    Sources["Hub'Eau v2 + OpenMeteo NWP + Archive + ECMWF SEAS5 (51m) + VigiEau"] --> GHA["GitHub Actions daily run (06:15 UTC)"]
    GHA --> Live["run_live_forecasts.py (Regional LSTM 200 v2 + GR6J 30)"]
    GHA --> Verify["live_verification.py (rolling 45d ledger)"]
    Live --> Artifacts["Committed JSON / GZ artifacts"]
    Verify --> Artifacts
    Artifacts --> App["Streamlit app (streamlit_app/demo_app.py)"]
    App --> Map["PREMHYCE style 654 station map + VigiEau overlay"]
    App --> Diag["Hydrographs, VCN3/VCN10, Lyne Hollick baseflow, FDC, Reliability"]
```

### Seamless Day 1 to Day 90 design

* **Days 1 to 14 (NWP)**: driven by live OpenMeteo deterministic precipitation and temperature forecasts paired with the latest 180 day `Hub'Eau` (`QmnJ`) flow and `OpenMeteo Archive` weather context.
* **Days 15 to 90 (Seasonal)**: driven by **live ECMWF SEAS5** (51 dynamical ensemble members across 80 French grid cells via the free OpenMeteo Seasonal Forecast API) with automatic offline fallback to our compact 11 year historical climate grid ([esp_climate_grid_11yr.npz](benchmark/multi_basin/artifacts/esp_climate_grid_11yr.npz)).
* **Uncertainty continuity**: deterministic Day 14 quantile seeding initializes the 51 member autoregressive rollout across Days 15 to 90, eliminating the artificial spread pinch at the NWP to seasonal handoff (`Day 14` to `Day 15` relative spread improved from `0.171` to `0.775`).
* **Official regulatory context**: active prefectural drought decrees from `VigiEau` are rendered on the map and fade automatically to `opacity=0.25` when the forecast slider passes `+14d` so today's decrees are never confused with seasonal outlooks.

<p align="center">
  <img src="docs/screenshots/hydrograph-90d-seas5.png" alt="Live 90 day river flow hydrograph showing Hub'Eau observations, OpenMeteo NWP days 1 to 14, ECMWF SEAS5 days 15 to 90, monthly Q05 and Q25 thresholds, and VCN3 and VCN10 cards" width="100%">
  <br>
  <em>Live 90 day hydrograph for La Moselle at Uckange (A850061001): Hub'Eau observed flow, Days 1 to 14 OpenMeteo NWP band, seamless Day 14 seeded transition into 51 member ECMWF SEAS5 (Days 15 to 90), step after monthly Q05 and Q25 thresholds, and VCN3 and VCN10 regulatory strip.</em>
</p>

### Regional LSTM 200 v2 model design

Implemented in [model/hydro/regional_lstm.py](model/hydro/regional_lstm.py) and [model/hydro/features.py](model/hydro/features.py) (100% MIT licensed):

* **17 static physical catchment attributes** (`STATIC_FEATURE_NAMES_V2`): basin area, elevation, slope, hypsometry IQR (`hypso_iqr_m`), karst fraction, soil, land cover, baseflow index (`bfi`), snow fraction (`snow_frac`), dam influence (`dam_influence`), `log_q_mean_train`, `q20_ratio`, and `specific_runoff_mm`.
* **Physical dynamic forcing**: 180 day lookback of river flow, precipitation, air temperature, Oudin potential evapotranspiration (`PET`), and a 5 band degree day snowpack and snowmelt model.
* **Training protocol**: trained deterministically across 200 stratified `CAMELS-FR` basins ([train_regional_200.py](benchmark/multi_basin/train_regional_200.py)), checkpoint size `1.7 MB` ([regional_lstm_200.pt](benchmark/multi_basin/artifacts/regional_lstm_200.pt)), **zero per station calibration**.
* **Loss function**: pinball quantile loss (`p10`, `p50`, `p90`) combined with a global linear water mass balance penalty (`bias_weight=0.15`), keeping unseen basin median flow bias near `1.010`.
* **Hydrological diagnostics**: includes a MIT clean 3 pass `lyne_hollick_baseflow` filter ([model/hydro/features.py](model/hydro/features.py)), `VCN3` and `VCN10` regulatory low flow strips, `KGE(sqrt(Q))`, Flow Duration Curves (FDC), Brier Skill Scores (BSS), and reliability diagrams.

## Verified benchmarks and measurement files

All committed measurements live inside [benchmark/multi_basin/results/](benchmark/multi_basin/results/) alongside the reproducible scripts in [benchmark/multi_basin/](benchmark/multi_basin/).

### A. Preregistered 30 basin 14 day benchmark (9 models, archived NWP)

Evaluated across 30 stratified `CAMELS-FR` stations (5 hydrological regimes, 6 basins each): train `2012` to `2019`, validation and conformal calibration `2020` to `2021`, held out test `2022-06-01` to `2025-11-30` (91 non overlapping 14 day windows per basin using **archived OpenMeteo NWP forecasts**).

Measurement files: [REPORT.md](benchmark/multi_basin/results/REPORT.md) · [summary.json](benchmark/multi_basin/results/summary.json) · [per_station.csv](benchmark/multi_basin/results/per_station.csv) · [backtest_hydrographs.csv.gz](benchmark/multi_basin/results/backtest_hydrographs.csv.gz) · [regional_lstm_200_eval.json](benchmark/multi_basin/results/regional_lstm_200_eval.json) · [hydro_diagnostics.json](benchmark/multi_basin/results/hydro_diagnostics.json) · Scripts: [run_benchmark.py](benchmark/multi_basin/run_benchmark.py) · [promote_regional_200.py](benchmark/multi_basin/promote_regional_200.py)

| Model | NWP KGE ↑ | KGE(sqrt) ↑ | NSE ↑ | log NSE ↑ | MAE ↓ | CRPS ↓ | 80% Cov | Peak (d) ↓ | Low KGE ↑ | High KGE ↑ | Obs KGE ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gr6j_cemaneige` (open loop) | 0.510 | 0.603 | 0.379 | 0.400 | 0.903 | 0.903 | 0.0% | 3.08 | -1.855 | 0.237 | 0.506 |
| `gr6j_assimilated` | 0.687 | 0.728 | 0.603 | 0.602 | 0.799 | 0.799 | 0.0% | 3.55 | -1.263 | 0.313 | 0.689 |
| `timestral_28m_zs` (zero shot) | 0.749 | n/a | 0.747 | 0.865 | 0.452 | 0.320 | 80.3% | 2.59 | 0.533 | 0.349 | 0.806 |
| `timestral_28m_adapted` | 0.771 | n/a | 0.769 | 0.891 | 0.435 | 0.307 | 77.2% | 2.45 | **0.633** | 0.400 | 0.875 |
| `timestral_28m_seq_more_win_no_noise` | 0.823 | 0.885 | 0.808 | 0.905 | 0.405 | 0.274 | 75.1% | 2.49 | 0.598 | 0.491 | 0.892 |
| `regional_lstm` (30 basins) | 0.827 | 0.886 | 0.821 | 0.904 | 0.374 | 0.266 | 76.7% | **2.35** | 0.496 | 0.478 | 0.865 |
| `hybrid_gr6j_residual` | 0.833 | 0.843 | 0.756 | 0.878 | 0.488 | 0.318 | 74.3% | 2.59 | 0.279 | 0.436 | 0.837 |
| `ensemble_3fam_global` | 0.845 | 0.889 | **0.843** | **0.912** | **0.348** | **0.250** | 76.0% | 2.36 | 0.582 | **0.521** | **0.901** |
| **`regional_lstm_200` (v2, zero cal.)** | **0.867** | **0.910** | 0.819 | 0.905 | 0.367 | 0.259 | **80.3%** | 2.47 | 0.490 | 0.520 | 0.896 |

**Honest methodological caveats and where GR6J still wins:**

* `GR6J` ran with single point OpenMeteo forcing and Python `maxiter=40` KGE calibration rather than catchment averaged SAFRAN forcing or full `airGR` log NSE optimization; deterministic GR6J outputs have no uncertainty interval (`80% Cov = 0.0%`).
* Open loop `gr6j_cemaneige` still beats `timestral_28m_zs` on `9/30` basins, `timestral_28m_adapted` on `7/30`, `regional_lstm` on `4/30`, and `ensemble_3fam_global` on `4/30`.
* `regional_lstm_200` leads overall NWP KGE (`0.867`), `KGE(sqrt)` (`0.910`), and exact nominal coverage (`80.3%`), whereas `ensemble_3fam_global` remains strongest on NSE (`0.843`), log NSE (`0.912`), MAE (`0.348`), CRPS (`0.250`), Low KGE (`0.582`), and observed weather KGE (`0.901`).

<p align="center">
  <img src="docs/screenshots/fdc-multi-model.png" alt="Flow Duration Curve on log scale with checkboxes for all 8 benchmark series and vertical Q25 and Q05 markers" width="100%">
  <br>
  <em>Interactive Flow Duration Curve (2022 to 2025, archived NWP) comparing Observed flow, Regional LSTM 200, Quantile Ensemble, and assimilated GR6J across the full flow distribution, with checkboxes to toggle the remaining 4 benchmark models and vertical markers at Q25 (75%) and Q05 (95%).</em>
</p>

### B. Spatial zero shot validation on 40 unseen basins (PUB, 2022 to 2025)

None of these 40 `CAMELS-FR` catchments (`14` alpine snow, `13` karst groundwater, `13` oceanic pluvial; `3` dam influenced) appeared in training. Evaluated over `91` issue dates (`2022-06-01` to `2025-11-30`) with exact coordinate observed weather.

Measurement file: [zero_shot_pub_eval.json](benchmark/multi_basin/results/zero_shot_pub_eval.json) · Scripts: [eval_zero_shot_pub.py](benchmark/multi_basin/eval_zero_shot_pub.py) · [train_regional_200.py](benchmark/multi_basin/train_regional_200.py)

| Model (unseen PUB 40) | KGE ↑ | NSE ↑ | log NSE ↑ | Low KGE ↑ | High KGE ↑ | CRPS ↓ | 80% Cov | Median bias ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `regional_lstm_30` (v1) | 0.658 | 0.617 | 0.876 | 0.168 | 0.230 | 0.399 | 48.5% | n/a |
| **`regional_lstm_200` (v2)** | **0.824** | **0.744** | **0.905** | **0.450** | **0.474** | **0.315** | **79.3%** | **1.010** |
| Gain (v2 minus v1) | `+0.166` | `+0.127` | `+0.029` | `+0.282` | `+0.244` | `-0.084` | `+30.8 pp` | near ideal `1.0` |

**Summer 2022 and 2023 `Crise (Q05)` drought hit rates on unseen PUB 40:**

| Lead time | Precision | Recall | F1 | CSI |
|---|---:|---:|---:|---:|
| `+1d` | 0.945 | 0.871 | 0.907 | 0.829 |
| `+7d` | 0.771 | 0.759 | 0.765 | 0.620 |
| `+14d` | 0.846 | 0.708 | 0.771 | 0.627 |

**Mass balance ablation note:** reducing `bias_weight` from `0.15` to `0.07` dropped unseen PUB `KGE` from `0.824` to `0.797` and unseen `Low KGE` from `0.450` to `0.348`, so `bias_weight=0.15` was retained.

### C. 90 day seasonal forecasting skill (30 basins × 12 quarterly issues, 2022 to 2025)

Evaluated with `regional_lstm_200.pt` over 12 quarterly issue dates (`2022-06-01` to `2025-03-01`) using an 11 year historical Ensemble Streamflow Prediction (`ESP`, years `2011` to `2021`) climate grid. Live daily runs upgrade Days 15 to 90 to **51 member ECMWF SEAS5** forecasts with automatic fallback to `ESP`.

Measurement files: [seasonal_90d_eval.json](benchmark/multi_basin/results/seasonal_90d_eval.json) · [backtest_seasonal_90d.json.gz](benchmark/multi_basin/results/backtest_seasonal_90d.json.gz) · [live_forecasts_90d.json.gz](benchmark/multi_basin/results/live_forecasts_90d.json.gz) · Scripts: [seasonal_90d.py](benchmark/multi_basin/seasonal_90d.py) · [eval_seasonal_90d.py](benchmark/multi_basin/eval_seasonal_90d.py) · [build_esp_climate_grid.py](benchmark/multi_basin/build_esp_climate_grid.py)

| Lead bucket | ESP KGE ↑ | Clim. KGE ↑ | ESP MAE ↓ | Clim. MAE ↓ | ESP CRPS ↓ | CRPSS vs clim. ↑ | 80% Cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (1 to 90d)** | **0.529** | 0.311 | **0.781** | 1.329 | **0.571** | **+0.372** | 63.0% |
| `1 to 14d` | 0.859 | 0.328 | 0.604 | 1.553 | 0.377 | +0.684 | 79.8% |
| `15 to 30d` | 0.626 | 0.434 | 0.652 | 1.184 | 0.487 | +0.394 | 60.7% |
| `31 to 60d` | 0.337 | 0.215 | 0.754 | 1.022 | 0.554 | +0.227 | 62.5% |
| `61 to 90d` | 0.427 | 0.333 | 0.754 | 1.094 | 0.602 | +0.281 | 56.9% |

**Honest seasonal caveat:** deterministic Day 14 quantile seeding eliminated the Day 15 uncertainty pinch (`15 to 30d` coverage jumped from `35.2%` to `60.7%`, overall `CRPSS` from `+0.348` to `+0.372`), yet autoregressive drift still leaves 80% intervals mildly underdispersive (`57%` to `63%`) past Day 15 compared to the nominal `80%` target.

### D. Hydrological diagnostics: drought BSS and climate contrast stress test

Measurement files: [hydro_diagnostics.json](benchmark/multi_basin/results/hydro_diagnostics.json) · [live_verification_ledger.json.gz](benchmark/multi_basin/results/live_verification_ledger.json.gz) · Scripts: [compute_diagnostics.py](benchmark/multi_basin/compute_diagnostics.py) · [live_verification.py](benchmark/multi_basin/live_verification.py)

**Drought probability Brier Skill Score (BSS, `Crise Q05`, 2022 to 2025, positive beats climatology):**

| Evaluation set | `+1d` BSS | `+7d` BSS | `+14d` BSS |
|---|---:|---:|---:|
| 30 benchmark stations (archived NWP) | **+0.832** | **+0.697** | **+0.585** |
| 40 unseen PUB stations (observed weather) | **+0.839** | **+0.617** | **+0.583** |

**Climate contrast stress test (2022 Extreme Drought vs 2024 Wet Year):**

| Model | Summer 2022 Drought KGE | Summer 2022 KGE(sqrt) | Summer 2022 MAE (m³/s) | Wet 2024 KGE | Wet 2024 KGE(sqrt) | Wet 2024 MAE (m³/s) |
|---|---:|---:|---:|---:|---:|---:|
| `regional_lstm_200` | **0.733** | **0.786** | **0.112** | **0.799** | **0.900** | 0.459 |
| `ensemble_3fam_global` | n/a | n/a | n/a | 0.762 | 0.818 | **0.333** |
| `gr6j_assimilated` | n/a | n/a | n/a | 0.464 | 0.666 | 0.814 |
| `gr6j_cemaneige` | n/a | n/a | n/a | 0.233 | 0.488 | 0.888 |

(Only `regional_lstm_200` has archived Summer 2022 windows included in the `hydro_diagnostics.json` stress test slice; `n/a` marks models without precomputed Summer 2022 daily traces in that file.)

<p align="center">
  <img src="docs/screenshots/overview-benchmarks.png" alt="Overview and Regimes dashboard showing 30 station benchmark KPI cards and 9 row model comparison leaderboard" width="100%">
  <br>
  <em>Overview and Regimes dashboard in the live app presenting headline KPI cards and the full 9 model median comparison table across the 30 stratified CAMELS FR benchmark stations (archived NWP, 91 non overlapping 14 day windows each).</em>
</p>

### E. Complete experiment and ablation catalog

Every iteration below was evaluated on the same `CAMELS-FR` `2022-06-01` to `2025-11-30` test split with committed JSON outputs:

| Experiment | PR | Result file | Script | Key takeaway and trade off |
|---|---|---|---|---|
| Log flow zero shot ablation | [#21](https://github.com/GabrielRw/chateau/pull/21) | [timestral_ablation.json](benchmark/multi_basin/results/timestral_ablation.json) | [ablate_timestral.py](benchmark/multi_basin/ablate_timestral.py) | Beat raw zero shot on `25/30` basins (`0.749` to `0.760` KGE), worse CRPS (`0.320` to `0.372`). |
| 14d GRU `TimestralSeqAdapter` (`train28`) | [#22](https://github.com/GabrielRw/chateau/pull/22) | [timestral_seq_adapter.json](benchmark/multi_basin/results/timestral_seq_adapter.json) | [eval_seq_adapter.py](benchmark/multi_basin/eval_seq_adapter.py) | Large jump over MLP adapter (`0.771` to `0.790` KGE); NWP noise variant hit `0.639` Low KGE. |
| GR6J physics fusion into seq adapter | [#23](https://github.com/GabrielRw/chateau/pull/23) | [exp1_gr6j_fusion.json](benchmark/multi_basin/results/exp1_gr6j_fusion.json) | [eval_exp1_gr6j_fusion.py](benchmark/multi_basin/eval_exp1_gr6j_fusion.py) | Beat pure `train28` on `24/30` basins (`0.820` KGE); peak timing rose to `2.75` d. |
| Scale `TimestralSeqAdapter` to `train14` (3x data) | [#24](https://github.com/GabrielRw/chateau/pull/24) | [exp2_more_windows.json](benchmark/multi_basin/results/exp2_more_windows.json) | [eval_exp2_more_windows.py](benchmark/multi_basin/eval_exp2_more_windows.py) | **Promoted.** Best standalone Timestral (`0.823` NWP KGE, `0.892` Obs KGE). |
| 3 family convex quantile ensemble | [#25](https://github.com/GabrielRw/chateau/pull/25) | [exp3_ensemble.json](benchmark/multi_basin/results/exp3_ensemble.json) | [eval_exp3_ensemble.py](benchmark/multi_basin/eval_exp3_ensemble.py) | **Promoted.** `0.845` NWP KGE, `0.250` CRPS, `0.901` Obs KGE (global beat per regime `0.843`). |
| Rank 8 LoRA v1 (`256`d context) | [#26](https://github.com/GabrielRw/chateau/pull/26) | [exp4_timestral_lora.json](benchmark/multi_basin/results/exp4_timestral_lora.json) | [eval_exp4_lora.py](benchmark/multi_basin/eval_exp4_lora.py) | `+0.054` over zero shot (`0.803` KGE), strong `alpine_snow` (`0.864`), high CRPS (`0.351`). |
| LoRA v1 in 4 family ensemble | [#27](https://github.com/GabrielRw/chateau/pull/27) | [exp3_ensemble_with_lora.json](benchmark/multi_basin/results/exp3_ensemble_with_lora.json) | [eval_exp3_with_lora.py](benchmark/multi_basin/eval_exp3_with_lora.py) | Best log NSE (`0.918`) and NWP CRPS (`0.242`); slightly lower median KGE (`0.841`). |
| Rank 8 LoRA v2 (`512`d, hydro covariates) | [#28](https://github.com/GabrielRw/chateau/pull/28) | [exp4_timestral_lora_v2.json](benchmark/multi_basin/results/exp4_timestral_lora_v2.json) | [eval_exp4_lora_v2.py](benchmark/multi_basin/eval_exp4_lora_v2.py) | **Best Low KGE (`0.671`)** across all tested models; `0.808` NWP KGE. |
| 654 station PREMHYCE map + live Hub'Eau/VigiEau | [#34 to #45](https://github.com/GabrielRw/chateau/pulls?q=is%3Apr+is%3Amerged) | [live_forecasts_latest.json](benchmark/multi_basin/results/live_forecasts_latest.json) · [vigieau_zones_latest.geojson.gz](benchmark/multi_basin/results/vigieau_zones_latest.geojson.gz) | [run_live_forecasts.py](benchmark/multi_basin/run_live_forecasts.py) · [vigieau_zones.py](benchmark/multi_basin/vigieau_zones.py) | Daily CPU workflow covering all 654 stations and official VigiEau alert polygons. |
| `Regional LSTM 200` v2 + 17 V2 features + PUB 40 | [#46](https://github.com/GabrielRw/chateau/pull/46) | [regional_lstm_200_eval.json](benchmark/multi_basin/results/regional_lstm_200_eval.json) · [zero_shot_pub_eval.json](benchmark/multi_basin/results/zero_shot_pub_eval.json) | [train_regional_200.py](benchmark/multi_basin/train_regional_200.py) · [eval_zero_shot_pub.py](benchmark/multi_basin/eval_zero_shot_pub.py) | **Promoted.** `0.867` NWP KGE on 30 basins, `+0.166` KGE jump on 40 unseen PUB basins (`0.824`). |
| 90d ESP + live 51 member ECMWF SEAS5 + Day 14 seeding | [#47 to #53](https://github.com/GabrielRw/chateau/pulls?q=is%3Apr+is%3Amerged) | [seasonal_90d_eval.json](benchmark/multi_basin/results/seasonal_90d_eval.json) · [backtest_seasonal_90d.json.gz](benchmark/multi_basin/results/backtest_seasonal_90d.json.gz) | [seasonal_90d.py](benchmark/multi_basin/seasonal_90d.py) · [eval_seasonal_90d.py](benchmark/multi_basin/eval_seasonal_90d.py) | `CRPSS = +0.372` over climatology; eliminated Day 15 spread pinch; added 90d backtest replay. |
| VigiEau auto fade + FDC + BSS + VCN3/VCN10 + Lyne Hollick | [#54 to #56](https://github.com/GabrielRw/chateau/pulls?q=is%3Apr+is%3Amerged) | [hydro_diagnostics.json](benchmark/multi_basin/results/hydro_diagnostics.json) · [live_verification_ledger.json.gz](benchmark/multi_basin/results/live_verification_ledger.json.gz) | [compute_diagnostics.py](benchmark/multi_basin/compute_diagnostics.py) · [live_verification.py](benchmark/multi_basin/live_verification.py) | Added INRAE style diagnostics, rolling 45d live verification, and climate contrast stress test. |

## Data sources and public APIs

| Source | Endpoint or reference | Role in Chat'eau | Update cadence |
|---|---|---|---|
| **CAMELS-FR** | INRAE / Recherche Data Gouv (`Delaigue et al., 2025`) | 654 French gauging stations, static catchment attributes, historical hydroclimatic benchmark series | Static dataset |
| **Hub'Eau Hydrométrie v2** | https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab | Observed daily river flows (`QmnJ`) for live context and rolling verification | Daily |
| **OpenMeteo Forecast API** | https://api.open-meteo.com/v1/forecast | Live 14 day deterministic precipitation and temperature NWP forecasts | Daily |
| **OpenMeteo Archive API** | https://archive-api.open-meteo.com/v1/archive | 180 day past weather context and historical benchmark forcing | Daily / static |
| **OpenMeteo Seasonal API** | https://seasonal-api.open-meteo.com/v1/seasonal | Live 51 member `ECMWF SEAS5` seasonal weather ensembles for Days 15 to 90 | Daily |
| **VigiEau API** | https://api.vigieau.beta.gouv.fr/ | Official French prefectural drought restriction zones (`Vigilance` to `Crise`) | Daily |

## Scientific references

1. Delaigue, O., Guimarães, G. M., Brigode, P., Génot, B., Perrin, C., Soubeyroux, J. M., Janet, B., Addor, N., and Andréassian, V. (2025). *CAMELS-FR: a large sample hydroclimatic dataset for France to explore hydrological diversity and support model benchmarking*. Earth System Science Data (ESSD).
2. Tilmant, F., et al. (2023). *PREMHYCE / CIPRHES: plateformes opérationnelles de prévision des étiages en France*. Sciences Eaux & Territoires, INRAE.
3. Guimarães, G. M., Ramos, M. H., and Pechlivanidis, I. (2026). *Evaluating baseflow separation and spell transition dynamics across French catchments*. Hydrology and Earth System Sciences (HESS).
4. Thirel, G., Martin, E., Mahfouf, J. F., Massart, S., Ricci, S., and Habets, F. (2010). *A past discharges assimilation system for ensemble streamflow forecasts over France*. Hydrology and Earth System Sciences (HESS).
5. Bourgin, F., Ramos, M. H., Thirel, G., and Andréassian, V. (2014). *Investigating the challenges of multi model ensemble streamflow forecasting*. Journal of Hydrology.

## Adapting Chat'eau to other countries

Because Chat'eau uses zero per station calibration, global free weather APIs, and standard physical catchment attributes, most of the stack works anywhere on Earth without modification.

**What works globally out of the box:**

* **Weather and seasonal forcing (Days 1 to 90)**: `OpenMeteo` Archive, 14 day deterministic NWP Forecast, and 51 member `ECMWF SEAS5` seasonal ensembles cover the entire globe with no API key.
* **Physical features and diagnostics**: Oudin PET ([model/pet.py](model/pet.py)), the 5 band degree day snowpack model, Lyne Hollick baseflow separation ([model/hydro/features.py](model/hydro/features.py)), `VCN3` and `VCN10`, Flow Duration Curves, and Brier Skill Scores depend only on latitude, elevation, rain, temperature, and flow.
* **Drought thresholds and core architecture**: monthly `Q25`, `Q15`, `Q10`, and `Q05` thresholds are derived from each station's own historical record, and `RegionalLSTMForecaster` ([model/hydro/regional_lstm.py](model/hydro/regional_lstm.py)) learns across basins rather than calibrating per gauge.

**The 3 components to swap per country:**

1. **Catchment attributes and historical training series**: replace `CAMELS-FR` with a unified open dataset such as `Caravan` ([kratzert/Caravan](https://github.com/kratzert/Caravan)) or a national `CAMELS` release.
2. **Live daily discharge fetcher**: replace the `Hub'Eau` loader inside [run_live_forecasts.py](benchmark/multi_basin/run_live_forecasts.py) with the target country's open hydrometric API.
3. **Official drought polygons (optional)**: replace `VigiEau` with a national or continental alert layer such as the US Drought Monitor GeoJSON, or omit polygons and rely solely on station percentile pies.

**Zero shot transfer versus retraining:**

Neighboring European basins with oceanic, alpine snow, or karst regimes can be tested zero shot directly using [regional_lstm_200.pt](benchmark/multi_basin/artifacts/regional_lstm_200.pt) when the 17 static features match units. For distinct hydroclimates (continental, monsoon, tropical, or arid regions), retrain the same architecture using [train_regional_200.py](benchmark/multi_basin/train_regional_200.py); training on 200 basins takes roughly 5 minutes on Apple Silicon (`mps`) or a consumer GPU.

### Cross country zero shot validation (Germany and United Kingdom)

We tested both (1) applying the untouched France trained [regional_lstm_200.pt](benchmark/multi_basin/artifacts/regional_lstm_200.pt) directly across borders and (2) upgrading UK inputs to official `NRFA` 1 km catchment rainfall (`data-type=cdr`) plus real bedrock permeability and `lcm2015` landcover attributes and training a single **Pan European `regional_lstm_eu.pt`** on `320` basins (`200` France + `60` Germany truncated at `2016-12-31` + `60` UK truncated at `2021-12-31`). Every test station below is **100% excluded from training** (and German and UK test sets are also unseen in time).

Measurement file: [cross_country_eval.json](benchmark/multi_basin/results/cross_country_eval.json) · Scripts: [eval_cross_country.py](benchmark/multi_basin/eval_cross_country.py) · [train_regional_eu.py](benchmark/multi_basin/train_regional_eu.py)

| Cohort and model (observed weather) | Basins | Period | KGE ↑ | KGE(sqrt) ↑ | NSE ↑ | log NSE ↑ | Low KGE ↑ | 80% Cov | Bias | `Crise Q05` BSS (`+1d` / `+7d` / `+14d`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DE**: Official `CAMELS-DE` `HBV` (open loop) | 25 | `2017` to `2020` | 0.660 | 0.796 | 0.713 | 0.492 | -0.388 | 0.0% | 0.902 | n/a |
| **DE**: Official `CAMELS-DE` `LSTM` (1,582 DE, open loop) | 25 | `2017` to `2020` | 0.761 | 0.804 | **0.874** | 0.845 | 0.438 | 0.0% | 0.980 | n/a |
| **DE**: Chat'eau `regional_lstm_200` (FR only, 14d) | 25 | `2017` to `2020` | 0.754 | 0.839 | 0.757 | 0.874 | 0.540 | 71.7% | 0.922 | `+0.717` / `+0.530` / `+0.404` |
| **DE**: Chat'eau `regional_lstm_eu` (320 EU, 14d) | 25 | `2017` to `2020` | **0.866** | **0.922** | 0.851 | **0.923** | **0.713** | **77.7%** | **0.986** | **`+0.778` / `+0.578` / `+0.522`** |
| **UK**: Chat'eau `regional_lstm_200` (`NASA POWER` rain) | 25 | `2022` to `2025` | 0.589 | 0.787 | 0.550 | 0.840 | 0.259 | 62.6% | 0.876 | `+0.663` / `+0.400` / `+0.329` |
| **UK**: Chat'eau `regional_lstm_200` (`NRFA cdr` rain) | 25 | `2022` to `2025` | 0.694 | 0.845 | 0.694 | 0.900 | 0.244 | 63.8% | 0.903 | `+0.694` / `+0.459` / `+0.373` |
| **UK**: Chat'eau `regional_lstm_eu` (`NRFA cdr`, 320 EU, 14d) | 25 | `2022` to `2025` | **0.848** | **0.925** | **0.797** | **0.944** | **0.453** | **73.1%** | **0.996** | **`+0.743` / `+0.565` / `+0.505`** |
| **FR PUB**: `regional_lstm_200` (FR only, ref.) | 40 | `2022` to `2025` | **0.824** | n/a | 0.744 | 0.905 | 0.450 | **79.3%** | 1.010 | `+0.839` / **`+0.617`** / **`+0.583`** |
| **FR PUB**: `regional_lstm_eu` (320 EU, check) | 40 | `2022` to `2025` | 0.822 | 0.899 | **0.753** | **0.910** | **0.488** | 78.9% | **1.000** | **`+0.842`** / `+0.606` / `+0.578` |

**Honest scientific caveats and trade offs:**

* **Open loop versus 14 day forecast**: the official `CAMELS-DE` `HBV` and `LSTM` baselines simulate strictly from weather with no recent river flow assimilation, whereas Chat'eau conditions on the prior 180 days of observed flow. That explains why Chat'eau leads on low flow and recession metrics (`log NSE`, `Low KGE`, `KGE(sqrt)`), while the Germany trained open loop `LSTM` (`1,582` basins) still slightly leads peak dominated `NSE` (`0.874` vs `0.851`).
* **Data quality alone mattered hugely in the UK**: swapping coarse `NASA POWER` grid rainfall for `NRFA` 1 km catchment rainfall (`cdr`) and real permeability and landcover attributes lifted even the untouched France only model from `0.589` to `0.694` KGE (`+0.105`) and `0.550` to `0.694` NSE (`+0.144`). Pan European training then jumped it to `0.848` KGE, `0.925` `KGE(sqrt)`, `0.944` `log NSE`, and `0.996` mass balance bias.
* **Small France regression trade off**: on the 40 unseen French PUB basins, `regional_lstm_eu` essentially matched or beat `regional_lstm_200` (`NSE` `+0.009`, `log NSE` `+0.005`, `Low KGE` `+0.038`, `bias = 1.000`), while on the 30 seen French benchmark stations NWP KGE dipped slightly (`0.867` to `0.841`) because the same `128` hidden unit capacity is now shared across three countries.

### Candidate countries with open benchmarks and free live APIs

| Country or region | Historical dataset | Free live river flow API | Notes and validation angle |
|---|---|---|---|
| **United Kingdom** | `CAMELS-GB` (`Caravan`, 671 basins) | [Defra / Environment Agency Hydrology API](https://environment.data.gov.uk/hydrology/landing) (keyless, OGL v3.0) | Closest oceanic and chalk groundwater transfer test for `regional_lstm_200.pt`. |
| **Germany** | `CAMELS-DE` and `Caravan-DE` | [PEGELONLINE REST API v2](https://pegelonline.wsv.de/webservices/rest-api/v2/) (keyless, rolling 31d `Q` and `W`, Datenlizenz Deutschland Zero 2.0) | Transboundary Rhine and Moselle continuity directly bordering France. |
| **Switzerland** | `CAMELS-CH` (`Caravan`) | [BAFU / FOEN Open Data GraphQL API](https://data.bafu.admin.ch/api) and [opendata.swiss](https://opendata.swiss/) | High elevation alpine snowpack and glacier melt stress test. |
| **United States** | `CAMELS-US` (`Caravan`, 671 basins) | [USGS Water Data APIs](https://api.waterdata.usgs.gov/) (daily discharge parameter `00060`) | Continental scale benchmark with official US Drought Monitor polygons. |
| **Global extensions** | `LamaH-CE` (Central Europe), `HYSETS` (Canada and North America), `CAMELS-CL` (Chile), `CAMELS-BR` (Brazil), `CAMELS-AUS` (Australia) | National hydrometric APIs or `GloFAS` reanalysis and forecasts | Standardized via [kratzert/Caravan](https://github.com/kratzert/Caravan) on Zenodo (ERA5 Land forcing and HydroATLAS attributes). |

## Quickstart

The public app runs immediately with no `.env` file, API keys, or ClickHouse access:

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/demo_app.py
```

Open `http://127.0.0.1:8501` to browse the 654 station map, live 1 to 90 day forecasts, VigiEau polygons, 9 model backtest explorer, PUB validation tables, and hydrological diagnostics.

To run the full test suite (`122` tests plus subtests):

```sh
uv pip install --python .venv/bin/python -r requirements.txt pytest==9.2.0
.venv/bin/python -m pytest -q
```

To refresh daily live forecasts and verification ledger locally (same commands executed by [.github/workflows/daily-live-forecasts.yml](.github/workflows/daily-live-forecasts.yml)):

```sh
.venv/bin/python -m benchmark.multi_basin.run_live_forecasts
.venv/bin/python -m benchmark.multi_basin.live_verification
```

## Project layout

```text
model/hydro/                MIT core: Regional LSTM 200 v2, 17 static features, snowpack, Oudin PET, Lyne Hollick baseflow, Timestral adapters
benchmark/multi_basin/      Reproducible 30 basin benchmark, 40 basin PUB validation, 90d ESP/SEAS5 engine, diagnostics, live runner
benchmark/multi_basin/results/   Committed JSON/CSV/GZ measurements, live forecasts, VigiEau GeoJSON, and verification ledger
benchmark/multi_basin/artifacts/ Compact model weights and climate grids (< 5 MB total)
streamlit_app/              Public Streamlit demo (demo_app.py), PREMHYCE style PyDeck map, Altair hydrographs, and diagnostics views
docs/                       Technical notes (TIMESTRAL_TECHNICAL_NOTE.md), hosting guide, and screenshots
.github/workflows/          CI test suite (tests.yml) and scheduled 06:15 UTC daily forecast refresh (daily-live-forecasts.yml)
tests/                      Unit, boundary, data hygiene, UI regression, and hydrological diagnostic tests
```

## License separation

Core repository code (`model/hydro/`, `streamlit_app/`, `benchmark/multi_basin/`, `tests/`) is licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the optional GPL 2 benchmark ([benchmark/gr6j_cemaneige.py](benchmark/gr6j_cemaneige.py)), Apache 2.0 `mistralai/timestral`, and Mistral AI's Modified MIT license for `Timestral-28M` weights.

## Origin and legacy optional stack

The original 5 December 2026 Mistral Hackathon prototype also included an optional `ClickHouse` Cloud storage layer, a `FastAPI` server running `Timestral-28M` via ClickHouse `url()`, and a human reviewed recommendation copilot (`Mistral Large 4` and `Langfuse`, with a 20 case offline evaluation harness documented in [evals/README.md](evals/README.md)). Those modules remain preserved under `forecast_server/`, `ingest/`, `sql/`, and `evals/` for reference and local experimentation (see [AGENTS.md](AGENTS.md) and [docs/DEMO_HOSTING.md](docs/DEMO_HOSTING.md)), but they are completely decoupled from the live public app and daily forecast pipeline.
