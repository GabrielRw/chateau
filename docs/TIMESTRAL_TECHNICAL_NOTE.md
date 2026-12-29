# Adapting Mistral's `Timestral-28M` to 654 French Rivers: LoRA, Sequence Adapters, Physics Fusion, and Honest Failure Modes

<p>
  <a href="../README.md"><strong>Back to Chat'eau README</strong></a> ·
  <a href="https://chateau-pesnjbgxqrsnjhtddzdah4.streamlit.app/"><strong>Open the live app</strong></a> ·
  <a href="../benchmark/multi_basin/results/REPORT.md">30 basin benchmark report</a> ·
  <a href="#reproducing-every-table-in-this-note">Reproduce</a>
</p>

`Chat'eau` runs daily 1 to 90 day river flow and drought forecasts across 654 French gauging stations. While our production CI runner uses a compact `1.7 MB` `regional_lstm_200.pt` checkpoint for zero secret CPU speed, our preregistered 30 basin multi model benchmark systematically stress tested Mistral AI's time series foundation model `Timestral-28M` across zero shot inference, log transforms, multivariate hydrological covariates, MLP and sequence adapters, physics fusion with `GR6J`, Rank 8 LoRA fine tuning, and convex quantile ensembling.

This note summarizes every verified result, including where `Timestral-28M` leads all other model families and where it fails.

## Executive summary

* **Zero shot beats calibrated physics on most basins:** Out of the box, `timestral_28m_zs` reaches `0.749` archived NWP KGE and `80.3%` empirical coverage (target `80%`), outperforming open loop `gr6j_cemaneige` (`0.510` KGE) on `21/30` catchments without seeing a single French training day.
* **Scaling `TimestralSeqAdapter` 3x turns a foundation model into a karst leader:** Moving from `1,950` to `5,905` training windows with a 14 day GRU residual adapter lifts `Timestral-28M` to `0.823` NWP KGE and `0.892` observed weather KGE (`0.851` NSE), outperforming the 30 basin `regional_lstm` on oracle weather and winning #1 in `karst_groundwater` (`0.938` NWP KGE).
* **Rank 8 LoRA v2 delivers the best drought low flow skill across every model tested:** Updating only `645,120` parameters (`2.266%` of `28,466,304`) with a `512` day context and 3 hydrological covariates reaches **`0.671` Low KGE** under archived NWP (`0.673` observed, `0.0518` Low MAE), ahead of every LSTM, hybrid, and ensemble variant.
* **Foundation and neural families are complementary, not redundant:** In 4 family convex quantile ensembles, validation optimization assigns **`52.8%` combined weight** to `Timestral-28M` variants globally (`74.1%` in `karst_groundwater`), pushing NWP NSE to `0.848`, log NSE to `0.918`, MAE to `0.336`, and CRPS to `0.242`.

## Experimental setup

All experiments share the same preregistered `CAMELS-FR` benchmark protocol so every ablation is strictly comparable:

* **Stations and regimes:** 30 stratified French catchments across 5 hydrological regimes (`alpine_snow`, `karst_groundwater`, `large_mainstem`, `mediterranean_dry`, and `oceanic_pluvial`, 6 basins each).
* **Temporal split:** Train `2012-01-01` to `2019-12-31` (warmup from `2011-01-01`), validation and split conformal calibration `2020-01-01` to `2021-12-31` (`52` issue dates, `1,560` validation windows), and held out test `2022-06-01` to `2025-11-30` (`91` non overlapping 14 day windows per station).
* **Weather forcing modes:** Primary operational evaluation uses **archived operational OpenMeteo NWP forecasts**; diagnostic evaluation uses **observed oracle weather** to isolate hydrological modeling error from weather forecast error.
* **Training hardware:** Apple Silicon (`mps`) for adapter and LoRA experiments (roughly 17 to 18 minutes per full run); CPU for zero shot ablations and daily CI.
* **Baselines included for context:** Open loop `gr6j_cemaneige` (per basin physics baseline), `regional_lstm` trained on the same 30 basins, and `regional_lstm_200` v2 trained on 200 basins with 17 static catchment attributes.

## Full `Timestral-28M` progression table

Median metrics across the 30 stratified `CAMELS-FR` basins (`2022-06-01` to `2025-11-30`, 91 non overlapping 14 day windows per station). Bold values mark the best score in each column among the rows shown.

| Model | Role or change | NWP KGE ↑ | NWP NSE ↑ | log NSE ↑ | NWP MAE ↓ | NWP CRPS ↓ | 80% Cov | Peak (d) ↓ | Low KGE ↑ | High KGE ↑ | Obs KGE ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gr6j_cemaneige` | Open loop physics baseline | 0.510 | 0.379 | 0.400 | 0.903 | 0.903 | 0.0% | 3.08 | -1.855 | 0.237 | 0.506 |
| `timestral_28m_zs` | Raw zero shot | 0.749 | 0.747 | 0.865 | 0.452 | 0.320 | **80.3%** | 2.59 | 0.533 | 0.349 | 0.806 |
| `timestral_28m_log_zs` | Log flow zero shot | 0.760 | 0.742 | 0.869 | 0.438 | 0.372 | 79.9% | 2.46 | 0.504 | 0.362 | 0.832 |
| `timestral_28m_hydro_zs` | Zero shot + raw hydro covariates | 0.740 | 0.714 | 0.854 | 0.765 | 0.649 | 73.7% | 2.52 | 0.541 | 0.376 | 0.830 |
| `timestral_28m_adapted` | Lightweight MLP adapter | 0.771 | 0.769 | 0.891 | 0.435 | 0.307 | 77.2% | 2.45 | 0.633 | 0.400 | 0.875 |
| `timestral_28m_seq_no_noise` | 14d GRU `TimestralSeqAdapter` (`1,950` win.) | 0.790 | 0.781 | 0.894 | 0.424 | 0.302 | 74.2% | 2.60 | 0.633 | 0.495 | 0.873 |
| `timestral_28m_seq_gr6j_nwp_noise` | `GR6J` physics fusion (`1,950` win.) | 0.820 | 0.796 | 0.902 | 0.409 | 0.284 | 76.7% | 2.75 | 0.607 | 0.498 | 0.881 |
| `timestral_28m_seq_more_win_no_noise` | 3x data GRU adapter (`5,905` win.) | 0.823 | 0.808 | 0.905 | 0.405 | 0.274 | 75.1% | 2.49 | 0.598 | 0.491 | 0.892 |
| `timestral_28m_lora_r8` | Rank 8 LoRA v1 (`256`d context) | 0.803 | 0.772 | 0.874 | 0.461 | 0.351 | 77.6% | 2.69 | 0.469 | 0.392 | 0.847 |
| `timestral_28m_lora_v2` | Rank 8 LoRA v2 (`512`d, hydro cov.) | 0.808 | 0.797 | 0.895 | 0.389 | 0.275 | 77.2% | 2.59 | **0.671** | 0.422 | 0.854 |
| `ensemble_4fam_with_lora_global` | 4 family ensemble (with LoRA v1) | 0.841 | **0.848** | **0.918** | 0.341 | **0.242** | 75.7% | 2.37 | 0.595 | **0.526** | 0.888 |
| `ensemble_with_lora_v2_global` | 4 family ensemble (with LoRA v2) | 0.826 | 0.845 | 0.917 | **0.336** | 0.243 | 76.6% | 2.43 | 0.650 | 0.524 | 0.882 |
| `regional_lstm` (ref.) | 30 basin LSTM baseline | 0.827 | 0.821 | 0.904 | 0.374 | 0.266 | 76.7% | **2.35** | 0.496 | 0.478 | 0.865 |
| `regional_lstm_200` (ref.) | 200 basin v2 (live CI model) | **0.867** | 0.819 | 0.905 | 0.367 | 0.259 | **80.3%** | 2.47 | 0.490 | 0.520 | **0.896** |

*Note on `ensemble_with_lora_v2_global`: under observed oracle weather, it also achieves the lowest CRPS (`0.238`) and fastest peak timing MAE (`2.22` d) of the entire evaluation suite.*

## What worked best

### 1. Zero shot calibration and karst dominance

Raw `timestral_28m_zs` already arrives well calibrated on river flow uncertainty (`80.3%` empirical coverage against an `80%` target) and beats open loop `gr6j_cemaneige` on `21/30` basins (`0.749` vs `0.510` NWP KGE). On slow responding `karst_groundwater` rivers, zero shot `Timestral-28M` reaches `0.867` NWP KGE, reflecting strong autoregressive memory for aquifer recession curves.

Log transforming flow before zero shot inference (`timestral_28m_log_zs`) beat raw zero shot on `25/30` basins on KGE (`0.760` vs `0.749`, and `0.832` vs `0.806` observed), but widened quantile spread and degraded CRPS (`0.320` to `0.372`). In practice, log flow transforms help best when paired with fine tuning or an adapter rather than raw zero shot decoding.

### 2. Scaling `TimestralSeqAdapter` 3x vs `GR6J` physics fusion

Two different interventions pushed the frozen backbone past `0.82` NWP KGE:

* **Physics fusion (`exp1_gr6j_fusion`):** Adding four `GR6J` features (`log_gr6j_p50`, `log_gr6j_delta_t0`, `log_gr6j_res_t0`, `log_ts_minus_gr6j`) on `1,950` training windows improved `train28` on `24/30` basins (`0.790` to `0.820` NWP KGE, `0.607` Low KGE), though peak timing slipped from `2.60` d to `2.75` d.
* **Scaling training windows 3x (`exp2_more_windows`):** Simply expanding from `1,950` to `5,905` windows (`step_days=14`, best epoch `27/45`, ~18 minutes on `mps`) without `GR6J` outperformed the physics fusion variant on overall NWP KGE (`0.823`), NSE (`0.808`), CRPS (`0.274`), peak timing (`2.49` d), and observed weather KGE (`0.892` vs `0.865` for the 30 basin `regional_lstm`). It also became the #1 single model in `karst_groundwater` (`0.938` NWP KGE).

### 3. Rank 8 LoRA v2 for drought low flows and 4 family ensembling

Our strongest scientific finding came from **Rank 8 LoRA** (`alpha=16`, `dropout=0.05`, `645,120` trainable parameters, `2.266%` of `28,466,304` total weights):

* **LoRA v1 (`256`d context, 4 epochs):** Lifted zero shot KGE from `0.749` to `0.803` and became the #1 NWP model in `alpine_snow` (`0.864`, beating the 30 basin `regional_lstm` at `0.847`), but suffered on CRPS (`0.351`) and low flows (`0.469`).
* **LoRA v2 (`512`d context, 3 hydro covariates: `effective_precip_mm`, `temp_c`, `pet_mm`):** Slashed CRPS from `0.351` to `0.275`, lifted NWP KGE to `0.808` and MAE to `0.389`, and set the **#1 `Low KGE` across every model in the entire benchmark (`0.671` NWP, `0.673` observed, `0.0518` Low MAE)**. Its low flow advantage was especially sharp in `oceanic_pluvial` (`0.867` Low KGE) and `mediterranean_dry` (`0.686` Low KGE).
* **Convex quantile ensembling:** Validation pinball loss optimization confirmed that `Timestral-28M` adds genuine orthogonal signal to `regional_lstm` and `hybrid_gr6j_residual`:
  * `ensemble_4fam_with_lora_global` weights `[0.490, 0.336, 0.045, 0.129]` (`46.5%` combined Timestral weight) reached the best NWP **NSE (`0.848`)**, **log NSE (`0.918`)**, **CRPS (`0.242`)**, and **High KGE (`0.526`)**.
  * `ensemble_with_lora_v2_global` weights `[0.444, 0.202, 0.028, 0.326]` (**`52.8%` combined Timestral weight**; **`74.1%`** in `karst_groundwater` per regime: `0.403` LoRA v2 + `0.338` SeqAdapter) achieved the best NWP **MAE (`0.336`)**, strong drought skill (`0.650` Low KGE), and the best observed **CRPS (`0.238`)** and **peak timing (`2.22` d)**.

## Honest failure modes and operational trade offs

Publishing only the headline wins hides the lessons that matter most when deploying a time series foundation model in production. Here are the five real failure modes we hit:

1. **Zero shot raw hydrological covariates destabilize tail basins.** Feeding unadapted precipitation, temperature, and PET covariates into zero shot `timestral_28m_hydro_zs` barely moved median KGE (`0.740` vs `0.749`) while blowing up outlier basins: mean NWP KGE collapsed to **`-0.939`** and mean NWP NSE collapsed to **`-55.83`** (`-263.90` on observed weather). Foundation model covariate pathways need domain adaptation before trusting tail predictions on heavy tailed physical series.
2. **LoRA overfits rapidly past epoch 2 on 30 basins.** In `exp4_timestral_lora_v2`, validation pinball log loss improved sharply from `0.0513` (zero shot) to `0.0456` at epoch 2, then degraded monotonically through epoch 8 (`0.0486`) while training loss kept falling (`0.0366`). Tight early stopping, low rank regularization, and broader multi basin pretraining are essential.
3. **Flashy `mediterranean_dry` convective peaks stay hard.** On `mediterranean_dry` catchments, standalone `Timestral-28M` NWP KGE lagged `hybrid_gr6j_residual` (`0.695`) across all single model variants (`0.292` zero shot, `0.422` LoRA v2, `0.463` SeqAdapter), even though LoRA v2 dominated the **low flow** slice (`0.686` Low KGE) on those exact same dry rivers.
4. **Synthetic NWP noise helped at small data scale, then hurt at 3x windows.** At `1,950` windows, injecting synthetic NWP noise lifted `Low KGE` (`0.633` to `0.639`) and `GR6J` fusion KGE (`0.816` to `0.820`). At `5,905` windows, it hurt every headline NWP metric (`0.823` down to `0.819` KGE, `0.274` up to `0.314` CRPS), suggesting the larger sample of real historical weather variability already acts as a better regularizer.
5. **CPU budget keeps `regional_lstm_200` in the daily live pipeline.** `Chat'eau` refreshes 654 French stations daily out to 90 days (51 member `ECMWF SEAS5` ensembles) on a free GitHub Actions CPU runner. A `1.7 MB` `regional_lstm_200.pt` checkpoint delivers `0.867` NWP KGE (`0.824` on 40 unseen PUB basins) in minutes with zero GPU cost, whereas rolling out `Timestral-28M` across 654 × 51 seasonal members is currently too slow for that free CI budget.

## Practical wishlist for next generation time series foundation models

Based on running `Timestral-28M` end to end against `GR6J` and regional LSTMs on real European hydrology, three capabilities would unlock massive gains on physical systems:

1. **Native static entity conditioning:** Hydrology separates basins by area, elevation, karst fraction, soil, and land cover. Static catchment attributes drove a `+0.166` unseen basin KGE jump on `regional_lstm_200` (`0.658` to `0.824`); native static tokens in a foundation model would reduce adaptation data requirements even further.
2. **Positivity and heavy tail / log space quantile heads:** River discharge spans orders of magnitude with zero floors and skewed flood peaks. Built in non negative or variance stabilized output heads would eliminate the zero shot trade off where log transforms improved KGE on `25/30` basins yet worsened CRPS.
3. **High throughput batched rollout for dynamical ensembles:** Operational seasonal forecasting pairs hydrology models with 50+ member meteorological ensembles (`ECMWF SEAS5`). Fast batched covariate rollouts on CPU and edge hardware would make foundation models practical inside zero secret operational pipelines.

## Reproducing every table in this note

Every experiment, checkpoint metric, and negative result referenced above is committed directly in `benchmark/multi_basin/`:

* **Benchmark report and core runner:** [REPORT.md](../benchmark/multi_basin/results/REPORT.md) · [run_benchmark.py](../benchmark/multi_basin/run_benchmark.py)
* **Zero shot log and hydro covariate ablations:** [ablate_timestral.py](../benchmark/multi_basin/ablate_timestral.py) · [timestral_ablation.json](../benchmark/multi_basin/results/timestral_ablation.json)
* **14d GRU `TimestralSeqAdapter` (`1,950` win.):** [eval_seq_adapter.py](../benchmark/multi_basin/eval_seq_adapter.py) · [timestral_seq_adapter.json](../benchmark/multi_basin/results/timestral_seq_adapter.json)
* **`GR6J` physics fusion (`exp1`):** [eval_exp1_gr6j_fusion.py](../benchmark/multi_basin/eval_exp1_gr6j_fusion.py) · [exp1_gr6j_fusion.json](../benchmark/multi_basin/results/exp1_gr6j_fusion.json)
* **3x window scaling (`exp2`):** [eval_exp2_more_windows.py](../benchmark/multi_basin/eval_exp2_more_windows.py) · [exp2_more_windows.json](../benchmark/multi_basin/results/exp2_more_windows.json)
* **Rank 8 LoRA v1 + 4 family ensemble (`exp3` / `exp4`):** [eval_exp4_lora.py](../benchmark/multi_basin/eval_exp4_lora.py) · [exp4_timestral_lora.json](../benchmark/multi_basin/results/exp4_timestral_lora.json) · [eval_exp3_with_lora.py](../benchmark/multi_basin/eval_exp3_with_lora.py) · [exp3_ensemble_with_lora.json](../benchmark/multi_basin/results/exp3_ensemble_with_lora.json)
* **Rank 8 LoRA v2 (`512`d, hydro covariates):** [eval_exp4_lora_v2.py](../benchmark/multi_basin/eval_exp4_lora_v2.py) · [exp4_timestral_lora_v2.json](../benchmark/multi_basin/results/exp4_timestral_lora_v2.json)
