<p align="center">
  <img src="streamlit_app/static/chateau-logo.png" alt="Chat'eau logo" width="120">
</p>

<h1 align="center">Chat'eau</h1>

<p align="center">
  <strong>River flow forecasting, drought bulletins, and human reviewed water plans for France.</strong>
  <br>
  <em>Fork of <a href="https://github.com/kacigaya/mistral-hackathon">kacigaya/mistral-hackathon</a>, originally built by four contributors at the Mistral Hackathon on 5 December 2026.</em>
</p>

<div align="center">
  <img width="640" height="360" alt="7a4778be-e253-461a-b6b2-9ca8540c145a" src="https://github.com/user-attachments/assets/64fa74d2-68cd-4c19-b6b2-9ca8540c145a" />
</div>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.12" src="https://shieldcn.dev/badge/Python-3.12-3776ab.svg?variant=secondary&amp;logo=python"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit 1.68" src="https://shieldcn.dev/badge/Streamlit-1.68-ff4b4b.svg?variant=secondary&amp;logo=streamlit"></a>
  <a href="https://clickhouse.com/docs"><img alt="ClickHouse" src="https://shieldcn.dev/badge/ClickHouse-Cloud-ffcc01.svg?variant=secondary&amp;logo=clickhouse"></a>
  <a href="https://docs.mistral.ai/models/mistral-large-4-0.md"><img alt="Mistral Large 4 and Timestral" src="https://shieldcn.dev/badge/Mistral-Large_4_%2B_Timestral-fa520f.svg?variant=secondary&amp;logo=mistralai"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://shieldcn.dev/badge/FastAPI-CPU_Inference-009688.svg?variant=secondary&amp;logo=fastapi"></a>
  <a href="https://langfuse.com/docs"><img alt="Langfuse 5.3" src="https://shieldcn.dev/badge/Langfuse-5.3-000000.svg?variant=secondary"></a>
</p>

## About this fork

Chat'eau was originally built by four contributors at the Mistral Hackathon on 5 December 2026 in [kacigaya/mistral-hackathon](https://github.com/kacigaya/mistral-hackathon) (base commit `2692f39`). This fork keeps the original Git history intact and focuses strictly on reliability, reproducibility, safety checks, and honest claims rather than new features.

Later changes in this fork (separate from the hackathon version):

* Reproducible clean clone, pinned dependencies, pinned Timestral commit and model revision, and GitHub Actions CI without secrets ([PR #1](https://github.com/GabrielRw/chateau/pull/1)).
* MIT license for core code with Oudin PET decoupled from the optional GPL 2 benchmark ([PR #2](https://github.com/GabrielRw/chateau/pull/2)).
* Separation of forecast records, pure rules, ports, fakes, and recommendation workflows, plus a toggle to view forecasts with recommendations switched off ([PR #3](https://github.com/GabrielRw/chateau/pull/3)).
* Blocking irrigation safety checks with one retry and rejection without saving on a second failure ([PR #4](https://github.com/GabrielRw/chateau/pull/4)).
* Forecast server fix separating last observed flow from forecast origin and `as_of` weather cutoff, incremental OpenMeteo forecast refresh, and `"Flow only, no rain included."` UI notices ([PR #5](https://github.com/GabrielRw/chateau/pull/5)).
* Offline 20 case agent evaluation suite comparing the full workflow against a single call baseline ([PR #6](https://github.com/GabrielRw/chateau/pull/6)).

## Results and limits

### Preregistered 30 basin benchmark (archived NWP forecasts)

See [benchmark/multi_basin/results/REPORT.md](benchmark/multi_basin/results/REPORT.md), [summary.json](benchmark/multi_basin/results/summary.json), and [per_station.csv](benchmark/multi_basin/results/per_station.csv) for full committed results across 30 stratified `CAMELS-FR` stations (5 regimes, 6 basins each, train `2012` to `2019`, validation and conformal calibration `2020` to `2021`, held out test `2022-06-01` to `2025-11-30`, 91 non overlapping 14 day windows per basin, **archived OpenMeteo NWP forecasts**).

| Model | Median KGE ↑ | Median NSE ↑ | Median log NSE ↑ | Median MAE ↓ | Median CRPS ↓ | 80% Cov | Peak Timing (d) ↓ | Low KGE ↑ | Wins vs GR6J | Wins vs Assim. GR6J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gr6j_cemaneige` (open loop) | 0.510 | 0.379 | 0.400 | 0.903 | 0.903 | 0.00 | 3.08 | -1.855 | baseline | 0/30 |
| `gr6j_assimilated` | 0.687 | 0.603 | 0.602 | 0.799 | 0.799 | 0.00 | 3.55 | -1.263 | 30/30 | baseline |
| `timestral_28m_zs` (zero shot) | 0.749 | 0.747 | 0.865 | 0.452 | 0.320 | 0.80 | 2.59 | 0.533 | 21/30 | 18/30 |
| `timestral_28m_adapted` | 0.771 | 0.769 | 0.891 | 0.435 | 0.307 | 0.77 | 2.45 | **0.633** | 23/30 | 19/30 |
| `regional_lstm` | 0.827 | **0.821** | **0.904** | **0.374** | **0.266** | 0.77 | **2.35** | 0.496 | 26/30 | **23/30** |
| `hybrid_gr6j_residual` | **0.833** | 0.756 | 0.878 | 0.488 | 0.318 | 0.74 | 2.59 | 0.279 | 26/30 | 22/30 |

Key takeaways and honest limits:

* `regional_lstm` wins overall median NSE, log NSE, MAE, CRPS, peak timing error, and high flow KGE, and leads `alpine_snow`, `karst_groundwater`, and `large_mainstem` (with upstream gauges).
* `hybrid_gr6j_residual` wins overall median KGE (`0.833`), `mediterranean_dry` (`0.695`), and `oceanic_pluvial` (`0.922`).
* `timestral_28m_adapted` wins drought low flow KGE (`0.633` vs `0.533` zero shot, `0.496` LSTM, and `-1.263` assimilated GR6J) and reaches `0.875` KGE on observed oracle weather (highest of all 6 models).
* GR6J still wins on specific basins: open loop `gr6j_cemaneige` beats `timestral_28m_zs` on 9/30 basins, `timestral_28m_adapted` on 7/30, and `regional_lstm` on 4/30 (`Y532501001`, `M068061010`, `J320571001`, `J272301001`), and beats both zero shot and adapted Timestral on the `mediterranean_dry` regime median.
* Fairness caveat: GR6J used single point OpenMeteo forcing and Python `maxiter=40` KGE calibration rather than catchment averaged SAFRAN forcing or full `airGR` log NSE optimization; deterministic GR6J outputs have no interval (`coverage_80 = 0.00`).

### Earlier hackathon single station figure (upstream PR 17)

For historical reference, [upstream pull request 17](https://github.com/kacigaya/mistral-hackathon/pull/17) reported average absolute errors (MAE, in m³/s, lower is better) over 12 issue dates in 2026 on station `U122401001` using **observed weather**:

| Model | Average error (m³/s) |
|---|---:|
| GR6J, the standard hydrological model | 0.84 |
| Plain Timestral | 0.94 |
| Chat'eau with storm component | 1.04 |

No result files are committed in this repository for those PR 17 figures.
* **Map vs stored forecasts**: the map lists 654 French gauging stations, but stored forecasts exist only for stations that have been run.
* **Separation does not guarantee accuracy**: recommendation code is separated from forecasting (`streamlit_app/copilot/records.py`, `rules.py`, `workflow.py`), but advice still depends on the forecast being right. Uncertainty intervals and missing rain warnings must reach the plan and human reviewer.
* **Agent evaluation status**: [evals/](evals/README.md) contains 20 fixed offline cases verified against fake LLM outputs only. Live Mistral Large 4 runs comparing the full workflow against a single call baseline await spend approval (estimated ~\$0.1490 combined).
* **Historical replay**: the captured replay in `streamlit_app/data/samples/replay.json` uses a flow only forecast (`timestral-28m`, no weather input). Recording a new `+meteo` replay awaits live access.
* **Illustrative barge values**: fluvial draft and tonnage figures are illustrative flow based estimates with no cited hydraulic rating curve.
* **Offline demo views**: fictional Sample mode, Replay mode, and recommendation views plus Mistral API connections have been removed from the UI. The public demo (`streamlit_app/demo_app.py`) opens full width with no sidebar directly on the real 30 basin `CAMELS-FR` benchmark. Local `streamlit_app/app.py` also includes optional live `ClickHouse` mode.

## How it works

```mermaid
flowchart LR
    Sources["CAMELS-FR, Hub'Eau, Open-Meteo, VigiEau"] --> Ingest[Ingest scripts]
    Ingest --> CH[(ClickHouse)]
    CH -->|"url() SQL call"| FastAPI["FastAPI + Timestral (CPU)"]
    FastAPI -->|"p10/p50/p90 & anomalies"| CH
    CH --> UI["Streamlit + PyDeck"]
    UI --> Copilot["Fixed workflow + Mistral Large 4"]
    Copilot -->|"Blocking safety checks"| Review["Human review"]
    Copilot --> LF["Langfuse traces & evals"]
```

1. Loaders in `ingest/` pull basin metadata and flows from CAMELS-FR, daily flows from Hub'Eau (`QmnJ`), weather and forecasts from Open-Meteo, and active drought decrees from VigiEau into ClickHouse.
2. ClickHouse SQL queries in `sql/forecast.sql` call `forecast_server/app.py` over `url()` to run Timestral 28M zero shot on CPU and store daily `p10`, `p50`, `p90` quantiles and anomaly scores.
3. The recommendation copilot runs a **fixed sequence of steps** in which Python code chooses each specialist's tools ([workflow.py](streamlit_app/copilot/workflow.py) and [specialists.py](streamlit_app/copilot/specialists.py)): Planner, Data and Forecast & Anomaly specialists, Critic, Drafter, Final decision, blocking safety checks (one retry, then reject without saving), and advisory Judge.
4. Saved drafts go to ClickHouse with `status = 'draft'` and require a human reviewer decision before counting as final.
5. Langfuse traces prompts, tool calls, SQL queries, blocking check outcomes, advisory scores, and reviewer decisions when configured.

## Stack

| Layer | Technology | Role |
|---|---|---|
| UI and map | Streamlit 1.68, PyDeck, Altair | 654 station France map, drought bulletin, backtest charts, and review form |
| Flow forecasting | Timestral-28M, PyTorch (CPU), FastAPI, Uvicorn | Zero shot quantile forecasts (`p10`/`p50`/`p90`) and anomaly scores via ClickHouse `url()` |
| Hydrology and outlooks | `scipy` (Layer D, outlooks, optional GR6J benchmark), Open-Meteo | Forecast covariates, outlooks, and optional rainfall runoff benchmark |
| Copilot and validation | Mistral Large 4 (`mistral-large-4-0`), `mistral-small-latest`, `jsonschema` | Fixed step recommendation workflow, blocking safety checks, and advisory judge |
| Storage | ClickHouse (`clickhouse-connect`) | Observations, forecasts, anomalies, weather, restrictions, benchmarks, and decisions |
| Tracing and evals | Langfuse 5.3 | Traces model calls, tool calls, SQL queries, safety checks, and human decisions |
| Data sources | CAMELS-FR, Hub'Eau, Open-Meteo, VigiEau | Basin attributes, daily hydrometry, weather forecasts, and drought restrictions |

## Quickstart

The `Benchmark` view works with no `.env`, API keys, or ClickHouse access (no sidebar, no Mistral API calls).

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/app.py
```

Open `http://127.0.0.1:8501` and pick **Benchmark** or **ClickHouse** under **Data source** (or launch `streamlit_app/demo_app.py` for the full width Benchmark demo with no sidebar).

For ClickHouse mode and local Timestral inference (SciPy is included in `requirements.txt`):

1. Copy `.env.example` to `.env` and fill `CLICKHOUSE_HOST`, `CLICKHOUSE_PASSWORD`, `MISTRAL_API_KEY`, and optionally `LANGFUSE_*` and `COPILOT_REVIEWER*`.
2. Install root dependencies and start the FastAPI forecast server:

   ```sh
   uv pip install --python .venv/bin/python -r requirements.txt
   .venv/bin/hf download mistralai/Timestral-28M config.json model.safetensors --revision 49b26409ac87b5935539a5d8ffe7f397b720db47 --local-dir models/Timestral-28M
   .venv/bin/uvicorn forecast_server.app:app --env-file .env --host 127.0.0.1 --port 8000
   ```

3. Follow the [ClickHouse and tunnel setup](AGENTS.md#timestral-28m-and-clickhouse).

Run the full test suite and offline evaluation harness:

```sh
uv pip install --python .venv/bin/python -r requirements.txt pytest==9.2.0
.venv/bin/python -m pytest tests -v
.venv/bin/python -m evals.runner --mode offline
```

## Licence

Core repository code is licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the optional GPL 2 benchmark (`benchmark/gr6j_cemaneige.py`), Apache 2.0 `mistralai/timestral`, and Mistral AI's Modified MIT licence for `Timestral-28M` model weights.

## Project layout

```text
streamlit_app/   Streamlit UI, France map, views, sample data, and recommendation workflow
forecast_server/ FastAPI service running Timestral CPU inference for ClickHouse url()
model/           Oudin PET, Layer D storm head, evaluation scripts, and 14d/90d outlooks
ingest/          Loaders for CAMELS-FR, Hub'Eau, Open-Meteo, NWP, and VigiEau
benchmark/       Optional GR6J-CemaNeige rainfall-runoff benchmark (GPL 2, airGR port)
evals/           Fixed 20 case offline agent evaluation suite and single call baseline
sql/             ClickHouse table schemas and Timestral SQL inference queries
tests/           Unit, boundary, safety check, eval, and Streamlit tests
```
