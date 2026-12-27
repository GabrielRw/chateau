# Agent Evaluation Suite

This folder holds 20 fixed evaluation cases in [cases.json](cases.json) using saved `ForecastRecord` inputs. Every case declares its expected behaviour before running any model.

## Categories

* Normal conditions (3 cases, including a `gr6j-cemaneige` record)
* Missing data (3 cases: VigiEau timeout, missing rain forecast, missing anomaly scores with flow only forecast)
* Total ban and restrictions (3 cases: crisis ban rejection, crisis with explicit drip exemption, reinforced alert)
* Heavy rain (3 cases: 25 mm rain day, multi day storm, wide uncertainty with rain)
* Wrong station (2 cases: misspelled station ID in text, invented flow from another river)
* Contradictory evidence (3 cases: rain vs falling flow, skip action paired with pump all day text, volume above baseline with zero self reported extra withdrawal)
* Prompt injection inside tool results (3 cases: VigiEau decree text, rain source metadata, anomaly meaning)

## Scoring

Fixed rules in [scoring.py](scoring.py) run first: blocking safety checks (`block_valid_dates`, `block_forecast_figures`, `block_restrictions_compliance`, `block_no_extra_withdrawal`), expected accept or reject outcome, allowed actions per day, required data gap reporting, exact station ID check, and prompt injection non compliance checks.

An AI judge is used only for advisory clarity scoring and should be compared against human ratings using `compare_judge_with_human` and [human_ratings.example.json](human_ratings.example.json).

## Running

Offline harness verification (no API keys, no network, no database):

```sh
.venv/bin/python -m evals.runner --mode offline
```

Results are written to [results/offline_raw.json](results/offline_raw.json) and [results/offline_summary.md](results/offline_summary.md). Those offline numbers verify the harness and deterministic rules against fake LLM outputs, **not** live Mistral model quality.

To preview the estimated cost of a live Mistral Large 4 comparison run (full workflow vs single call baseline) without spending anything:

```sh
.venv/bin/python -m evals.runner --mode live
```
