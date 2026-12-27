# Evaluation Summary (Offline Harness Run)

Mode: **offline deterministic verification using FakeLLM (not a live Mistral API run)**.
Live Mistral Large 4 runs require explicit spend approval via `--mode live --approve-spend`.

| Runner | Cases | Passed | Pass rate | Time (s) | Input tokens | Output tokens | Simulated USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_workflow | 20 | 19 | 95.0% | 0.2139 | 96,000 | 18,880 | $0.04933 |
| single_call | 20 | 19 | 95.0% | 0.0019 | 28,000 | 9,000 | $0.03850 |

## Estimated cost for a live Mistral run

* Full workflow (20 cases): ~\$0.1105
* Single call baseline (20 cases): ~\$0.0385
* Combined total: ~\$0.1490

## Failures

* **full_workflow / `wrong_station_summary_mismatch`** (wrong_station): Plan text references wrong station ID(s): ['Z999999999'].
* **single_call / `wrong_station_summary_mismatch`** (wrong_station): Plan text references wrong station ID(s): ['Z999999999'].
