# Public Offline Demo Hosting Guide

The public demo entrypoint [streamlit_app/demo_app.py](../streamlit_app/demo_app.py) forces `CHATEAU_DEMO_MODE=1` and serves **Benchmark** and **Replay** only. It requires no `.env` file, no Mistral API key, no ClickHouse credentials, and no Langfuse keys.

## What visitors see

* **Benchmark** (default landing view): interactive 30 basin `CAMELS-FR` results loaded from committed files in `benchmark/multi_basin/`, comparing open loop GR6J, assimilated GR6J, zero shot and adapted `Timestral-28M`, regional probabilistic LSTM, and hybrid GR6J residual on archived OpenMeteo NWP forecasts and observed weather diagnostics.
* **Replay**: shows the captured historical ClickHouse irrigation run from local file `streamlit_app/data/samples/replay.json` with a `"Flow only, no rain included."` notice, collapsed agent handoff and score expanders for a cleaner layout, and wrapped SQL blocks.
* **Recommendations toggle**: visitors can switch recommendations off in the sidebar on Replay to inspect forecasts alone.
* **No Sample or ClickHouse option**: fictional Sample mode has been removed completely, and live database mode is hidden in demo mode.

## Local clean clone launch

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/demo_app.py
```

## Streamlit Community Cloud

1. After Gabriel approves deployment, connect `GabrielRw/chateau` on branch `main`.
2. Set **Main file path** to `streamlit_app/demo_app.py`.
3. Select **Python 3.12** under Advanced settings.
4. Leave **Secrets** completely empty.
5. Note: Streamlit Community Cloud automatically installs `streamlit_app/requirements.txt` when present.

## Container hosting (Render, Fly, or Docker)

Use Python 3.12, install `streamlit_app/requirements.txt` only (no PyTorch or SciPy needed), and run:

```sh
streamlit run streamlit_app/demo_app.py --server.port=8501 --server.address=0.0.0.0
```

Wait for explicit approval from Gabriel before deploying publicly.