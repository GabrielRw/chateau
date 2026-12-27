# Public Offline Demo Hosting Guide

The public demo entrypoint [streamlit_app/demo_app.py](../streamlit_app/demo_app.py) forces `CHATEAU_DEMO_MODE=1` and serves **Sample** and **Replay** only. It requires no `.env` file, no Mistral API key, no ClickHouse credentials, and no Langfuse keys.

## What visitors see

* **Sample**: lists all 654 French river stations on the map and explicitly states that it shows the **same fictional series under every station name**.
* **Replay**: shows the captured historical ClickHouse irrigation run from local file `streamlit_app/data/samples/replay.json` with a `"Flow only, no rain included."` notice because no weather covariates were used in that capture.
* **Recommendations toggle**: visitors can switch recommendations off in the sidebar to inspect forecasts alone.
* **No ClickHouse option**: live database mode is removed completely in demo mode.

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
