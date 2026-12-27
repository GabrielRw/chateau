# Public Offline Demo Hosting Guide

The public demo entrypoint [streamlit_app/demo_app.py](../streamlit_app/demo_app.py) forces `CHATEAU_DEMO_MODE=1` and serves the full width **30 basin `CAMELS-FR` benchmark** with no sidebar, no `.env` file, no Mistral API key, no ClickHouse credentials, and no Langfuse keys.

## What visitors see

* **Overview & Regimes**: overall 6 model comparison table, per regime median KGE chart and table, Day 1 to Day 14 forecast skill degradation chart, head to head win counts vs open loop and assimilated GR6J, methodological caveats, and the benchmark protocol summary.
* **Station Explorer**: interactive PyDeck France map with river outlines and 30 regime colored clickable stations, catchment attributes, interactive backtest hydrographs with curve checkboxes and lead day filters, and per station metrics.
* **No sidebar, Sample, Replay, or ClickHouse option**: visitors land directly on the real 30 basin benchmark.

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
