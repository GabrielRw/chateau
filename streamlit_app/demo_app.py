"""Offline public demo entrypoint showing the 30 basin CAMELS-FR benchmark (no sidebar, keys, or database access)."""

import os
import runpy
from pathlib import Path

os.environ["CHATEAU_DEMO_MODE"] = "1"
os.environ.setdefault("MISTRAL_API_KEY", "")
os.environ.setdefault("CLICKHOUSE_HOST", "")
os.environ.setdefault("CLICKHOUSE_PASSWORD", "")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "")

runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
