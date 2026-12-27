import ast
from pathlib import Path

import numpy as np
import pandas as pd

from model.pet import oudin_pet

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_oudin_pet_bounds_and_seasonality():
    cold_dates = pd.DatetimeIndex(["2025-01-15", "2025-07-15"])
    cold = oudin_pet(cold_dates, np.array([-10.0, -5.0]), lat_deg=46.0)
    assert cold.shape == (2,)
    assert np.all(cold == 0.0)

    season_dates = pd.DatetimeIndex(["2025-01-15", "2025-07-15"])
    seasonal = oudin_pet(season_dates, np.array([10.0, 10.0]), lat_deg=46.0)
    assert seasonal[1] > seasonal[0]

    summer = oudin_pet(pd.DatetimeIndex(["2025-07-15"]), np.array([20.0]), lat_deg=46.0)
    assert summer.shape == (1,)
    assert 3.0 <= summer[0] <= 5.5


def test_core_packages_do_not_import_gpl_benchmark():
    for folder in ("model", "forecast_server", "ingest", "streamlit_app"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "gr6j_cemaneige" not in node.module, f"{path} imports {node.module}"
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "gr6j_cemaneige" not in alias.name, f"{path} imports {alias.name}"
