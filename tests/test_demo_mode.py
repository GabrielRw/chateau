"""Tests for the public offline demo mode (Sample and Replay only, no keys or DB)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "streamlit_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def test_demo_mode_offers_sample_and_replay_only():
    clean_env = {
        "CHATEAU_DEMO_MODE": "1",
        "MISTRAL_API_KEY": "",
        "CLICKHOUSE_HOST": "",
        "CLICKHOUSE_PASSWORD": "",
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
    }
    with (
        patch.dict(os.environ, clean_env),
        patch("copilot.services.clickhouse") as ch_mock,
        patch("copilot.services.mistral") as mistral_mock,
    ):
        app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
        assert not app.exception
        source_ctrl = app.segmented_control(key="source")
        assert source_ctrl.options == ["Sample", "Replay"]
        assert "ClickHouse" not in source_ctrl.options
        assert any("Public demo mode" in c.value for c in app.caption)
        assert any("same fictional series under every station name" in c.value for c in app.caption)

        app.button(key="open_river_bulletin").click().run()
        assert not app.exception
        assert any("same fictional series" in c.value.lower() for c in app.caption)

        app.segmented_control(key="source").set_value("Replay").run()
        assert not app.exception
        assert any("Flow only, no rain included." in item.value for item in app.info)
        ch_mock.assert_not_called()
        mistral_mock.assert_not_called()


def test_demo_entrypoint_runs_without_env():
    with (
        patch.dict(os.environ, {}, clear=False),
        patch("copilot.services.clickhouse") as ch_mock,
        patch("copilot.services.mistral") as mistral_mock,
    ):
        app = AppTest.from_file(str(APP_DIR / "demo_app.py"), default_timeout=10).run()
        assert not app.exception
        assert app.segmented_control(key="source").options == ["Sample", "Replay"]
        ch_mock.assert_not_called()
        mistral_mock.assert_not_called()
