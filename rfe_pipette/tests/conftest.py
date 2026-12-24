"""Make the repo root importable when pytest is launched from this folder."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest


@pytest.fixture(autouse=True)
def _no_live_env(monkeypatch):
    """Tests never reach a live model, whatever the shell has exported."""
    for name in (
        "OLLAMA_API_KEY",
        "OLLAMA_BASE_URL",
        "OLLAMA_HOST",
        "OLLAMA_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_VLM_MODEL",
        "GEMINI_THINKING_LEVEL",
        "RFE_PLAN_PROVIDER",
        "RFE_VLM_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
