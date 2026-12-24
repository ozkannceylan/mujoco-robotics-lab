"""Schema, ledger, and offline planner."""

from __future__ import annotations

import json

import pytest

from rfe_pipette.protocol import EXPECTED_WELLS, load_protocol_text, reference_plan
from rfe_pipette.providers import (
    TEMPERATURE,
    GeminiProvider,
    MockProvider,
    OllamaProvider,
    cache_key,
    compile_plan,
    select_provider,
)
from rfe_pipette.schema import PlanValidationError, physical_errors, schema_errors, validate_plan
from rfe_pipette.volumes import simulate, volumes_match_expected


def test_reference_plan_matches_expected_table():
    final, errors = simulate(reference_plan())
    assert errors == []
    assert volumes_match_expected(final)
    for well, expected in EXPECTED_WELLS.items():
        assert final["wells"][well]["volume_ul"] == expected["volume_ul"]
        assert final["wells"][well]["concentration"] == expected["concentration"]


def test_schema_accepts_reference_plan():
    assert validate_plan(reference_plan())["protocol_id"] == "serial_dilution_row_a_v1"


def test_schema_rejects_unknown_op_and_oversize_volume():
    plan = reference_plan()
    plan["steps"][0] = {"op": "shake"}
    assert any("op" in message for message in schema_errors(plan))
    plan = reference_plan()
    plan["steps"][2]["volume_ul"] = 1500
    with pytest.raises(PlanValidationError):
        validate_plan(plan)


def test_physical_check_rejects_aspirate_without_a_tip():
    plan = {
        "protocol_id": "bad",
        "schema_version": "1.0",
        "steps": [{"op": "aspirate", "source": "reservoir", "volume_ul": 50}],
    }
    assert schema_errors(plan) == []
    assert physical_errors(plan)


def test_outcome_check_rejects_a_short_transfer():
    plan = reference_plan()
    plan["steps"] = [
        step for step in plan["steps"] if not (step["op"] == "dispense" and step.get("destination") == "A6")
    ]
    with pytest.raises(PlanValidationError):
        validate_plan(plan)


def test_cache_returns_the_same_plan_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("RFE_PLAN_PROVIDER", "ollama")
    text = load_protocol_text()
    first = compile_plan(text, cache_dir=tmp_path)
    assert first == reference_plan()
    # A second call must hit the file even if generation would fail.
    class _Boom(MockProvider):
        def generate(self, protocol_text: str) -> dict:
            raise AssertionError("cache miss")

    second = compile_plan(text, provider=_Boom(), cache_dir=tmp_path)
    assert second == first
    stored = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert stored["temperature"] == 0
    assert "api_key" not in stored
    assert cache_key(text) == stored["cache_key"]


def test_online_requests_use_temperature_zero_and_omit_the_key():
    ollama_url, ollama_body = OllamaProvider(api_key="ollama-secret", model="deepseek-v3.1:671b").request("protocol")
    encoded = json.dumps(ollama_body)
    assert ollama_body["options"]["temperature"] == TEMPERATURE == 0
    assert "ollama-secret" not in encoded
    assert "ollama-secret" not in ollama_url

    gemini_url, gemini_body = GeminiProvider(api_key="gemini-secret", model="gemini-2.0-flash").request("protocol")
    assert gemini_body["generationConfig"]["temperature"] == 0
    assert "gemini-secret" not in gemini_url
    assert "gemini-secret" not in json.dumps(gemini_body)


def test_missing_key_selects_the_mock(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("RFE_PLAN_PROVIDER", "ollama")
    assert isinstance(select_provider(), MockProvider)
    monkeypatch.setenv("RFE_PLAN_PROVIDER", "gemini")
    assert isinstance(select_provider(), MockProvider)
