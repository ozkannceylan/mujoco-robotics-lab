"""Checker, retry loop, offline vision, and the plate-shift recovery."""

from __future__ import annotations

import inspect

import mujoco
import pytest

from rfe_pipette.brain import (
    demo_rejection,
    perception_error_m,
    plan_with_retries,
    run_shift_recovery,
)
from rfe_pipette.checker import check_plan
from rfe_pipette.plan_model import PlanModel
from rfe_pipette.policy import OVERLAY_POLICY, DeterministicImpedancePolicy
from rfe_pipette.protocol import load_protocol_text, reference_plan
from rfe_pipette.providers import ScriptedProvider
from rfe_pipette.scene import load_scene
from rfe_pipette.vlm import StubVLM, perceive, select_vlm
from rfe_pipette.volumes import initial_state
from rfe_pipette.scene import set_liquids


def test_overlay_names_the_vla_slot():
    assert DeterministicImpedancePolicy.name == "deterministic (VLA slot)"
    assert OVERLAY_POLICY == "Policy: deterministic (VLA slot)"


def test_pydantic_plan_accepts_the_reference_and_rejects_a_bad_volume():
    PlanModel.model_validate(reference_plan())
    bad = reference_plan()
    bad["steps"][2]["volume_ul"] = 1500
    result = check_plan(bad, check_motion=False)
    assert not result.ok
    assert any("1000" in reason or "volume" in reason for reason in result.reasons)


def test_checker_rejects_bad_volumes_and_order():
    no_tip = {
        "protocol_id": "bad",
        "schema_version": "1.0",
        "steps": [{"op": "aspirate", "source": "reservoir", "volume_ul": 50}],
    }
    result = check_plan(no_tip, check_motion=False)
    assert not result.ok
    assert any("tip" in reason for reason in result.reasons)

    over = reference_plan()
    over["steps"] = [dict(step) for step in over["steps"]]
    # The first aspirate is 200 µL. Dispense 900 µL of that into A1.
    for step in over["steps"]:
        if step["op"] == "dispense" and step.get("destination") == "A1":
            step["volume_ul"] = 900
            break
    result = check_plan(over, check_motion=False)
    assert not result.ok
    assert any("exceeds" in reason or "volume" in reason for reason in result.reasons)

    holding = {
        "protocol_id": "bad",
        "schema_version": "1.0",
        "steps": [
            {"op": "pick_tip", "tip_id": "T1"},
            {"op": "aspirate", "source": "reservoir", "volume_ul": 100},
            {"op": "drop_tip"},
        ],
    }
    result = check_plan(holding, check_motion=False)
    assert not result.ok
    assert any("liquid" in reason or "drop_tip" in reason for reason in result.reasons)


def test_retries_send_the_reasons_back():
    bad = reference_plan()
    bad["steps"][2]["volume_ul"] = 1500
    provider = ScriptedProvider([bad, reference_plan()])
    attempt = plan_with_retries(
        load_protocol_text(),
        provider,
        lambda plan: check_plan(plan, check_motion=False),
        max_retries=3,
    )
    assert attempt.ok
    assert attempt.attempts == 2
    assert attempt.live is False
    assert any("scripted" in line and "offline" in line for line in attempt.log)
    assert any("1500" in prompt or "1000" in prompt for prompt in provider.prompts[1:])
    assert "PASS" in attempt.log[-1]


def test_retries_stop_at_the_max():
    bad = reference_plan()
    bad["steps"][2]["volume_ul"] = 1500
    provider = ScriptedProvider([bad, bad, bad])
    attempt = plan_with_retries(
        load_protocol_text(),
        provider,
        lambda plan: check_plan(plan, check_motion=False),
        max_retries=2,
    )
    assert not attempt.ok
    assert attempt.plan is None
    assert attempt.attempts == 2
    assert len(attempt.rejected) == 2


def test_planner_and_stub_do_not_read_body_poses():
    assert "body_pos" not in inspect.getsource(StubVLM)
    assert "body_pos" not in inspect.getsource(perceive)
    assert "body_pos" not in inspect.getsource(plan_with_retries)
    assert "body_pos" in inspect.getsource(perception_error_m)


def test_missing_key_selects_the_stub(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("RFE_VLM_PROVIDER", "gemini")
    chosen = select_vlm()
    assert isinstance(chosen, StubVLM)
    assert chosen.live is False


def test_gemini_vision_request_keeps_the_key_out_of_the_body():
    from rfe_pipette.vlm import GeminiVLM

    url, body = GeminiVLM(api_key="gemini-secret", model="gemini-2.0-flash").request(b"png")
    encoded = str(body)
    assert "gemini-secret" not in url
    assert "gemini-secret" not in encoded
    assert body["generationConfig"]["temperature"] == 0


def test_ollama_openai_base_url_omits_the_key(monkeypatch):
    from rfe_pipette.providers import OllamaProvider

    monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.example/v1")
    url, body = OllamaProvider(api_key="ollama-secret", model="deepseek-v3.1:671b").openai_request("protocol")
    assert url == "https://ollama.example/v1/chat/completions"
    assert body["temperature"] == 0
    assert "ollama-secret" not in url
    assert "ollama-secret" not in str(body)


def test_stub_pose_error_and_a_visible_shift():
    model, data = load_scene()
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    from rfe_pipette.scene import set_tip_visible

    set_tip_visible(model, False)
    set_liquids(model, initial_state()["wells"])
    perception, _image = perceive(model, data, StubVLM())
    errors = perception_error_m(perception, model)
    assert errors["plate"] < 0.008
    assert errors["rack"] < 0.012
    assert errors["reservoir"] < 0.015
    assert perception.wells["A1"] == "empty"
    assert perception.wells["A2"] == "filled"
    assert perception.provider == "stub"
    assert perception.live is False

    plate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
    model.body_pos[plate, 0] += 0.03
    model.body_pos[plate, 1] -= 0.02
    mujoco.mj_forward(model, data)
    shifted, _image = perceive(model, data, StubVLM())
    delta = (
        (shifted.plate.x_m - perception.plate.x_m) ** 2
        + (shifted.plate.y_m - perception.plate.y_m) ** 2
    ) ** 0.5
    assert delta > 0.025
    after = perception_error_m(shifted, model)
    assert after["plate"] < 0.008


def test_checker_rejects_an_unreachable_plate_and_a_collision(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    model, data = load_scene()
    mujoco.mj_forward(model, data)
    plan = reference_plan()
    passed = check_plan(plan, model, data)
    assert passed.ok, passed.reasons

    plate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
    saved = model.body_pos[plate].copy()
    model.body_pos[plate, 0] = 0.55
    mujoco.mj_forward(model, data)
    far = check_plan(plan, model, data)
    assert not far.ok
    assert any(reason.startswith("force:") or reason.startswith("reach:") for reason in far.reasons)
    model.body_pos[plate] = saved

    reservoir = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "reservoir")
    saved_reservoir = model.body_pos[reservoir].copy()
    model.body_pos[reservoir] = saved
    mujoco.mj_forward(model, data)
    blocked = check_plan(plan, model, data)
    assert not blocked.ok
    assert any("collision" in reason for reason in blocked.reasons)
    model.body_pos[reservoir] = saved_reservoir
    mujoco.mj_forward(model, data)


def test_plate_shift_is_detected_and_recovered():
    report, trial = run_shift_recovery(trace_dt=0.1)
    assert report.live_llm is False
    assert report.live_vlm is False
    assert report.planner == "mock"
    assert report.vlm == "stub"
    assert any("mock" in line for line in report.log)
    assert report.detected is True
    assert report.recovery_success, (report.error, report.log, trial.correct_steps if trial else None)
    assert report.collisions == 0
    assert report.peak_force_n < 18.0
    assert report.vlm_error_before_m["plate"] < 0.008
    assert report.vlm_error_after_m["plate"] < 0.008
    assert trial is not None
    assert any(sample["phase"] == "halt" for sample in trial.trace)
    assert any(sample["phase"] == "replan" for sample in trial.trace)


def test_demo_rejection_is_a_real_checker_result():
    result = demo_rejection()
    assert not result.ok
    assert result.reasons


def test_plan_derived_shift_and_fault_steps_match_cached_plan():
    import json
    from pathlib import Path

    from rfe_pipette.brain import SHIFT_BEFORE_STEP, shift_step_for_plan
    from rfe_pipette.executor import demo_faults_for_plan

    cache_dir = Path(__file__).resolve().parents[1] / "cache"
    cached_files = sorted(cache_dir.glob("*.json"))
    assert cached_files, "expected cached plan in rfe_pipette/cache"
    cached_plan = json.loads(cached_files[0].read_text(encoding="utf-8"))["plan"]

    assert shift_step_for_plan(cached_plan) == SHIFT_BEFORE_STEP == 5
    assert demo_faults_for_plan(cached_plan) == {
        0: "tip_miss",
        2: "dry_aspirate",
        4: "dispense_high",
    }


def test_plan_derived_shift_and_fault_steps_adapt_and_fallback():
    from rfe_pipette.brain import SHIFT_BEFORE_STEP, shift_step_for_plan
    from rfe_pipette.executor import demo_faults_for_plan

    shifted_plan = reference_plan()
    shifted_plan["steps"] = [{"op": "move_to", "target": "T1"}] + list(shifted_plan["steps"])
    assert shift_step_for_plan(shifted_plan) == 6
    assert demo_faults_for_plan(shifted_plan) == {
        1: "tip_miss",
        3: "dry_aspirate",
        5: "dispense_high",
    }

    compact = {
        "steps": [
            {"op": "pick_tip", "tip_id": "T1"},
            {"op": "aspirate", "source": "reservoir", "volume_ul": 200},
            {"op": "dispense", "destination": "A1", "volume_ul": 200},
        ]
    }
    assert shift_step_for_plan(compact) == 3
    assert demo_faults_for_plan(compact) == {
        0: "tip_miss",
        1: "dry_aspirate",
        2: "dispense_high",
    }

    # No dispense to A1 -> falls back to SHIFT_BEFORE_STEP (5).
    no_a1 = {"steps": [{"op": "pick_tip", "tip_id": "T1"}]}
    assert shift_step_for_plan(no_a1) == SHIFT_BEFORE_STEP == 5
    assert demo_faults_for_plan(no_a1) == {0: "tip_miss"}


def test_run_shift_recovery_derives_shift_step_from_accepted_plan():
    longer_plan = reference_plan()
    longer_plan["steps"] = [
        {"op": "pick_tip", "tip_id": "T1"},
        {"op": "move_to", "target": "reservoir"},
        {"op": "move_to", "target": "reservoir"},
    ] + list(longer_plan["steps"][2:])
    report, trial = run_shift_recovery(
        provider=ScriptedProvider([longer_plan]),
        vlm=StubVLM(),
        trace_dt=0.1,
    )
    assert report.detected is True
    assert report.recovery_success is True, (report.error, report.log)
    halt_samples = [s for s in trial.trace if s["phase"] == "halt"]
    assert halt_samples and halt_samples[0]["step_index"] == 6


def test_empty_report_records_live_vlm_flag():
    from types import SimpleNamespace

    from rfe_pipette.brain import PlanAttempt, _empty_report

    attempt = PlanAttempt(ok=False, plan=None, attempts=1, source="mock", live=False)
    assert _empty_report(attempt, StubVLM(), {}, "err").live_vlm is False
    assert _empty_report(attempt, SimpleNamespace(name="gemini", live=True), {}, "err").live_vlm is True
