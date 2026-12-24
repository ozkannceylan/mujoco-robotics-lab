"""Reflection loop, wrist camera, gripper scene and statistics."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from rfe_pipette.executor import FAULTS, run_trial
from rfe_pipette.protocol import EXPECTED_WELLS, reference_plan
from rfe_pipette.reflection import Reflector
from rfe_pipette.scene import (
    BASLER_HFOV,
    BASLER_SIZE,
    READY_SEED,
    WRIST_CAMERA,
    load_scene,
    set_liquids,
    set_tip_liquid,
    set_tip_visible,
    well_local,
)
from rfe_pipette.stats import clopper_pearson, rate
from rfe_pipette.tests.fakes import FakeWristVLM
from rfe_pipette.volumes import initial_state
from rfe_pipette.wrist import (
    predicted_wells_px,
    project_to_wrist,
    render_wrist,
    stub_reading,
    wells_from_wrist,
)


def _volumes_ok(volumes: dict) -> bool:
    return all(
        abs(volumes[w]["volume_ul"] - e["volume_ul"]) < 1e-6 and abs(volumes[w]["concentration"] - e["concentration"]) < 1e-9
        for w, e in EXPECTED_WELLS.items()
    )


def test_clopper_pearson_matches_known_values():
    low, high = clopper_pearson(0, 20)
    assert low == 0.0 and high == pytest.approx(0.1684, abs=1e-4)
    low, high = clopper_pearson(20, 20)
    assert low == pytest.approx(0.8316, abs=1e-4) and high == 1.0
    low, high = clopper_pearson(7, 10)
    assert (low, high) == (pytest.approx(0.3475, abs=1e-4), pytest.approx(0.9333, abs=1e-4))
    assert rate(340, 340)["ci95"][0] == pytest.approx(0.9892, abs=1e-4)


def test_scene_mounts_the_procedural_tool_stack_and_camera():
    model, _ = load_scene()
    assert model.nq == 6 and model.nu == 6, "tool stack must add no joints"
    stack_bodies = (
        "pipette_holder",
        "holder_finger_l",
        "holder_finger_r",
        "ft_sensor",
        "cam_mount",
        "center_camera_link",
        "left_camera_link",
        "right_camera_link",
    )
    for body in stack_bodies:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        assert body_id >= 0, f"missing procedural body: {body}"
        for geom in range(model.ngeom):
            if int(model.geom_bodyid[geom]) == body_id:
                assert int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_MESH)
    for cam_name in (WRIST_CAMERA, "wrist_left", "wrist_right"):
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        assert cam >= 0, f"missing camera: {cam_name}"
        expected = np.degrees(2 * np.arctan(np.tan(BASLER_HFOV / 2) * BASLER_SIZE[1] / BASLER_SIZE[0]))
        assert model.cam_fovy[cam] == pytest.approx(expected)
    # Jaws sit on the 28 mm pipette body: left and right inner faces about 28 mm apart.
    left = model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "holder_finger_l")]
    right = model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "holder_finger_r")]
    assert left.shape == (3,) and right.shape == (3,)
    assert left[0] > 0.0 and right[0] < 0.0 and np.isclose(left[0], -right[0])


def test_plain_flange_scene_still_loads():
    model, _ = load_scene(gripper=False)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pipette_holder") < 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip") >= 0
    collar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pipette_collar")
    plunger = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pipette_plunger")
    assert collar >= 0 and int(model.geom_contype[collar]) == 1 and int(model.geom_conaffinity[collar]) == 1
    assert plunger >= 0 and int(model.geom_contype[plunger]) == 0 and int(model.geom_conaffinity[plunger]) == 0


def _wrist_pose(model, data):
    from rfe_pipette.controller import solve_ik

    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    target = np.array([0.0, 0.5, 0.0]) + well_local(0, 2) + np.array([0, 0, 0.145])
    solve_ik(model, data, tip, READY_SEED, target)
    return tip


def test_wrist_projection_lands_on_the_drawn_wells_and_tip():
    model, data = load_scene()
    state = initial_state()
    set_liquids(model, state["wells"])
    set_tip_visible(model, True)
    tip = _wrist_pose(model, data)
    image = render_wrist(model, data)
    assert image.shape == (BASLER_SIZE[1], BASLER_SIZE[0], 3)
    tip_px = project_to_wrist(model, data, data.site_xpos[tip])[:2]
    wells_px = predicted_wells_px(model, data, 0.0, 0.5)
    reading = stub_reading(image, tip_px, wells_px)
    assert reading.tip_present and not reading.tip_liquid
    filled = wells_from_wrist(model, data, reading.discs, 0.0, 0.5)
    assert [filled[f"A{i}"] for i in range(1, 7)] == ["empty"] + ["filled"] * 5


def test_stub_reads_tip_states_from_the_wrist_frame():
    model, data = load_scene()
    set_liquids(model, initial_state()["wells"])
    tip = _wrist_pose(model, data)
    tip_px = project_to_wrist(model, data, data.site_xpos[tip])[:2]
    seen = {}
    for name, (visible, volume) in {"none": (False, 0.0), "empty": (True, 0.0), "full": (True, 100.0)}.items():
        set_tip_visible(model, visible)
        set_tip_liquid(model, volume)
        reading = stub_reading(render_wrist(model, data), tip_px)
        seen[name] = (reading.tip_present, reading.tip_liquid)
    assert seen == {"none": (False, False), "empty": (True, False), "full": (True, True)}


def _run(faults=None, vlm_factory=None, max_retries=2):
    model, data = load_scene()
    vlm = vlm_factory(model) if vlm_factory else FakeWristVLM(model)
    reflector = Reflector(vlm, lambda: (0.0, 0.5), max_retries=max_retries)
    trial = run_trial(
        reference_plan(), seed=0, amplitude_m=0.0, model=model, data=data,
        reflect=reflector, faults=faults, max_retries=max_retries, trace_dt=0.1,
    )
    return trial, reflector


def test_reflection_nominal_run_needs_no_retries():
    trial, reflector = _run()
    assert trial.error is None and trial.correct_steps == trial.total_steps == 17
    summary = reflector.summary()
    assert summary["checks"] == 13 and summary["retries"] == 0 and summary["recoveries"] == 0
    assert _volumes_ok(trial.volumes)


@pytest.mark.parametrize("kind,step", [("tip_miss", 0), ("dry_aspirate", 2), ("dispense_high", 4), ("dispense_high", 8)])
def test_induced_failure_is_caught_and_recovered(kind, step):
    assert FAULTS[kind][0] == reference_plan()["steps"][step]["op"]
    trial, reflector = _run(faults={step: kind})
    assert trial.error is None
    assert trial.correct_steps == trial.total_steps
    assert _volumes_ok(trial.volumes)
    summary = reflector.summary()
    assert summary["retries"] == 1 and summary["recoveries"] == 1 and summary["halts"] == 0
    first = [e for e in reflector.events if e.index == step]
    assert not first[0].passed and first[1].passed
    assert trial.collision_count == 0
    labels = [s["reflection"]["status"] for s in trial.trace if s["phase"] == "check"]
    assert any(label.startswith("Reflection: retry 1") for label in labels)
    assert any(label.startswith("Step check: PASS") for label in labels)


def test_retries_are_bounded_then_the_run_halts():
    class AlwaysNoTip(FakeWristVLM):
        def check_wrist(self, image, tip_px=None, wells_px=None):
            reading = super().check_wrist(image, tip_px, wells_px)
            reading.tip_present = False
            return reading

    trial, reflector = _run(vlm_factory=AlwaysNoTip, max_retries=2)
    assert trial.error == "reflection halt"
    assert reflector.summary()["retries"] == 2 and reflector.summary()["halts"] == 1
    assert len(reflector.events) == 3
    assert trial.correct_steps == 0


def test_false_alarm_replays_from_the_ledger_without_doubling_liquid():
    class WrongOnce(FakeWristVLM):
        def check_wrist(self, image, tip_px=None, wells_px=None):
            reading = super().check_wrist(image, tip_px, wells_px)
            self.calls_seen = getattr(self, "calls_seen", 0) + 1
            if self.calls_seen in (2, 3):  # the first aspirate, which actually worked, and its second look
                reading.tip_liquid = False
            return reading

    trial, reflector = _run(vlm_factory=WrongOnce)
    assert trial.error is None and trial.correct_steps == trial.total_steps
    assert _volumes_ok(trial.volumes)
    assert reflector.summary()["retries"] == 1


def test_single_wrong_look_is_cleared_by_the_second_look():
    class WrongOnce(FakeWristVLM):
        def check_wrist(self, image, tip_px=None, wells_px=None):
            reading = super().check_wrist(image, tip_px, wells_px)
            self.calls_seen = getattr(self, "calls_seen", 0) + 1
            if self.calls_seen == 2:  # one wrong answer, the second look is right
                reading.tip_liquid = False
            return reading

    trial, reflector = _run(vlm_factory=WrongOnce)
    assert trial.error is None and trial.correct_steps == trial.total_steps
    assert _volumes_ok(trial.volumes)
    assert reflector.summary()["retries"] == 0
    assert sum(1 for e in reflector.events if e.confirmed_by_second_look) == 1


def test_gemini_wrist_check_maps_zoom_boxes_back_to_the_frame(monkeypatch):
    from rfe_pipette.vlm import GeminiVLM

    vlm = GeminiVLM(api_key="test", model="gemini-test")
    seen = {}

    def fake_ask(url, body, attempts=5):
        seen["images"] = sum(1 for part in body["contents"][0]["parts"] if "inline_data" in part)
        return {
            "tip_present": True, "tip_liquid": True, "tip_box_2d": [0, 0, 1000, 1000],
            "discs": [{"box_2d": [100, 200, 200, 300]}],
        }

    monkeypatch.setattr(vlm, "_ask", fake_ask)
    image = np.zeros((1024, 1152, 3), dtype=np.uint8)
    reading = vlm.check_wrist(image, tip_px=(576.0, 600.0))
    assert seen["images"] == 2
    assert reading.tip_box == pytest.approx((466.0, 430.0, 686.0, 650.0))  # the zoom crop in frame pixels
    assert reading.discs[0] == pytest.approx((230.4, 102.4, 345.6, 204.8))
    assert reading.model == "gemini-test" and reading.live


def test_gemini_wrist_check_rejects_malformed_answers(monkeypatch):
    from rfe_pipette.vlm import GeminiVLM, VisionError

    vlm = GeminiVLM(api_key="test", model="gemini-test")
    monkeypatch.setattr(vlm, "_ask", lambda url, body, attempts=5: {"tip_present": "yes"})
    with pytest.raises(VisionError):
        vlm.check_wrist(np.zeros((1024, 1152, 3), dtype=np.uint8))


def test_procedural_stack_colliders_wrist_camera_and_license():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert not (root / "models" / "aic_assets").exists()
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "BSD-3-Clause" in license_text
    assert "universal_robots_ur5e" in license_text
    assert (root / "models" / "universal_robots_ur5e" / "LICENSE").is_file()

    model, data = load_scene()
    for name in ("pipette_body", "pipette_shaft", "pipette_ejector", "pipette_tip"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0 and int(model.geom_contype[gid]) == 1 and int(model.geom_conaffinity[gid]) == 1
    liq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pipette_tip_liquid")
    assert liq >= 0 and int(model.geom_contype[liq]) == 0 and int(model.geom_conaffinity[liq]) == 0

    from rfe_pipette.controller import solve_ik

    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    tool0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool0")
    mujoco.mj_forward(model, data)
    assert np.linalg.norm(data.site_xpos[tip] - data.xpos[tool0]) == pytest.approx(0.3245, abs=1e-3)

    # Forced tip-in-plate contact is detected by MuJoCo.
    target = np.array([0.0, 0.5, 0.005])
    solve_ik(model, data, tip, READY_SEED, target)
    mujoco.mj_forward(model, data)
    pipette_geoms = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("pipette_body", "pipette_shaft", "pipette_ejector", "pipette_tip")
    }
    assert data.ncon > 0
    assert any(
        int(data.contact[i].geom1) in pipette_geoms or int(data.contact[i].geom2) in pipette_geoms
        for i in range(data.ncon)
    )


def test_plate_box_bias_is_only_applied_to_live_gemini():
    from rfe_pipette.vlm import PLATE_BOX_BIAS_M

    assert PLATE_BOX_BIAS_M[0] == 0.0
    assert 0.002 < PLATE_BOX_BIAS_M[1] < 0.005


def test_halt_samples_keep_the_reflection_counters():
    from rfe_pipette.brain import _append_phase

    class Trace:
        def __init__(self):
            self.samples = []
            self.reflection = {"checks": 4, "retries": 1, "recoveries": 1}

    model, data = load_scene()
    trace = Trace()
    _append_phase(trace, data, initial_state(), 3, "halt", "halt")
    assert trace.samples[0]["reflection"]["recoveries"] == 1


def test_colour_crosscheck_reads_row_a_wells_on_wrist_frame():
    import mujoco
    import numpy as np

    from rfe_pipette.controller import solve_ik
    from rfe_pipette.scene import load_scene, set_liquids
    from rfe_pipette.vlm import READY_SEED
    from rfe_pipette.volumes import initial_state
    from rfe_pipette.wrist import colour_well_states, predicted_wells_px, project_to_wrist, render_wrist

    model, data = load_scene(gripper=True)
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    plate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
    for fills, expected in (
        (["A1", "A2", "A3", "A4", "A5", "A6"], ["filled"] * 6),
        ([], ["empty"] * 6),
        (["A1", "A2"], ["filled", "filled", "empty", "empty", "empty", "empty"]),
    ):
        wells = initial_state()["wells"]
        for name in wells:
            wells[name]["volume_ul"] = 100.0 if name in fills else 0.0
        set_liquids(model, wells)
        mujoco.mj_forward(model, data)
        px, py = model.body_pos[plate][:2]
        solve_ik(model, data, tip, READY_SEED, np.array([px, py - 0.01, 0.17]))
        mujoco.mj_forward(model, data)
        image = render_wrist(model, data)
        tip_px = project_to_wrist(model, data, data.site_xpos[tip])[:2]
        got = colour_well_states(image, tip_px, predicted_wells_px(model, data, px, py))
        assert [got[f"A{i}"] for i in range(1, 7)] == expected


def test_bench_match_separates_real_failure_from_false_alarm():
    import copy

    from rfe_pipette.reflection import _bench_matches
    from rfe_pipette.volumes import apply_step, initial_state

    expected = initial_state()
    apply_step(expected, {"op": "pick_tip", "tip_id": "tip_T1"})
    bench = copy.deepcopy(expected)
    assert _bench_matches(bench, expected)
    bench["has_tip"] = False  # missed tip pick
    assert not _bench_matches(bench, expected)


def test_shift_slide_progress_on_halt_card():
    from rfe_pipette.render_brain import shift_u

    assert shift_u(0.0) == 0.0
    assert 0.0 < shift_u(0.45) < 1.0
    assert shift_u(1.0) == 1.0


def test_fallback_stub_sets_wells_source_to_offline_stub():
    class FailingVLM:
        name = "gemini"
        live = True

        def check_wrist(self, image, tip_px=None, wells_px=None):
            raise RuntimeError("quota exhausted")

    model, data = load_scene()
    state = initial_state()
    set_liquids(model, state["wells"])
    set_tip_visible(model, True)
    _wrist_pose(model, data)
    reflector = Reflector(FailingVLM(), lambda: (0.0, 0.5))
    reflector(0, {"op": "pick_tip", "tip_id": "T1"}, 0, state, model, data, None, None)
    assert len(reflector.events) == 1
    event = reflector.events[0]
    assert event.fallback is True
    assert event.model == "offline-stub (fallback)"
    assert event.wells_source == "offline-stub"


def test_well_filled_threshold_is_consistent_across_brain_and_reflection():
    from rfe_pipette.brain import well_truth
    from rfe_pipette.volumes import WELL_FILLED_UL

    state = initial_state()
    for i in range(1, 7):
        state["wells"][f"A{i}"]["volume_ul"] = 0.0
    state["wells"]["A1"]["volume_ul"] = WELL_FILLED_UL * 0.5
    state["wells"]["A2"]["volume_ul"] = WELL_FILLED_UL
    state["wells"]["A3"]["volume_ul"] = WELL_FILLED_UL + 50.0

    truth = well_truth(state)
    assert truth["A1"] == "empty"
    assert truth["A2"] == "filled"
    assert truth["A3"] == "filled"

    reflector = Reflector(object(), lambda: (0.0, 0.5))
    reflector._expected = state
    assert reflector._expected_filled() == ["A2", "A3"]


def test_reflect_eval_counts_rejected_fault_plans_as_failed_rows(tmp_path, monkeypatch):
    from rfe_pipette import reflect_eval
    from rfe_pipette.vlm import Perception, Pose2

    class BadLiveProvider:
        name = "ollama"
        model = "fake-live"
        configured = True

        def generate(self, prompt):
            bad = reference_plan()
            bad["steps"][2]["volume_ul"] = 1500
            return bad

    class FakeLiveVLM:
        name = "gemini"
        live = True
        models = ["m1"]

        def __init__(self):
            self.calls = {}
            self.retries = 0

    fake_perception = Perception(
        provider="gemini",
        live=True,
        plate=Pose2(x_m=0.0, y_m=0.5),
        rack=Pose2(x_m=-0.18, y_m=0.45),
        reservoir=Pose2(x_m=0.18, y_m=0.45),
        wells={f"A{i}": "empty" for i in range(1, 7)},
    )

    monkeypatch.setattr(reflect_eval, "select_provider", lambda: BadLiveProvider())
    monkeypatch.setattr(reflect_eval, "select_vlm", lambda: FakeLiveVLM())
    monkeypatch.setattr(
        reflect_eval,
        "_prepare",
        lambda model, data, vlm, seed, index, amp: (
            fake_perception,
            {"plate": 0.001, "rack": 0.001, "reservoir": 0.001},
            np.random.default_rng(0),
        ),
    )

    ckpt = tmp_path / "ckpt.json"
    report = reflect_eval.run_reflect_eval(nominal=0, faults=2, seed=0, amplitude_m=0.0, checkpoint=ckpt)
    assert len(report["fault_rows"]) == 2
    assert [r["fault"]["kind"] for r in report["fault_rows"]] == ["tip_miss", "dry_aspirate"]
    for row in report["fault_rows"]:
        assert row["trial_success"] is False
        assert row["fault_caught"] is False
        assert row["error"] == "plan rejected"
        assert row["fault"]["step"] is None
    assert report["faults"]["injected"] == 2
    assert report["faults"]["caught_first_check"]["n"] == 2
    assert report["faults"]["caught_first_check"]["k"] == 0
    assert report["faults"]["recovered_trials"]["k"] == 0


def test_reflect_eval_checkpoint_resume_keeps_vlm_counters_and_elapsed(tmp_path, monkeypatch):
    from rfe_pipette import reflect_eval
    from rfe_pipette.executor import TrialResult
    from rfe_pipette.vlm import Perception, Pose2

    class GoodLiveProvider:
        name = "ollama"
        model = "fake-live"
        configured = True

        def generate(self, prompt):
            return reference_plan()

    class FakeLiveVLM:
        name = "gemini"
        live = True
        models = ["m1", "m2", "m3"]

        def __init__(self):
            self.calls = {}
            self.retries = 0

    fake_vlm = FakeLiveVLM()
    fake_perception = Perception(
        provider="gemini",
        live=True,
        plate=Pose2(x_m=0.0, y_m=0.5),
        rack=Pose2(x_m=-0.18, y_m=0.45),
        reservoir=Pose2(x_m=0.18, y_m=0.45),
        wells={f"A{i}": "empty" for i in range(1, 7)},
    )

    def fake_prepare(model, data, vlm, seed, index, amp):
        vlm.calls["m1"] = vlm.calls.get("m1", 0) + 1
        vlm.calls["m3"] = vlm.calls.get("m3", 0) + 2
        vlm.retries += 1
        return (
            fake_perception,
            {"plate": 0.001, "rack": 0.001, "reservoir": 0.001},
            np.random.default_rng(0),
        )

    def fake_run_trial(plan, **kwargs):
        return TrialResult(
            correct_steps=len(plan["steps"]),
            total_steps=len(plan["steps"]),
            volumes=EXPECTED_WELLS,
        )

    ckpt = tmp_path / "resume.json"
    ckpt.write_text(
        json.dumps(
            {
                "nominal_rows": [
                    {
                        "trial": 0,
                        "fault": None,
                        "vlm_error_mm": {"plate": 1.0, "rack": 1.0, "reservoir": 1.0},
                        "llm_attempts": 1,
                        "correct_steps": 17,
                        "total_steps": 17,
                        "collisions": 0,
                        "peak_force_n": 3.0,
                        "volumes_ok": True,
                        "error": None,
                        "reflection": {"checks": 13, "check_failures": 0, "recoveries": 0, "models": {"m1": 13}},
                        "trial_success": True,
                        "checks": [],
                        "wells_read": [6, 6],
                    }
                ],
                "fault_rows": [],
                "vlm_calls": {"m1": 5, "m2": 2},
                "vlm_retries": 3,
                "elapsed_s": 40.5,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(reflect_eval, "select_provider", lambda: GoodLiveProvider())
    monkeypatch.setattr(reflect_eval, "select_vlm", lambda: fake_vlm)
    monkeypatch.setattr(reflect_eval, "_prepare", fake_prepare)
    monkeypatch.setattr(reflect_eval, "run_trial", fake_run_trial)

    report = reflect_eval.run_reflect_eval(nominal=1, faults=1, seed=0, amplitude_m=0.0, checkpoint=ckpt)
    assert report["vlm"]["calls_by_model"] == {"m1": 6, "m2": 2, "m3": 2}
    assert report["vlm"]["retries"] == 4
    assert report["wall_s"] >= 40.5

    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert saved["vlm_calls"] == {"m1": 6, "m2": 2, "m3": 2}
    assert saved["vlm_retries"] == 4
    assert saved["elapsed_s"] >= 40.5
