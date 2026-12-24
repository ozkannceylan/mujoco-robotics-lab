"""Live-run plumbing: readable rejections, overlay text, VLM parsing, boxes on the view."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from PIL import Image

from rfe_pipette import vlm as vlm_module
from rfe_pipette.brain import _is_live, demo_rejection, well_accuracy, well_truth
from rfe_pipette.checker import check_plan
from rfe_pipette.protocol import reference_plan
from rfe_pipette.providers import GeminiProvider, OllamaProvider, select_provider
from rfe_pipette.render_brain import (
    _camera_view,
    _draw_boxes_on_view,
    _overhead_rays,
    _readable_reason,
    _view_frame,
    overlay_model_lines,
    plate_error_lines,
)
from rfe_pipette.render_video import _free_camera
from rfe_pipette.scene import NOMINAL_BODY_POS, load_scene, set_liquids, well_local
from rfe_pipette.vlm import (
    GeminiVLM,
    StubVLM,
    VisionError,
    _parse_json_object,
    _pixels_from_gemini,
    _wells_from_discs,
    perceive,
    project_point,
)
from rfe_pipette.volumes import initial_state


def _report(**kw):
    base = dict(
        live_llm=False,
        live_vlm=False,
        planner="mock",
        llm_model="",
        vlm_model="",
        vlm_models_used=[],
        vlm_error_before_m={"plate": 0.0041},
        vlm_error_after_m={"plate": 0.0123},
        shift_m=0.0367,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_volume_rejection_reads_like_a_sentence_not_a_schema_error():
    result = demo_rejection()
    assert not result.ok
    assert result.reasons == ["schema: step 3 aspirate: volume 1500 µL > tip max 1000 µL"]
    assert _readable_reason(result) == "step 3 aspirate: volume 1500 µL > tip max 1000 µL"
    assert "Input should be" not in " ".join(result.reasons)


def test_other_schema_errors_name_their_step():
    plan = reference_plan()
    plan["steps"][1] = {"op": "pick_tip", "tip_id": "T99"}
    result = check_plan(plan, check_motion=False)
    assert not result.ok
    assert result.reasons[0].startswith("schema: step 2 pick_tip: ")


def test_overlay_says_live_only_for_a_live_model():
    live = overlay_model_lines(
        _report(
            live_llm=True,
            live_vlm=True,
            llm_model="deepseek-v4-pro:cloud",
            vlm_model="gemini-3-flash-preview",
            vlm_models_used=["gemini-3-flash-preview"],
        )
    )
    assert live[0] == "LLM: deepseek-v4-pro:cloud (live)"
    assert live[1].startswith("VLM: Gemini (live)")
    assert "gemini-3-flash-preview" in live[2]
    off = overlay_model_lines(_report())
    assert "live" not in " ".join(off).replace("fallback", "")
    assert off == ["LLM: mock (offline fallback)", "VLM: stub (offline fallback)"]


def test_plate_error_overlay_changes_after_the_shift():
    report = _report()
    before = plate_error_lines(report, "run", False)
    after = plate_error_lines(report, "run", True)
    assert before == ["VLM plate error 4.1 mm"]
    assert after[0] == "VLM plate error 12.3 mm (after shift)"
    assert after[1] == "VLM saw the plate move 3.7 cm"
    assert plate_error_lines(report, "halt", False) == after


def test_ollama_on_localhost_needs_no_key_and_sends_none(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    provider = OllamaProvider(model="deepseek-v4-pro:cloud")
    assert provider.configured and provider.is_local and _is_live(provider)
    captured = {}

    def fake_post(url, body, headers):
        captured.update(url=url, headers=headers)
        return {"choices": [{"message": {"content": '{"protocol_id":"x","schema_version":"1.0","steps":[{"op":"drop_tip"}]}'}}]}

    monkeypatch.setattr("rfe_pipette.providers._post_json", fake_post)
    provider.generate("protocol")
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in captured["headers"]
    assert isinstance(select_provider(), OllamaProvider)


def test_remote_ollama_without_a_key_is_not_live(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.com/v1")
    provider = OllamaProvider()
    assert not provider.configured and not _is_live(provider)


def test_gemini_plan_ignores_thought_parts(monkeypatch):
    plan_json = '{"protocol_id":"x","schema_version":"1.0","steps":[{"op":"drop_tip"}]}'

    def fake_post(url, body, headers):
        parts = [{"text": "thinking...", "thought": True}, {"text": plan_json}]
        return {"candidates": [{"content": {"parts": parts}}]}

    monkeypatch.setattr("rfe_pipette.providers._post_json", fake_post)
    assert GeminiProvider(api_key="k").generate("p")["protocol_id"] == "x"


def test_gemini_boxes_are_read_as_normalised_0_to_1000():
    parsed = {
        "plate": {"box_2d": [200, 400, 400, 600]},
        "rack": {"box_2d": [600, 100, 700, 300]},
        "reservoir": {"box_2d": [500, 700, 700, 900]},
    }
    pixels = _pixels_from_gemini(parsed, 640, 480)
    assert pixels["plate_px"] == (320.0, 144.0)
    assert pixels["plate_box"] == (256.0, 96.0, 384.0, 192.0)
    with pytest.raises(RuntimeError):
        _pixels_from_gemini({**parsed, "plate": {"box_2d": [1200, 0, 1300, 10]}}, 640, 480)


def test_json_with_fences_and_trailing_text_still_parses():
    assert _parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_json_object('{"a": 1}\n{"b": 2}') == {"a": 1}
    with pytest.raises(ValueError):
        _parse_json_object("no json here")


def test_vlm_moves_to_the_next_model_when_a_daily_quota_is_spent(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="first,second")
    seen = []

    def fake_post(url, body, headers):
        seen.append(url.split("models/")[1].split(":")[0])
        if seen[-1] == "first":
            raise VisionError("vision HTTP 429", day_quota=True)
        return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert seen == ["first", "second"]
    assert vlm.last_model == "second" and vlm.calls == {"second": 1}
    assert vlm.retries == 1


def test_vlm_gives_up_when_every_model_is_out_of_quota(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="only")

    def fake_post(url, body, headers):
        raise VisionError("vision HTTP 429", day_quota=True)

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    with pytest.raises(VisionError):
        vlm._ask("ignored", {})


def test_request_never_carries_the_key():
    vlm = GeminiVLM(api_key="secret-key", model="gemini-3-flash-preview")
    url, body = vlm.request(b"png")
    assert "secret-key" not in url and "secret-key" not in str(body)
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "minimal"


def test_wells_from_discs_matches_discs_to_row_a():
    model, data = load_scene()
    mujoco.mj_forward(model, data)
    plate = NOMINAL_BODY_POS["plate"]
    camera = vlm_module._closeup_camera(plate[0], plate[1])
    head, forward, up, right = (np.zeros(3) for _ in range(4))
    mujoco.mjv_cameraFrame(head, forward, up, right, data, camera)
    fovy = np.deg2rad(float(model.vis.global_.fovy))
    discs = []
    for index in (1, 2, 3):  # A2, A3, A4
        point = np.array([plate[0], plate[1], 0.0]) + well_local(0, index) + np.array([0, 0, -0.01])
        discs.append(project_point(point, head, forward, up, right, fovy, 640, 480))
    state = _wells_from_discs(discs, plate[0], plate[1], model, data)
    assert [state[f"A{i}"] for i in range(1, 7)] == ["empty", "filled", "filled", "filled", "empty", "empty"]
    assert _wells_from_discs([], plate[0], plate[1], model, data)["A1"] == "empty"


def test_well_accuracy_counts_matches():
    truth = well_truth(initial_state())
    assert truth["A1"] == "empty" and truth["A2"] == "filled"
    perceived = dict(truth)
    perceived["A5"] = "empty"
    assert well_accuracy(perceived, truth) == (5, 6)


def test_vlm_boxes_land_on_the_objects_in_the_video_view():
    """The projected box centre sits within 12 px of the projected true object centre."""
    model, data = load_scene()
    mujoco.mj_forward(model, data)
    set_liquids(model, initial_state()["wells"])
    mujoco.mj_forward(model, data)
    perception, image = perceive(model, data, StubVLM())
    camera = _free_camera([0.00, 0.42, 0.16], 0.82, 198, -34)
    width, height = 896, 720
    view = _view_frame(model, data, camera, width, height)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    _draw_boxes_on_view(canvas, perception, view, vlm_module_font())
    assert np.asarray(canvas).sum() > 0  # something was drawn
    head, forward, up, right, fovy, _w, _h = view
    rays = _overhead_rays()
    for box in perception.boxes:
        corners = [
            project_point(c, head, forward, up, right, fovy, width, height)
            for c in __import__("rfe_pipette.render_brain", fromlist=["x"])._box_world_corners(box, box.name, rays)
        ]
        centre = np.mean(corners, axis=0)
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, box.name)
        truth = project_point(
            data.xpos[body] + np.array([0, 0, 0.007]), head, forward, up, right, fovy, width, height
        )
        assert np.hypot(*(centre - np.array(truth))) < 12.0, box.name


def vlm_module_font():
    from rfe_pipette.render_video import _font

    return _font(14)


def test_camera_view_draws_the_old_plate_pose_in_grey_and_the_new_one_in_colour():
    model, data = load_scene()
    mujoco.mj_forward(model, data)
    perception, image = perceive(model, data, StubVLM())
    shifted = perception.model_copy(deep=True)
    for box in shifted.boxes:
        if box.name == "plate":
            box.u0 += 40
            box.u1 += 40
    view = _camera_view(image, shifted, perception, 896, 720, vlm_module_font())
    pixels = np.asarray(view)
    assert view.size == (896, 720)
    green = np.all(pixels == (40, 170, 90), axis=-1).sum()
    grey = np.all(pixels == (150, 150, 150), axis=-1).sum()
    assert green > 200 and grey > 50


def test_structural_errors_are_readable_too():
    missing = {"protocol_id": "x", "schema_version": "1.0", "steps": [{"op": "aspirate", "source": "reservoir"}]}
    assert check_plan(missing, check_motion=False).reasons == [
        "schema: step 1 aspirate: volume_ul: required field is missing"
    ]
    extra = {"protocol_id": "x", "schema_version": "1.0", "steps": [{"op": "drop_tip"}], "note": 1}
    assert check_plan(extra, check_motion=False).reasons == ["schema: note: unexpected field not allowed"]
    empty = {"protocol_id": "x", "schema_version": "1.0", "steps": []}
    assert check_plan(empty, check_motion=False).reasons == ["schema: steps: must have at least one entry"]


def test_gzip_quota_error_is_recognised_as_a_daily_cap():
    import gzip
    import io
    import urllib.error

    payload = gzip.compress(b'{"error":{"code":429,"details":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}')

    def fake_urlopen(request, timeout=45):
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {"Content-Encoding": "gzip"}, io.BytesIO(payload))

    original = vlm_module.urllib.request.urlopen
    vlm_module.urllib.request.urlopen = fake_urlopen
    try:
        with pytest.raises(VisionError) as caught:
            vlm_module._post_json("https://example.invalid", {}, {})
        assert caught.value.day_quota
    finally:
        vlm_module.urllib.request.urlopen = original


def test_box_formats_from_different_gemini_replies():
    base = {"rack": {"box_2d": [600, 100, 700, 300]}, "reservoir": {"box_2d": [500, 700, 700, 900]}}
    for plate in ({"box_2d": [200, 400, 400, 600]}, [{"box_2d": [200, 400, 400, 600]}], [200, 400, 400, 600],
                  {"box_2d": [[200, 400, 400, 600]]}):
        pixels = _pixels_from_gemini({**base, "plate": plate}, 640, 480)
        assert pixels["plate_box"] == (256.0, 96.0, 384.0, 192.0), plate
    with pytest.raises(ValueError):
        _pixels_from_gemini({**base}, 640, 480)


def test_vlm_uses_low_thinking_for_models_that_reject_minimal(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="newer")
    levels = []

    def fake_post(url, body, headers):
        level = body["generationConfig"]["thinkingConfig"]["thinkingLevel"]
        levels.append(level)
        if level == "minimal":
            raise VisionError("vision HTTP 400")
        return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert levels == ["minimal", "low"]
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert levels[-1] == "low"


def test_vlm_rotates_to_the_next_model_when_one_is_busy(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="busy,fine")
    seen = []

    def fake_post(url, body, headers):
        seen.append(url.split("models/")[1].split(":")[0])
        if seen[-1] == "busy":
            raise VisionError("vision HTTP 503")
        return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    monkeypatch.setattr("time.sleep", lambda _s: (_ for _ in ()).throw(AssertionError("must not wait")))
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert seen == ["busy", "fine"] and vlm.last_model == "fine"


def test_vlm_skips_dead_models_on_503_wraparound(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="m1,m2,m3")
    seen = []
    m2_calls = 0

    def fake_post(url, body, headers):
        nonlocal m2_calls
        model = url.split("models/")[1].split(":")[0]
        seen.append(model)
        if model == "m1":
            raise VisionError("vision HTTP 429", day_quota=True)
        if model == "m2":
            m2_calls += 1
            if m2_calls == 1:
                raise VisionError("vision HTTP 503")
            return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}
        raise VisionError("vision HTTP 503")

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    monkeypatch.setattr("time.sleep", lambda _s: (_ for _ in ()).throw(AssertionError("must not wait")))
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert seen == ["m1", "m2", "m3", "m2"]
    assert vlm.dead == {"m1"}
    assert vlm.last_model == "m2"
    assert vlm.model == "m2"


def test_vlm_returns_to_first_live_model_after_success(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="dead_first,preferred,backup")
    seen = []
    call_no = 0

    def fake_post(url, body, headers):
        nonlocal call_no
        call_no += 1
        model = url.split("models/")[1].split(":")[0]
        seen.append(model)
        if model == "dead_first":
            raise VisionError("vision HTTP 429", day_quota=True)
        if model == "preferred" and call_no == 2:
            raise VisionError("vision HTTP 503")
        return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    monkeypatch.setattr("time.sleep", lambda _s: (_ for _ in ()).throw(AssertionError("must not wait")))
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert seen == ["dead_first", "preferred", "backup"]
    assert vlm.dead == {"dead_first"}
    assert vlm.last_model == "backup"
    assert vlm.model == "preferred"

    # Next call starts back on the first live model ("preferred"), never retrying "dead_first".
    assert vlm._ask("ignored", {}) == {"ok": True}
    assert seen == ["dead_first", "preferred", "backup", "preferred"]
    assert vlm.last_model == "preferred"
    assert vlm.calls == {"backup": 1, "preferred": 1}


def test_vlm_raises_immediately_when_all_models_are_already_dead(monkeypatch):
    vlm = GeminiVLM(api_key="k", model="m1,m2")
    calls = []

    def fake_post(url, body, headers):
        calls.append(url)
        raise VisionError("vision HTTP 429", day_quota=True)

    monkeypatch.setattr(vlm_module, "_post_json", fake_post)
    with pytest.raises(VisionError):
        vlm._ask("ignored", {})
    assert vlm.dead == {"m1", "m2"}
    assert len(calls) == 2

    # Subsequent call fails immediately without hitting _post_json again.
    with pytest.raises(VisionError) as caught:
        vlm._ask("ignored", {})
    assert caught.value.day_quota is True
    assert len(calls) == 2


def test_vlm_dead_closeup_helpers_removed():
    assert not hasattr(vlm_module.VLM, "read_wells")
    assert not hasattr(GeminiVLM, "read_wells")
    assert not hasattr(vlm_module, "_render_closeup")


def test_vlm_solve_ik_failure_is_logged_and_handled(monkeypatch, caplog):
    import logging

    from rfe_pipette.vlm import Perception, Pose2

    model, data = load_scene()
    mujoco.mj_forward(model, data)
    saved_qpos = data.qpos.copy()

    def failing_ik(m, d, tip_id, q0, target, iters=60):
        d.qpos[:] = q0
        return q0.copy(), False

    class NeverCallVLM:
        def check_wrist(self, *args, **kwargs):
            raise AssertionError("check_wrist must not run when IK fails")

    perception = Perception(
        provider="gemini",
        live=True,
        plate=Pose2(x_m=0.0, y_m=0.5),
        rack=Pose2(x_m=-0.18, y_m=0.45),
        reservoir=Pose2(x_m=0.18, y_m=0.45),
        wells={f"A{i}": "empty" for i in range(1, 7)},
    )

    monkeypatch.setattr(vlm_module, "solve_ik", failing_ik)
    with caplog.at_level(logging.WARNING, logger="rfe_pipette.vlm"):
        assert vlm_module._wells_via_wrist(model, data, NeverCallVLM(), perception) is None
    assert np.allclose(data.qpos, saved_qpos)
    assert any("wrist well-read IK" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rfe_pipette.vlm"):
        with pytest.raises(RuntimeError, match="overhead park IK"):
            vlm_module._render_overhead(model, data)
    assert np.allclose(data.qpos, saved_qpos)
    assert any("overhead park IK" in rec.message for rec in caplog.records)
