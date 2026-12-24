"""Demo video of the planner, the checker, the vision step, and the plate shift.

The status line during the motion is the controller phase recorded in the
trace, including the halt and the replan written when the vision step fires.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from rfe_pipette.brain import DEFAULT_SHIFT_XY, demo_rejection, run_shift_recovery
from rfe_pipette.policy import OVERLAY_POLICY
from rfe_pipette.render_video import (
    _apply_snapshot,
    _fit_durations,
    _font,
    _free_camera,
    _segments,
    _snap_for,
)
from rfe_pipette.scene import NOMINAL_BODY_POS, load_scene, set_liquids, set_tip_visible
from rfe_pipette.wrist import render_wrist
from rfe_pipette.vlm import (
    LABWARE_HEIGHT_M,
    _camera_rays,
    _unproject,
    project_point,
)
from rfe_pipette.volumes import initial_state

BOX_COLORS = {"plate": (40, 170, 90), "rack": (230, 150, 20), "reservoir": (30, 110, 220)}
OLD_POSE_COLOR = (150, 150, 150)

_INTRO = (("plan", 3.2), ("reject", 3.6), ("pass", 2.4), ("vlm", 3.6), ("tool", 3.6))

# Induced failures for the demo: a missed tip pick, a dispense held above the well,
# and an aspirate with the tip out of the liquid.
DEMO_FAULTS = {0: "tip_miss", 2: "dry_aspirate", 4: "dispense_high"}
CHECK_PASS_S, CHECK_FAIL_S = 1.3, 2.8
GREEN, RED = (30, 130, 60), (190, 50, 40)


def render_brain_video(
    out_path: Path,
    *,
    seconds: float = 72.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    faults: dict | None = None,
    uncut: bool = False,
    shift: bool = True,
) -> dict:
    """Render the demo. ``uncut`` plays the whole run once at real time with no title cards."""
    if seconds < 20 and not uncut:
        raise ValueError("seconds must be at least 20 so each card is readable")
    width -= width % 2
    height -= height % 2
    chosen_faults = DEMO_FAULTS if faults is None else faults
    report, trial = run_shift_recovery(
        trace_dt=0.05,
        reflect=True,
        faults=chosen_faults,
        shift_xy=DEFAULT_SHIFT_XY if shift else None,
        seed=0,
    )
    if trial is None or not trial.trace:
        raise RuntimeError(report.error or "shift trial produced no trace")

    intro = () if uncut else _INTRO
    summary_s = 0.0 if uncut else 3.6
    intro_s = sum(duration for _name, duration in intro)
    groups = _segments(trial.trace)
    check_s = [
        (CHECK_PASS_S if all(snap["check"]["passed"] for snap in group["snaps"]) else CHECK_FAIL_S)
        if group["phase"] == "check" else 0.0
        for group in groups
    ]
    others = [group for group in groups if group["phase"] != "check"]
    if uncut:
        other_d = [
            max(0.3, float(group["snaps"][-1]["t"]) - float(group["snaps"][0]["t"])) for group in others
        ]
        exec_s = sum(other_d) + sum(check_s)
        seconds = intro_s + exec_s + summary_s
    else:
        exec_s = max(seconds - intro_s - summary_s, 8.0)
        fit_s = max(exec_s - sum(check_s), 6.0)
        other_d = _fit_durations(others, fit_s)
        other_d = _hold_brain_phases(others, other_d, fit_s)
    iterator = iter(other_d)
    durations = [check_s[i] if group["phase"] == "check" else next(iterator) for i, group in enumerate(groups)]
    schedule: list[tuple[float, float, dict]] = []
    cursor = 0.0
    for group, duration in zip(groups, durations):
        schedule.append((cursor, cursor + duration, group))
        cursor += duration

    panel_w = int(width * 0.30)
    sim_w = width - panel_w
    sim_h = height
    model, data = load_scene()
    rejection = demo_rejection()
    labels = [step.label for step in trial.steps]
    _place(model, None)
    renderer = mujoco.Renderer(model, height=sim_h, width=sim_w)
    pip_renderer = mujoco.Renderer(model, height=260, width=400)
    wrist_renderer = mujoco.Renderer(model, height=512, width=576)
    camera = _free_camera([0.00, 0.42, 0.16], 0.82, 198, -34)
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    mujoco.mj_forward(model, data)
    view = _view_frame(model, data, camera, sim_w, sim_h)

    font = _font(max(15, height // 46))
    font_small = _font(max(13, height // 56))
    font_big = _font(max(18, height // 38))
    frames = int(round(seconds * fps))
    cues: list[dict] = []
    seen: set[str] = set()

    import imageio.v2 as imageio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_log_level="error",
    )
    try:
        for frame_index in range(frames):
            video_t = frame_index / fps
            card, snap, local = _frame_state(
                video_t, intro_s, summary_s, seconds, schedule, trial.trace, intro
            )
            shifted = _is_shifted(snap, report.shift_time_s, card)
            if card == "halt":
                # Show the plate sliding from where the plan was locked to where it is now.
                _place(model, tuple(v * shift_u(local) for v in DEFAULT_SHIFT_XY))
            else:
                _place(model, DEFAULT_SHIFT_XY if shifted else None)
            _apply_snapshot(model, data, snap)
            if card == "tool":
                tip_now = data.site_xpos[tip_id].copy()
                tool_cam = _free_camera(tip_now + np.array([0.0, 0.0, 0.17]), 0.62, 150 + 14 * local, -14)
                renderer.update_scene(data, camera=tool_cam)
            else:
                renderer.update_scene(data, camera=camera)
            sim = Image.fromarray(renderer.render())
            perceived = report.perception_after if (shifted and report.perception_after) else report.perception_before
            camera_view = None
            if card == "vlm" and report.image_before is not None:
                camera_view = _camera_view(
                    report.image_before, report.perception_before, None, sim_w, sim_h, font_small
                )
            elif card == "halt":
                _draw_shift_on_view(sim, report, view, font_small, shift_u(local))
            elif card in ("run", "replan", "summary") and perceived is not None:
                _draw_boxes_on_view(sim, perceived, view, font_small)
            canvas = Image.new("RGB", (width, height), (244, 245, 246))
            canvas.paste(camera_view if camera_view is not None else sim, (panel_w, 0))
            inset = None
            if card == "run" and snap.get("op") in ("aspirate", "dispense") and snap.get("phase") in (
                "descend",
                "at_target",
                "retract",
            ):
                tip_xyz = data.site_xpos[tip_id].copy()
                pip_camera = _free_camera(tip_xyz + np.array([0.0, 0.0, 0.07]), 0.24, 128, -20)
                pip_renderer.update_scene(data, camera=pip_camera)
                inset = Image.fromarray(pip_renderer.render())
            if card in ("run", "check") and snap.get("phase") != "ready":
                _paste_wrist(canvas, wrist_renderer, data, snap, width, panel_w, font_small, big=card == "check")
            if card == "check":
                inset = None
            if inset is not None:
                # Bottom left of the bench view, so the close-up does not cover the plate.
                left = panel_w + 16
                top = height - 36 - inset.height - 10
                draw_box = ImageDraw.Draw(canvas)
                draw_box.rectangle(
                    (left - 3, top - 3, left + inset.width + 3, top + inset.height + 3),
                    fill=(245, 243, 236),
                )
                canvas.paste(inset, (left, top))
            draw = ImageDraw.Draw(canvas)
            _draw_panel(
                draw, panel_w, height, card, snap, labels, rejection, report, font, font_small, shifted
            )
            _draw_bar(draw, panel_w, width, height, card, snap, report, rejection, font_big, font)
            _remember(cues, seen, card, snap, frame_index, video_t, report.shift_time_s, local)
            writer.append_data(np.asarray(canvas))
    finally:
        writer.close()
        renderer.close()
        pip_renderer.close()
        wrist_renderer.close()

    return {
        "path": str(out_path),
        "seconds": seconds,
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frames,
        "detected": report.detected,
        "recovery_success": report.recovery_success,
        "planner": report.planner,
        "vlm": report.vlm,
        "live_llm": report.live_llm,
        "live_vlm": report.live_vlm,
        "llm_model": report.llm_model,
        "vlm_model": report.vlm_model,
        "vlm_models_used": report.vlm_models_used,
        "llm_attempts": report.llm_attempts,
        "llm_latency_s": report.llm_latency_s,
        "vlm_latency_s": report.vlm_latency_s,
        "vlm_error_before_m": report.vlm_error_before_m,
        "vlm_error_after_m": report.vlm_error_after_m,
        "collisions": report.collisions,
        "peak_force_n": report.peak_force_n,
        "steps": f"{report.trial_correct}/{report.trial_total}",
        "log": report.log,
        "faults": {str(k): v for k, v in chosen_faults.items()},
        "reflection": report.reflection,
        "check_log": report.check_log,
        "uncut": uncut,
        "cues": cues,
    }


def _hold_brain_phases(groups: list[dict], durations: list[float], exec_s: float) -> list[float]:
    """Keep the halt and the replan on screen, and every liquid contact for at least 0.5 s."""
    adjusted = list(durations)
    for index, group in enumerate(groups):
        if group["phase"] in ("halt", "replan"):
            adjusted[index] = max(adjusted[index], 2.8)
        elif group["phase"] == "at_target" and group["op"] in ("aspirate", "dispense"):
            adjusted[index] = max(adjusted[index], 0.55)
    total = sum(adjusted)
    if total <= exec_s or total <= 0:
        if total < exec_s and adjusted:
            adjusted[-1] += exec_s - total
        return adjusted
    flexible = [
        index
        for index, group in enumerate(groups)
        if group["phase"] not in ("halt", "replan", "at_target")
    ]
    overflow = total - exec_s
    pool = sum(adjusted[index] for index in flexible)
    if pool > 0 and overflow < pool:
        scale = (pool - overflow) / pool
        for index in flexible:
            adjusted[index] *= scale
    else:
        scale = exec_s / total
        adjusted = [value * scale for value in adjusted]
    return adjusted


def _frame_state(video_t, intro_s, summary_s, seconds, schedule, trace, intro=_INTRO):
    if video_t < intro_s:
        consumed = 0.0
        for name, duration in intro:
            if video_t < consumed + duration:
                return name, trace[0], (video_t - consumed) / duration
            consumed += duration
        return "plan", trace[0], 0.0
    if video_t >= seconds - summary_s:
        return "summary", trace[-1], 1.0
    local_t = video_t - intro_s
    group = schedule[-1][2]
    u = 1.0
    for start, end, candidate in schedule:
        if local_t <= end or candidate is schedule[-1][2]:
            group = candidate
            span = max(end - start, 1e-6)
            u = min(1.0, max(0.0, (local_t - start) / span))
            if local_t <= end:
                break
    snap = _snap_for(group, u)
    if snap.get("phase") in ("halt", "replan", "check"):
        return snap["phase"], snap, u
    return "run", snap, u


def _is_shifted(snap, shift_time, card: str) -> bool:
    if card in ("halt", "replan", "summary"):
        return True
    if shift_time is None:
        return False
    return float(snap.get("t", 0.0)) >= float(shift_time) - 1e-9


def _place(model, shift) -> None:
    for name, pos in NOMINAL_BODY_POS.items():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        model.body_pos[body] = np.asarray(pos, dtype=float)
    if shift is not None:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
        model.body_pos[body, 0] += shift[0]
        model.body_pos[body, 1] += shift[1]


def _filled_row() -> dict:
    wells = initial_state()["wells"]
    wells["A1"] = {"volume_ul": 200.0, "concentration": 1.0}
    return wells


def _view_frame(model, data, camera, width: int, height: int):
    head, forward, up, right = (np.zeros(3) for _ in range(4))
    mujoco.mjv_cameraFrame(head, forward, up, right, data, camera)
    fovy = np.deg2rad(float(model.vis.global_.fovy))
    return head, forward, up, right, fovy, width, height


def _box_world_corners(box, name: str, rays) -> list[np.ndarray]:
    """Four world corners of a VLM pixel box, on the plane half way up the labware."""
    head, forward, up, right, fovy = rays
    plane = LABWARE_HEIGHT_M.get(name, 0.0) / 2.0
    corners = []
    for u, v in ((box.u0, box.v0), (box.u1, box.v0), (box.u1, box.v1), (box.u0, box.v1)):
        corners.append(_unproject(u, v, head, forward, up, right, fovy, plane_z=plane))
    return corners


def _draw_boxes_on_view(image: Image.Image, perception, view, font) -> None:
    """Draw the VLM detections on the rendered bench, by projecting them into this camera.

    Each box is the model's pixel box on the overhead frame, placed on the
    table and projected into the video camera. It lands on the object the VLM saw.
    """
    from rfe_pipette.vlm import OVERHEAD_HEIGHT, OVERHEAD_WIDTH  # noqa: F401

    head, forward, up, right, fovy, width, height = view
    over = _overhead_rays()
    draw = ImageDraw.Draw(image)
    for box in perception.boxes:
        color = BOX_COLORS.get(box.name, (255, 255, 255))
        points = [
            project_point(corner, head, forward, up, right, fovy, width, height)
            for corner in _box_world_corners(box, box.name, over)
        ]
        draw.line(points + [points[0]], fill=color, width=3)
        label = f"VLM {box.name}"
        tx = min(p[0] for p in points)
        ty = min(p[1] for p in points)
        w = draw.textlength(label, font=font)
        draw.rectangle((tx, ty - font.size - 6, tx + w + 8, ty - 2), fill=color)
        draw.text((tx + 4, ty - font.size - 5), label, font=font, fill=(255, 255, 255))


_OVERHEAD_RAYS = None


def _overhead_rays():
    global _OVERHEAD_RAYS
    if _OVERHEAD_RAYS is None:
        model, data = load_scene()
        mujoco.mj_forward(model, data)
        head, forward, up, right, fovy = _camera_rays(model, data)
        _OVERHEAD_RAYS = (head, forward, up, right, fovy)
    return _OVERHEAD_RAYS


def _real(refl: dict) -> int:
    """Recoveries that fixed a real step failure (false-alarm retries are not counted)."""
    return int(refl.get("real_recoveries", refl.get("recoveries", 0)) or 0)


def shift_u(local: float) -> float:
    """Plate slide progress on the halt card: still, slide, then hold at the new place."""
    return float(min(1.0, max(0.0, (local - 0.2) / 0.5)))


def _plate_outline_px(perception, view) -> list[tuple[float, float]] | None:
    if perception is None:
        return None
    head, forward, up, right, fovy, width, height = view
    over = _overhead_rays()
    for box in perception.boxes:
        if box.name == "plate":
            return [
                project_point(corner, head, forward, up, right, fovy, width, height)
                for corner in _box_world_corners(box, "plate", over)
            ]
    return None


def _dashed_poly(draw, points, color, dash: int = 9) -> None:
    pts = list(points) + [points[0]]
    for a, b in zip(pts, pts[1:]):
        length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        steps = max(1, int(length / dash))
        for i in range(0, steps, 2):
            t0, t1 = i / steps, min(1.0, (i + 1) / steps)
            draw.line(
                (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0,
                 a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1),
                fill=color, width=3,
            )


def _tag(draw, xy, text, font, fill, fg=(255, 255, 255)) -> None:
    x, y = xy
    w = draw.textlength(text, font=font)
    draw.rectangle((x, y, x + w + 8, y + font.size + 6), fill=fill)
    draw.text((x + 4, y + 2), text, font=font, fill=fg)


def _draw_shift_on_view(image: Image.Image, report, view, font, u: float) -> None:
    """Plate-shift halt on the normal 3D bench view, with the UR5e in frame.

    Grey dashed outline: where the VLM saw the plate when the plan was locked.
    Green outline: where the VLM sees the plate now. An arrow shows the move.
    """
    _draw_boxes_on_view(image, report.perception_after or report.perception_before, view, font)
    draw = ImageDraw.Draw(image)
    old = _plate_outline_px(report.perception_before, view)
    new = _plate_outline_px(report.perception_after, view)
    if old is not None:
        _dashed_poly(draw, old, (120, 120, 120))
        _tag(draw, (min(p[0] for p in old) - 4, max(p[1] for p in old) + 6), "plan locked here", font,
             (225, 225, 225), (70, 70, 70))
    if old is not None and new is not None and u > 0.05:
        c_old = (sum(p[0] for p in old) / 4.0, sum(p[1] for p in old) / 4.0)
        c_new = (sum(p[0] for p in new) / 4.0, sum(p[1] for p in new) / 4.0)
        end = (c_old[0] + (c_new[0] - c_old[0]) * u, c_old[1] + (c_new[1] - c_old[1]) * u)
        draw.line((c_old[0], c_old[1], end[0], end[1]), fill=(220, 60, 40), width=4)
        if u >= 0.99:
            ang = np.arctan2(c_new[1] - c_old[1], c_new[0] - c_old[0])
            for da in (2.6, -2.6):
                draw.line((c_new[0], c_new[1], c_new[0] + 14 * np.cos(ang + da), c_new[1] + 14 * np.sin(ang + da)),
                          fill=(220, 60, 40), width=4)
    width, height = image.size
    moved = report.shift_m * 100.0
    lines = [
        f"The plate was moved {moved:.1f} cm after the plan was made.",
        "The overhead camera sees it, the checker stops the old plan,",
        "and the remaining steps are redone for the new plate position.",
    ]
    y = height - 36 - 14 - len(lines) * (font.size + 5)
    box_w = max(draw.textlength(t, font=font) for t in lines) + 20
    draw.rectangle((12, y - 6, 12 + box_w, y + len(lines) * (font.size + 5) + 4), fill=(20, 24, 28))
    for t in lines:
        draw.text((22, y), t, font=font, fill=(240, 240, 235))
        y += font.size + 5


def _camera_view(image, perception, old_perception, width: int, height: int, font) -> Image.Image:
    """The real overhead camera frame the VLM was given, with its boxes on it.

    ``old_perception`` draws the pose the plan was locked on in grey, so the
    shift reads as old box versus new box on the same photo.
    """
    photo = Image.fromarray(np.asarray(image)).convert("RGB")
    # Keep clear of the status bar on top and the volume strip at the bottom.
    pad_top, pad_bottom = 56, 84
    scale = min(width / photo.width, (height - pad_top - pad_bottom) / photo.height)
    size = (int(photo.width * scale), int(photo.height * scale))
    photo = photo.resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (244, 245, 246))
    left = (width - size[0]) // 2
    top = pad_top + (height - pad_top - pad_bottom - size[1]) // 2
    canvas.paste(photo, (left, top))
    draw = ImageDraw.Draw(canvas)
    if old_perception is not None:
        for box in old_perception.boxes:
            if box.name != "plate":
                continue
            rect = (left + box.u0 * scale, top + box.v0 * scale, left + box.u1 * scale, top + box.v1 * scale)
            _dashed_rect(draw, rect, OLD_POSE_COLOR)
            draw.text((rect[0] + 4, rect[3] + 3), "plan locked here", font=font, fill=(110, 110, 110))
    for box in perception.boxes:
        color = BOX_COLORS.get(box.name, (255, 255, 255))
        rect = (left + box.u0 * scale, top + box.v0 * scale, left + box.u1 * scale, top + box.v1 * scale)
        draw.rectangle(rect, outline=color, width=3)
        label = f"VLM {box.name}"
        w = draw.textlength(label, font=font)
        draw.rectangle((rect[0], rect[1] - font.size - 6, rect[0] + w + 8, rect[1] - 2), fill=color)
        draw.text((rect[0] + 4, rect[1] - font.size - 5), label, font=font, fill=(255, 255, 255))
    draw.text(
        (left + 4, top + size[1] + 8),
        "overhead camera frame, the image the VLM was given",
        font=font,
        fill=(70, 74, 78),
    )
    return canvas


def _paste_wrist(canvas, renderer, data, snap, width, panel_w, font, big: bool) -> None:
    """Basler wrist camera inset. In a check it is the frame the VLM judged, with its boxes."""
    renderer.update_scene(data, camera="wrist_center")
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    frame = Image.fromarray(renderer.render())
    size = (468, 416) if big else (300, 267)
    scale = size[0] / 1152.0
    view = frame.resize(size, Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(view)
    check = snap.get("check") if big else None
    if check:
        if check.get("tip_box"):
            x0, y0, x1, y1 = (v * scale for v in check["tip_box"])
            draw.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=(230, 30, 200), width=3)
            label = "tip + liquid" if check["tip_liquid"] else "tip"
            draw.text((x1 + 6, y0), label, font=font, fill=(200, 20, 170))
        for box in check.get("discs", []):
            x0, y0, x1, y1 = (v * scale for v in box)
            draw.rectangle((x0, y0, x1, y1), outline=(20, 200, 90), width=2)
        if not check.get("tip_box"):
            draw.text((10, size[1] - 52), "VLM: no tip found", font=font, fill=(200, 30, 20))
    left = width - size[0] - 12
    top = 86 + (36 if snap.get("fault") else 0)
    pad = 4
    box_h = 20 + (80 if big else 0)
    draw_c = ImageDraw.Draw(canvas)
    draw_c.rectangle((left - pad, top - 24, left + size[0] + pad, top + size[1] + pad + box_h), fill=(20, 24, 28))
    draw_c.text((left, top - 21), "wrist camera" + ("  what the VLM saw" if big else ""), font=font, fill=(235, 235, 230))
    canvas.paste(view, (left, top))
    if big and check:
        refl = snap.get("reflection") or {}
        status = refl.get("status", "")
        color = (110, 220, 140) if check["passed"] else (255, 130, 110)
        y = top + size[1] + 6
        for line in _wrap(status, 46)[:2]:
            draw_c.text((left, y), line, font=font, fill=color)
            y += font.size + 4
        y -= font.size + 4
        y += font.size + 4
        for reason in check.get("reasons", [])[:1]:
            if reason in status:
                continue  # already shown inside the status line
            draw_c.text((left, y), reason[:52], font=font, fill=(255, 190, 170))
            y += font.size + 4
        model = check.get("model", "")
        live = "live" if check.get("live") else "FALLBACK"
        draw_c.text((left, y), f"VLM: {model} ({live})   recovered {_real(refl)}", font=font, fill=(200, 205, 210))


def _dashed_rect(draw, rect, color, dash: int = 8) -> None:
    x0, y0, x1, y1 = rect
    for start in range(int(x0), int(x1), dash * 2):
        draw.line((start, y0, min(start + dash, x1), y0), fill=color, width=2)
        draw.line((start, y1, min(start + dash, x1), y1), fill=color, width=2)
    for start in range(int(y0), int(y1), dash * 2):
        draw.line((x0, start, x0, min(start + dash, y1)), fill=color, width=2)
        draw.line((x1, start, x1, min(start + dash, y1)), fill=color, width=2)


def _draw_panel(
    draw, panel_w, height, card, snap, labels, rejection, report, font, font_small, shifted=False
) -> None:
    draw.rectangle((0, 0, panel_w, height), fill=(250, 250, 248))
    draw.line((panel_w - 1, 0, panel_w - 1, height), fill=(210, 212, 214), width=1)
    y = 12
    draw.text((12, y), "Brain layer", font=font, fill=(25, 32, 40))
    y += font.size + 8
    for line in _wrap(OVERLAY_POLICY, 32):
        draw.text((12, y), line, font=font_small, fill=(20, 24, 28))
        y += font_small.size + 2
    y += 6
    for line in overlay_model_lines(report):
        draw.text((12, y), line, font=font_small, fill=(20, 24, 28))
        y += font_small.size + 4
    y += 6
    if card == "reject":
        checker = "checker REJECT"
        color = (140, 40, 30)
    elif card in ("plan",):
        checker = "checker: waiting"
        color = (90, 70, 20)
    else:
        checker = "checker PASS"
        color = (20, 90, 40)
    if card in ("halt", "replan"):
        checker = "checker HALT" if card == "halt" else "checker PASS replan"
        color = (140, 40, 30) if card == "halt" else (20, 90, 40)
    draw.text((12, y), checker, font=font, fill=color)
    y += font.size + 6
    if card == "halt":
        halt_lines = [line for line in report.log if line.startswith("HALT ")]
        for line in halt_lines[:1]:
            for chunk in _wrap(line, 34):
                draw.text((12, y), chunk, font=font_small, fill=(120, 40, 30))
                y += font_small.size + 2
        y += 6
    if card == "reject":
        draw.text((12, y), "injected bad plan, to show the checker", font=font_small, fill=(90, 70, 20))
        y += font_small.size + 4
        for reason in rejection.reasons[:4]:
            for line in _wrap(reason, 34):
                draw.text((12, y), line, font=font_small, fill=(80, 30, 24))
                y += font_small.size + 2
    else:
        for line in plate_error_lines(report, card, shifted):
            draw.text((12, y), line, font=font_small, fill=(40, 44, 48))
            y += font_small.size + 3
        y += 3
        refl = snap.get("reflection") or {}
        for line in (
            "Gripper: procedural holder",
            "Wrist cam: wrist_center + VLM",
            f"Step checks {refl.get('checks', 0)}, retries {refl.get('retries', 0)}",
            f"Recoveries by reflection {_real(refl)}",
            f"False-alarm retries {refl.get('false_alarm_retries', 0)}",
        ):
            draw.text((12, y), line, font=font_small, fill=(30, 60, 90))
            y += font_small.size + 3
        y += 4
        draw.text((12, y), "Plan", font=font_small, fill=(90, 70, 20))
        y += font_small.size + 4
        current = int(snap.get("step_index", -1))
        start = max(0, current - 1)
        shown = labels[start : start + 7] if labels else []
        for offset, label in enumerate(shown, start=start):
            active = offset == current and card in ("run", "halt", "replan", "check")
            if active:
                draw.rectangle((8, y - 1, panel_w - 10, y + font_small.size + 2), fill=(232, 214, 170))
            prefix = ">" if active else " "
            draw.text((12, y), f"{prefix} {offset + 1:02d} {label}"[:40], font=font_small, fill=(20, 24, 28))
            y += font_small.size + 2


def overlay_model_lines(report) -> list[str]:
    """The two model lines of the overlay. They say live only when a live call was made."""
    if report.live_llm:
        llm = f"LLM: {report.llm_model or report.planner} (live)"
    else:
        llm = "LLM: mock (offline fallback)"
    if report.live_vlm:
        used = ", ".join(report.vlm_models_used) if report.vlm_models_used else report.vlm_model
        names = []
        for name in (report.vlm_models_used or [report.vlm_model]):
            if name and name not in names:
                names.append(name)
        wrapped = _wrap("models: " + ", ".join(names), 36) if names else []
        vlm = ["VLM: Gemini (live)"] + [f"  {line}" for line in wrapped]
    else:
        vlm = ["VLM: stub (offline fallback)"]
    return [llm] + vlm


def plate_error_lines(report, card: str, shifted: bool) -> list[str]:
    """Plate error against the bench. After the shift it is the error on the shifted plate."""
    if shifted or card in ("halt", "replan", "summary"):
        after = report.vlm_error_after_m.get("plate")
        if after is None:
            after = report.vlm_error_before_m.get("plate", 0.0)
        return [
            f"VLM plate error {after * 1000.0:.1f} mm (after shift)",
            f"VLM saw the plate move {report.shift_m * 100.0:.1f} cm",
        ]
    before = report.vlm_error_before_m.get("plate", 0.0)
    return [f"VLM plate error {before * 1000.0:.1f} mm"]


def _readable_reason(rejection) -> str:
    reason = rejection.reasons[0] if rejection.reasons else "rejected"
    return reason.split(": ", 1)[1] if reason.startswith("schema: ") else reason


def _draw_bar(draw, panel_w, width, height, card, snap, report, rejection, font_big, font) -> None:
    draw.rectangle((panel_w + 10, 10, width - 10, 10 + font_big.size + 18), fill=(20, 24, 28))
    if card == "plan":
        status = f"LLM plan   {report.llm_model} (live)" if report.live_llm else "LLM plan   mock offline"
    elif card == "reject":
        status = "checker REJECT   " + _readable_reason(rejection)
    elif card == "pass":
        status = f"checker PASS   {report.trial_total} steps"
    elif card == "vlm":
        status = "VLM boxes on the camera view   plate  rack  reservoir"
    elif card == "tool":
        status = "Procedural holder holds the pipette   Wrist cameras"
    elif card == "summary":
        detected = "yes" if report.detected else "no"
        recovered = "yes" if report.recovery_success else "no"
        rec = _real(report.reflection)
        status = f"shift detected {detected}   recovery {recovered}   reflection recoveries {rec}"
    else:
        status = snap.get("banner", "")
    draw.text((panel_w + 20, 18), status[:78], font=font, fill=(245, 243, 236))
    fault = snap.get("fault") if card in ("run", "check") else ""
    if fault:
        text = f"INDUCED FAILURE: {fault}"
        w = draw.textlength(text, font=font)
        top = 14 + font_big.size + 18
        draw.rectangle((panel_w + 10, top, panel_w + 10 + w + 18, top + font.size + 10), fill=(150, 36, 30))
        draw.text((panel_w + 19, top + 4), text, font=font, fill=(255, 240, 230))
    strip = height - 32
    draw.rectangle((panel_w, strip, width, height), fill=(20, 24, 28))
    volumes = snap.get("volumes") or {}
    slot = (width - panel_w - 16) / 6.0
    for index, well in enumerate(("A1", "A2", "A3", "A4", "A5", "A6")):
        got = volumes.get(well, {}).get("volume_ul", 0.0)
        draw.text((panel_w + 8 + int(index * slot), strip + 8), f"{well} {got:.0f}", font=font, fill=(230, 232, 234))


def _remember(cues, seen, card, snap, frame_index, video_t, shift_time, local) -> None:
    key = None
    kind = None
    check = snap.get("check") if card == "check" else None
    if card == "tool" and "tool" not in seen and local >= 0.3:
        key = "tool"
        kind = "tool"
    elif check is not None and not check["passed"] and "check_fail" not in seen:
        key = "check_fail"
        kind = "check_fail"
    elif check is not None and check["passed"] and check["attempt"] > 0 and "recovered" not in seen:
        key = "recovered"
        kind = "recovered"
    elif check is not None and check["passed"] and check["attempt"] == 0 and snap.get("op") == "dispense" and "check_pass" not in seen:
        key = "check_pass"
        kind = "check_pass"
    elif card in ("plan", "reject", "vlm") and card not in seen:
        key = card
        kind = card
    elif card == "halt" and "halt" not in seen:
        key = "halt"
        kind = "shift"
    elif (
        snap.get("phase") == "at_target"
        and snap.get("op") == "aspirate"
        and local >= 0.40
        and "aspirate" not in seen
        and not snap.get("fault")
    ):
        key = "aspirate"
        kind = "aspirate"
    elif (
        snap.get("phase") == "at_target"
        and snap.get("op") == "dispense"
        and local >= 0.40
        and shift_time is not None
        and float(snap.get("t", 0.0)) >= float(shift_time)
        and "recovery" not in seen
    ):
        key = "recovery"
        kind = "recovery"
    if key is None:
        return
    seen.add(key)
    cues.append(
        {
            "kind": kind,
            "banner": snap.get("banner", card),
            "frame": frame_index,
            "video_s": round(video_t, 3),
        }
    )


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the brain-layer demo video")
    parser.add_argument("--seconds", type=float, default=72.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--out", type=Path, default=Path("rfe_pipette/media/brain_demo.mp4"))
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--uncut", action="store_true", help="one real-time take, no title cards")
    parser.add_argument("--no-faults", action="store_true", help="no induced failures")
    parser.add_argument("--no-shift", action="store_true", help="skip the plate shift")
    args = parser.parse_args(argv)
    summary = render_brain_video(
        args.out, seconds=args.seconds, width=args.width, height=args.height, fps=args.fps,
        faults={} if args.no_faults else None, uncut=args.uncut, shift=not args.no_shift,
    )
    text = json.dumps(summary, indent=2)
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if summary["recovery_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
