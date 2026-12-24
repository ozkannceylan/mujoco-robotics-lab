"""Headless MuJoCo video: protocol text, plan, and the arm executing it."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rfe_pipette.executor import run_trial
from rfe_pipette.protocol import EXPECTED_WELLS, load_protocol_text, step_label
from rfe_pipette.providers import compile_plan
from rfe_pipette.scene import load_scene, set_liquids, set_reservoir, set_tip_liquid, set_tip_visible

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _protocol_lines(text: str) -> list[str]:
    """Keep the numbered steps, which fit a side panel."""
    lines = []
    started = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## Steps"):
            started = True
            lines.append("Protocol steps")
            continue
        if started and line.startswith("## "):
            break
        if started and line:
            lines.append(line)
    return lines


def _apply_snapshot(model, data, snap: dict) -> None:
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = 0.0
    set_tip_visible(model, bool(snap["tip"]))
    set_tip_liquid(model, float(snap.get("pipette_ul", 0.0)))
    set_liquids(model, snap["volumes"])
    if "reservoir_ul" in snap:
        set_reservoir(model, snap["reservoir_ul"])
    mujoco.mj_forward(model, data)


_LIQUID_OPS = ("aspirate", "dispense")


def _segments(samples: list[dict]) -> list[dict]:
    """Group the trace by controller phase. Ready and done are the title and end cards."""
    groups: list[dict] = []
    for snap in samples:
        if snap.get("phase") in ("ready", "done"):
            continue
        key = (snap["step_index"], snap["phase"])
        if not groups or groups[-1]["key"] != key:
            groups.append(
                {
                    "key": key,
                    "phase": snap["phase"],
                    "op": snap.get("op", ""),
                    "snaps": [snap],
                }
            )
        else:
            groups[-1]["snaps"].append(snap)
    return groups


def _fit_durations(groups: list[dict], exec_s: float) -> list[float]:
    """Give every liquid contact a visible approach, descent, hold, and retract.

    The hold is at least half a second. Extra runtime goes to those holds and
    to the travel between them. Nothing here is a clock that is independent
    of the phase recorded by the controller.
    """
    raw: list[float] = []
    for group in groups:
        phase, op = group["phase"], group["op"]
        if phase == "at_target" and op in _LIQUID_OPS:
            raw.append(0.60)
        elif phase == "descend" and op in _LIQUID_OPS:
            raw.append(0.50)
        elif phase == "approach" and op in _LIQUID_OPS:
            raw.append(0.40)
        elif phase == "retract" and op in _LIQUID_OPS:
            raw.append(0.35)
        elif phase == "at_target":
            raw.append(0.40)
        elif phase in ("approach", "descend", "retract"):
            raw.append(0.32)
        else:
            raw.append(0.85)
    total = sum(raw) if raw else 0.0
    if total <= 0.0:
        return raw
    if total < exec_s:
        extra = exec_s - total
        liquid = [
            i
            for i, group in enumerate(groups)
            if group["phase"] == "at_target" and group["op"] in _LIQUID_OPS
        ]
        rest = [i for i in range(len(groups)) if i not in liquid]
        if liquid:
            share = extra * 0.40 / len(liquid)
            for index in liquid:
                raw[index] += share
        if rest:
            share = extra * 0.60 / len(rest)
            for index in rest:
                raw[index] += share
        return raw
    flexible = [
        i
        for i, group in enumerate(groups)
        if not (
            group["op"] in _LIQUID_OPS and group["phase"] in ("at_target", "descend")
        )
    ]
    overflow = total - exec_s
    flex_sum = sum(raw[i] for i in flexible)
    floor = 0.22 * len(flexible)
    can_cut = max(0.0, flex_sum - floor)
    cut = min(overflow, can_cut)
    if flex_sum > 0.0 and cut > 0.0:
        scale = (flex_sum - cut) / flex_sum
        for index in flexible:
            raw[index] *= scale
        overflow -= cut
    if overflow > 1e-3:
        scale = exec_s / sum(raw)
        raw = [value * scale for value in raw]
    return raw


def _snap_for(group: dict, u: float) -> dict:
    snaps = group["snaps"]
    if group["phase"] == "at_target":
        if len(snaps) == 1 or u >= 0.40:
            return snaps[-1]
        index = min(len(snaps) - 1, int((u / 0.40) * (len(snaps) - 1)))
        return snaps[index]
    if len(snaps) == 1:
        return snaps[0]
    index = min(len(snaps) - 1, int(u * (len(snaps) - 1) + 1e-9))
    return snaps[index]


def render_video(
    out_path: Path,
    *,
    seconds: float = 75.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    report_path: Path | None = None,
    seed: int = 0,
) -> dict:
    """Render the nominal (unshifted) protocol. Returns a small summary dict."""
    if seconds < 3:
        raise ValueError("seconds must be at least 3")
    width -= width % 2
    height -= height % 2
    plan = compile_plan(load_protocol_text())
    model, data = load_scene()
    trial = run_trial(
        plan,
        seed=seed,
        amplitude_m=0.0,
        model=model,
        data=data,
        trace_dt=0.05,
    )
    if not trial.trace:
        raise RuntimeError("trial produced no trace")

    title_s = min(4.0, seconds * 0.06)
    summary_s = min(4.0, seconds * 0.06)
    if seconds < 20:
        title_s = min(1.5, seconds * 0.18)
        summary_s = min(1.5, seconds * 0.18)
    exec_s = max(seconds - title_s - summary_s, 0.5)
    groups = _segments(trial.trace)
    durations = _fit_durations(groups, exec_s)
    schedule: list[tuple[float, float, dict]] = []
    cursor = 0.0
    for group, duration in zip(groups, durations):
        schedule.append((cursor, cursor + duration, group))
        cursor += duration
    frames = int(round(seconds * fps))

    # Slimmer panel so the bench, not the margin, fills the picture.
    panel_w = int(width * 0.22)
    sim_w = width - panel_w
    sim_h = height
    pip_w, pip_h = 340, 220
    renderer = mujoco.Renderer(model, height=sim_h, width=sim_w)
    pip_renderer = mujoco.Renderer(model, height=pip_h, width=pip_w)
    camera = _free_camera([0.00, 0.42, 0.16], 0.82, 198, -34)
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")

    report = None
    if report_path is not None and Path(report_path).is_file():
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))

    font = _font(max(12, height // 48))
    font_small = _font(max(11, height // 58))
    font_big = _font(max(16, height // 36))
    protocol_lines = []
    for line in _protocol_lines(load_protocol_text()):
        protocol_lines.extend(_wrap(line, 28))
    labels = [step_label(step) for step in plan["steps"]]
    cues: list[dict] = []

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
            if video_t < title_s:
                card = "title"
                snap = trial.trace[0]
                local = 0.0
            elif video_t >= seconds - summary_s:
                card = "summary"
                snap = trial.trace[-1]
                local = 1.0
            else:
                card = "run"
                local_t = video_t - title_s
                local = local_t / exec_s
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
                if (
                    snap.get("op") in _LIQUID_OPS
                    and snap.get("phase") == "at_target"
                    and u >= 0.40
                    and not any(cue["banner"] == snap["banner"] and cue["step_index"] == snap["step_index"] for cue in cues)
                ):
                    cues.append(
                        {
                            "step_index": int(snap["step_index"]),
                            "op": snap["op"],
                            "target": snap.get("target", ""),
                            "banner": snap["banner"],
                            "video_s": round(video_t, 3),
                            "frame": frame_index,
                        }
                    )
            _apply_snapshot(model, data, snap)
            renderer.update_scene(data, camera=camera)
            sim_img = renderer.render()
            show_pip = card == "run" and snap.get("op") in _LIQUID_OPS and snap.get("phase") in (
                "descend",
                "at_target",
                "retract",
            )
            if show_pip:
                tip_xyz = data.site_xpos[tip_id].copy()
                pip_camera = _free_camera(tip_xyz + np.array([0.0, 0.0, -0.01]), 0.15, 128, -24)
                pip_renderer.update_scene(data, camera=pip_camera)
                pip_img = pip_renderer.render()
            canvas = Image.new("RGB", (width, height), (244, 245, 246))
            canvas.paste(Image.fromarray(sim_img), (panel_w, 0))
            if show_pip:
                inset = Image.fromarray(pip_img)
                left = width - pip_w - 16
                top = height - 32 - pip_h - 14
                draw_box = ImageDraw.Draw(canvas)
                draw_box.rectangle((left - 3, top - 3, left + pip_w + 3, top + pip_h + 3), fill=(245, 243, 236))
                canvas.paste(inset, (left, top))
            draw = ImageDraw.Draw(canvas)
            _draw_side(draw, panel_w, height, protocol_lines, labels, snap, font, font_small, card)
            _draw_status(
                draw, panel_w, width, height, snap, trial, card, font_big, font, font_small, report,
                local if card == "run" else None,
            )
            writer.append_data(np.asarray(canvas))
    finally:
        writer.close()
        renderer.close()
        pip_renderer.close()

    return {
        "path": str(out_path),
        "seconds": seconds,
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frames,
        "sim_time_s": trial.sim_time_s,
        "correct_steps": trial.correct_steps,
        "total_steps": trial.total_steps,
        "collision_count": trial.collision_count,
        "peak_applied_force_n": trial.peak_applied_force_n,
        "cues": cues,
    }


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_side(draw, panel_w, height, protocol_lines, labels, snap, font, font_small, phase) -> None:
    draw.rectangle((0, 0, panel_w, height), fill=(250, 250, 248))
    draw.line((panel_w - 1, 0, panel_w - 1, height), fill=(210, 212, 214), width=1)
    y = 12
    title = "Serial dilution" if phase != "summary" else "Result"
    draw.text((12, y), title, font=font, fill=(25, 32, 40))
    y += font.size + 10
    draw.text((12, y), "Protocol", font=font_small, fill=(90, 70, 20))
    y += font_small.size + 4
    for line in protocol_lines:
        if y > height * 0.46:
            break
        draw.text((12, y), line[:42], font=font_small, fill=(40, 44, 48))
        y += font_small.size + 2
    y += 8
    draw.text((12, y), "Plan", font=font_small, fill=(90, 70, 20))
    y += font_small.size + 4
    current = int(snap["step_index"])
    window_start = max(0, current - 2)
    for offset, label in enumerate(labels[window_start : window_start + 8], start=window_start):
        if y > height - 16:
            break
        active = offset == current and phase == "run"
        if active:
            draw.rectangle((8, y - 2, panel_w - 12, y + font_small.size + 2), fill=(232, 214, 170))
        prefix = ">" if active else " "
        color = (20, 24, 28) if active else (80, 84, 88)
        shown = snap.get("banner", label) if active else label
        draw.text((12, y), f"{prefix} {offset + 1:02d}  {shown}"[:40], font=font_small, fill=color)
        y += font_small.size + 3


def _draw_status(draw, panel_w, width, height, snap, trial, phase, font_big, font, font_small, report, progress) -> None:
    bar_top = 10
    draw.rectangle((panel_w + 12, bar_top, width - 12, bar_top + font_big.size + 16), fill=(20, 24, 28))
    if phase == "title":
        status = "Protocol to plan"
    elif phase == "summary":
        if report is not None:
            status = (
                f"eval {report['correct_step_share'] * 100:.0f}% steps  "
                f"collisions {report['collision_count']}  "
                f"peak {report['peak_applied_force_n']:.1f} N"
            )
        else:
            status = (
                f"steps {trial.correct_steps}/{trial.total_steps}  "
                f"collisions {trial.collision_count}  "
                f"peak {trial.peak_applied_force_n:.1f} N"
            )
    else:
        mark = "ok" if snap.get("ok_running", True) else "check"
        banner = snap.get("banner", snap["label"])
        status = (
            f"step {max(snap['step_index'], 0) + 1}/{trial.total_steps}  "
            f"{banner}  {mark}  {snap['force_n']:.1f} N"
        )
    draw.text((panel_w + 22, bar_top + 8), status[:80], font=font, fill=(245, 243, 236))

    # Volume strip for the six wells. One slot per well, short label.
    strip_top = height - 32
    draw.rectangle((panel_w, strip_top, width, height), fill=(20, 24, 28))
    volumes = snap["volumes"]
    slot = (width - panel_w - 16) / 6.0
    for index, well in enumerate(EXPECTED_WELLS):
        got = volumes[well]["volume_ul"]
        text = f"{well} {got:.0f}"
        x = panel_w + 8 + int(index * slot)
        draw.text((x, strip_top + 8), text, font=font_small, fill=(230, 232, 234))

    if phase == "run" and progress is not None:
        # Thin progress mark under the status bar.
        span = width - panel_w - 24
        draw.rectangle((panel_w + 12, bar_top + font_big.size + 18, panel_w + 12 + span, bar_top + font_big.size + 22), fill=(60, 64, 68))
        draw.rectangle(
            (panel_w + 12, bar_top + font_big.size + 18, panel_w + 12 + int(span * progress), bar_top + font_big.size + 22),
            fill=(196, 148, 60),
        )


def _free_camera(lookat, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.asarray(lookat, dtype=float)
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def _lowest_snap(model, data, samples: list[dict], predicate) -> dict:
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    best = None
    best_z = float("inf")
    for snap in samples:
        if not predicate(snap):
            continue
        _apply_snapshot(model, data, snap)
        z = float(data.site_xpos[tip][2])
        if z < best_z:
            best_z = z
            best = snap
    if best is None:
        raise RuntimeError("no trace sample matched a still")
    return best


def render_stills(out_dir: Path, *, width: int = 1280, height: int = 720, seed: int = 0) -> list[Path]:
    """Write the six review stills from one nominal trial. Returns the paths."""
    plan = compile_plan(load_protocol_text())
    model, data = load_scene()
    trial = run_trial(plan, seed=seed, amplitude_m=0.0, model=model, data=data, trace_dt=0.05)
    if not trial.trace:
        raise RuntimeError(trial.error or "trial produced no trace")
    shots = [
        ("01_overview", lambda s: s["label"] == "ready", "overview"),
        ("02_tip_pick", lambda s: str(s["label"]).startswith("pick_tip"), "action"),
        ("03_aspirate_reservoir", lambda s: "reservoir" in str(s["label"]) and str(s["label"]).startswith("aspirate"), "action"),
        (
            "04_dispense_well",
            lambda s: str(s["label"]).startswith("dispense")
            and "A1" in str(s["label"])
            and float(s["volumes"]["A1"]["volume_ul"]) > 50,
            "action",
        ),
        (
            "05_tip_closeup",
            lambda s: str(s["label"]).startswith("dispense")
            and "A1" in str(s["label"])
            and float(s["volumes"]["A1"]["volume_ul"]) > 50,
            "close",
        ),
        ("06_tip_drop", lambda s: str(s["label"]).startswith("drop_tip"), "action"),
    ]
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    renderer = mujoco.Renderer(model, height=height, width=width)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    try:
        for name, predicate, kind in shots:
            snap = _lowest_snap(model, data, trial.trace, predicate)
            _apply_snapshot(model, data, snap)
            tip_xyz = data.site_xpos[tip].copy()
            if kind == "overview":
                camera = _free_camera([0.00, 0.40, 0.20], 1.05, 200, -32)
            elif kind == "close":
                # Side view: the tip site is the lookat, so the tip stays in frame over the well.
                camera = _free_camera(tip_xyz, 0.14, 110, -18)
            else:
                camera = _free_camera(tip_xyz, 0.34, 230, -38)
            if name != "01_overview":
                set_tip_visible(model, True)
                mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            path = out_dir / f"{name}.png"
            Image.fromarray(renderer.render()).save(path)
            paths.append(path)
    finally:
        renderer.close()
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the serial-dilution demo video")
    parser.add_argument("--seconds", type=float, default=float(os.environ.get("RFE_VIDEO_SECONDS", "75")))
    parser.add_argument("--width", type=int, default=int(os.environ.get("RFE_VIDEO_WIDTH", "1280")))
    parser.add_argument("--height", type=int, default=int(os.environ.get("RFE_VIDEO_HEIGHT", "720")))
    parser.add_argument("--fps", type=int, default=int(os.environ.get("RFE_VIDEO_FPS", "30")))
    parser.add_argument("--out", type=Path, default=Path("results/rfe_pipette/demo.mp4"))
    parser.add_argument("--report", type=Path, default=None, help="Optional eval_report.json to quote on the end card")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    summary = render_video(
        args.out,
        seconds=args.seconds,
        width=args.width,
        height=args.height,
        fps=args.fps,
        report_path=args.report,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
