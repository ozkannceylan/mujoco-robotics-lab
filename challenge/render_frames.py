"""Render 3 key scenario frames from closed-loop SafetyGate + Menagerie UR5e."""

from __future__ import annotations

import os

# Must be set BEFORE importing mujoco for headless offscreen rendering.
os.environ.setdefault("MUJOCO_GL", "egl")

import math
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.safety_gate import (  # noqa: E402
    GateState,
    NUM_JOINTS,
    OBSTACLES,
    OperatorInput,
    ProposedCmd,
    Q_HOME,
    SafetyConfig,
    SafetyGate,
    SensorFrame,
    TABLE_SPEC,
    detect_model_kind,
    extract_servo_gains,
    resolve_ur5e_scene_path,
)

CHALLENGE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = CHALLENGE_DIR / "media"

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
ROBOT_ENVELOPE_R = 0.50
PERSON_RADIUS = 0.16


def _build_visual_scene() -> tuple[mujoco.MjModel, mujoco.MjData, int, int, int]:
    """Build Menagerie UR5e + table/obstacles + translucent protective zone + person."""
    scene_path, _ = resolve_ur5e_scene_path()
    spec = mujoco.MjSpec.from_file(str(scene_path))
    spec.visual.global_.offwidth = FRAME_WIDTH
    spec.visual.global_.offheight = FRAME_HEIGHT

    existing = {b.name for b in spec.worldbody.bodies}
    for obs in (TABLE_SPEC, *OBSTACLES):
        if obs.name in existing:
            continue
        body = spec.worldbody.add_body()
        body.name = obs.name
        body.pos = list(obs.position)
        geom = body.add_geom()
        geom.name = f"{obs.name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(obs.half_extents)
        geom.rgba = list(obs.rgba)

    # Protective zone boundary (radius = ROBOT_ENVELOPE_R + S = 0.50 + 0.73 = 1.23 m)
    zone_radius = ROBOT_ENVELOPE_R + 0.73
    zone_body = spec.worldbody.add_body()
    zone_body.name = "protective_zone"
    zone_body.pos = [0.0, 0.0, 0.0]

    zone_disk = zone_body.add_geom()
    zone_disk.name = "protective_zone_disk"
    zone_disk.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    zone_disk.size = [zone_radius, 0.005, 0.0]
    zone_disk.pos = [0.0, 0.0, 0.006]
    zone_disk.contype = 0
    zone_disk.conaffinity = 0
    zone_disk.rgba = [0.15, 0.78, 0.32, 0.28]

    zone_wall = zone_body.add_geom()
    zone_wall.name = "protective_zone_wall"
    zone_wall.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    zone_wall.size = [zone_radius, 0.40, 0.0]
    zone_wall.pos = [0.0, 0.0, 0.40]
    zone_wall.contype = 0
    zone_wall.conaffinity = 0
    zone_wall.rgba = [0.15, 0.78, 0.32, 0.11]

    # Human-sized person marker (mocap body so position updates cleanly)
    person_body = spec.worldbody.add_body()
    person_body.name = "person_marker"
    person_body.mocap = True
    person_body.pos = [0.0, 1.95, 0.0]

    p_base = person_body.add_geom()
    p_base.name = "person_base"
    p_base.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_base.size = [PERSON_RADIUS + 0.04, 0.015, 0.0]
    p_base.pos = [0.0, 0.0, 0.015]
    p_base.contype = 0
    p_base.conaffinity = 0
    p_base.rgba = [0.95, 0.55, 0.10, 0.90]

    p_legs = person_body.add_geom()
    p_legs.name = "person_legs"
    p_legs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_legs.size = [0.13, 0.42, 0.0]
    p_legs.pos = [0.0, 0.0, 0.42]
    p_legs.contype = 0
    p_legs.conaffinity = 0
    p_legs.rgba = [0.18, 0.28, 0.42, 1.0]

    p_torso = person_body.add_geom()
    p_torso.name = "person_torso"
    p_torso.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    p_torso.size = [PERSON_RADIUS, 0.32, 0.0]
    p_torso.pos = [0.0, 0.0, 1.14]
    p_torso.contype = 0
    p_torso.conaffinity = 0
    p_torso.rgba = [0.95, 0.52, 0.12, 1.0]

    p_head = person_body.add_geom()
    p_head.name = "person_head"
    p_head.type = mujoco.mjtGeom.mjGEOM_SPHERE
    p_head.size = [0.13, 0.0, 0.0]
    p_head.pos = [0.0, 0.0, 1.60]
    p_head.contype = 0
    p_head.conaffinity = 0
    p_head.rgba = [0.92, 0.78, 0.65, 1.0]

    mj_model = spec.compile()
    mj_data = mujoco.MjData(mj_model)

    zone_disk_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "protective_zone_disk")
    zone_wall_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "protective_zone_wall")
    person_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "person_marker")
    person_mocap_id = int(mj_model.body_mocapid[person_body_id])
    return mj_model, mj_data, zone_disk_id, zone_wall_id, person_mocap_id


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _overlay_banner(
    rgb: np.ndarray,
    *,
    title: str,
    badge_text: str,
    badge_color: tuple[int, int, int],
    reason_code: str,
    person_dist: float,
    s_dist: float,
    min_clearance: float,
    handoff_status: str,
    backend_name: str,
) -> Image.Image:
    """Draw a high-contrast PIL status banner at the top of the rendered frame."""
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top dark translucent bar
    draw.rectangle([(0, 0), (FRAME_WIDTH, 106)], fill=(12, 16, 24, 222))
    draw.line([(0, 106), (FRAME_WIDTH, 106)], fill=(*badge_color, 255), width=4)

    # Status badge pill on top-left
    pill_box = [(18, 16), (344, 90)]
    draw.rounded_rectangle(pill_box, radius=10, fill=(*badge_color, 255))

    font_badge = _load_font(22)
    font_title = _load_font(21)
    font_md = _load_font(15)
    font_sm = _load_font(13)

    draw.text((181, 53), badge_text, fill=(255, 255, 255, 255), font=font_badge, anchor="mm")
    draw.text((364, 16), title, fill=(242, 246, 252, 255), font=font_title)
    draw.text(
        (364, 48),
        f"Reason: {reason_code}  |  Person Dist: {person_dist:.2f} m (S = {s_dist:.2f} m)  |  Obstacle Clr: {min_clearance:.3f} m",
        fill=(210, 222, 238, 255),
        font=font_md,
    )
    draw.text(
        (364, 75),
        f"Human Handoff: {handoff_status}  |  Backend: {backend_name} (UR5e, dt=2 ms)",
        fill=(168, 186, 210, 255),
        font=font_sm,
    )

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    return combined


def _person_dist_from_xy(person_xy: tuple[float, float]) -> float:
    return max(0.0, float(math.hypot(person_xy[0], person_xy[1]) - ROBOT_ENVELOPE_R - PERSON_RADIUS))


def render_all_frames() -> list[Path]:
    """Run closed-loop steps and render the 3 key frames to challenge/media/."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    mj_model, mj_data, zone_disk_id, zone_wall_id, person_mocap_id = _build_visual_scene()

    kp, kd_servo = extract_servo_gains(mj_model)
    gate = SafetyGate(
        SafetyConfig(
            model_kind=detect_model_kind(mj_model),
            kp=kp,
            kd_servo=kd_servo,
            dt_nominal=float(mj_model.opt.timestep),
            include_table_clearance=True,
        )
    )

    dt = float(mj_model.opt.timestep)
    mj_data.qpos[:NUM_JOINTS] = Q_HOME.copy()
    mj_data.qvel[:NUM_JOINTS] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    gate.reset_gate_state(Q_HOME)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.15, 0.72, 0.74]
    cam.distance = 4.05
    cam.azimuth = 148.0
    cam.elevation = -18.0

    renderer = mujoco.Renderer(mj_model, height=FRAME_HEIGHT, width=FRAME_WIDTH)
    saved_paths: list[Path] = []
    seq = 1
    tick = 0

    def step_sim(person_xy: tuple[float, float], op: OperatorInput, qd_prop: np.ndarray):
        nonlocal seq, tick
        mj_data.mocap_pos[person_mocap_id] = [person_xy[0], person_xy[1], 0.0]
        p_dist = _person_dist_from_xy(person_xy)
        t_mono = tick * dt
        cmd, ev = gate.step(
            SensorFrame(
                q=mj_data.qpos[:NUM_JOINTS].copy(),
                qd=mj_data.qvel[:NUM_JOINTS].copy(),
                person_dist=p_dist,
                person_speed=1.6,
                sensor_stamp=t_mono,
                seq=seq,
                qfrc_bias=mj_data.qfrc_bias[:NUM_JOINTS].copy(),
            ),
            op,
            ProposedCmd(qd=qd_prop),
            now_mono=t_mono,
        )
        mj_data.ctrl[:NUM_JOINTS] = cmd.ctrl
        mujoco.mj_step(mj_model, mj_data)
        seq += 1
        tick += 1
        return cmd, ev

    # 1. Settle 0.4 s + run safely with person outside zone -> Frame 1
    for k in range(250):
        op = OperatorInput(start=(k == 100))
        qd_prop = np.array([0.35, 0.10, -0.10, 0.0, 0.0, 0.0]) if k >= 100 else np.zeros(NUM_JOINTS)
        _, ev1 = step_sim((0.0, 1.98), op, qd_prop)

    assert ev1.state == GateState.RUNNING.value
    mj_model.geom_rgba[zone_disk_id] = [0.15, 0.78, 0.32, 0.30]
    mj_model.geom_rgba[zone_wall_id] = [0.15, 0.78, 0.32, 0.11]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera=cam)
    img1 = _overlay_banner(
        renderer.render(),
        title="01 / Safe Nominal Operation — Person Outside Protective Zone",
        badge_text="RUNNING",
        badge_color=(28, 148, 68),
        reason_code=ev1.reasons,
        person_dist=ev1.person_dist,
        s_dist=ev1.S,
        min_clearance=ev1.min_clearance,
        handoff_status="PERMISSIVE ACTIVE (no latch)",
        backend_name=ev1.obstacle_backend,
    )
    p1 = MEDIA_DIR / "01_running_safe.png"
    img1.save(p1)
    saved_paths.append(p1)

    # 2. Person enters protective zone -> arm halts & latches -> Frame 2
    for _ in range(40):
        _, ev2 = step_sim((-0.08, 1.02), OperatorInput(), np.array([0.45, 0.0, 0.0, 0.0, 0.0, 0.0]))

    assert ev2.state == GateState.HALTED_WAIT_HUMAN.value
    mj_model.geom_rgba[zone_disk_id] = [0.88, 0.18, 0.18, 0.34]
    mj_model.geom_rgba[zone_wall_id] = [0.88, 0.18, 0.18, 0.15]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera=cam)
    img2 = _overlay_banner(
        renderer.render(),
        title="02 / Protective Zone Breach — Arm Latched Halted Before Contact",
        badge_text="HALTED_WAIT_HUMAN",
        badge_color=(200, 38, 38),
        reason_code="PROTECTIVE_ZONE_BREACH",
        person_dist=ev2.person_dist,
        s_dist=ev2.S,
        min_clearance=ev2.min_clearance,
        handoff_status="LATCHED — Waiting for Human Rising-Edge Ack",
        backend_name=ev2.obstacle_backend,
    )
    p2 = MEDIA_DIR / "02_halted_intrusion.png"
    img2.save(p2)
    saved_paths.append(p2)

    # 3. Person retreats clear, auto-restart stays blocked, then explicit human ack + start -> Frame 3
    for _ in range(25):
        _, ev_wait = step_sim((0.0, 2.02), OperatorInput(), np.array([0.45, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert ev_wait.state == GateState.HALTED_WAIT_HUMAN.value

    _, ev_ack = step_sim((0.0, 2.02), OperatorInput(ack=True), np.zeros(NUM_JOINTS))
    assert ev_ack.state == GateState.READY.value and ev_ack.ack_edge

    for k in range(60):
        _, ev3 = step_sim(
            (0.0, 2.02),
            OperatorInput(ack=False, start=(k == 0)),
            np.array([-0.25, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
    assert ev3.state == GateState.RUNNING.value

    mj_model.geom_rgba[zone_disk_id] = [0.15, 0.78, 0.32, 0.30]
    mj_model.geom_rgba[zone_wall_id] = [0.15, 0.78, 0.32, 0.11]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera=cam)
    img3 = _overlay_banner(
        renderer.render(),
        title="03 / Post Human Handoff — Explicit Rising-Edge Ack Resumes Motion",
        badge_text="RUNNING (RESUMED)",
        badge_color=(28, 148, 68),
        reason_code="HUMAN_RESET_GRANTED -> RUNNING",
        person_dist=ev3.person_dist,
        s_dist=ev3.S,
        min_clearance=ev3.min_clearance,
        handoff_status="Human Rising-Edge Ack Verified & Cleared",
        backend_name=ev3.obstacle_backend,
    )
    p3 = MEDIA_DIR / "03_after_human_handoff.png"
    img3.save(p3)
    saved_paths.append(p3)

    renderer.close()

    for path in saved_paths:
        arr = np.asarray(Image.open(path), dtype=float)
        assert float(arr.std()) > 10.0, f"Blank/low-contrast frame: {path}"
        print(f"Saved {path} (std={arr.std():.1f})")
    return saved_paths


if __name__ == "__main__":
    render_all_frames()
