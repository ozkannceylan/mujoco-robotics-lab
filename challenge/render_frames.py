"""Render the three README keyframes from logged ticks of ``person_intrusion``.

Nothing is simulated here. Joint pose, person distance, state and every banner value
come from one row of ``challenge/logs/person_intrusion.csv``, so a frame cannot
disagree with the log. Tick and time are printed on the frame for cross-checking.

The person can be either a single external mesh (OBJ, STL or MSH) or the bundled
multi-part Microsoft Rocketbox ``Delivery_Male_01`` avatar under
``challenge/assets/person/``, scaled to a real height, stood on the floor, and placed
so that its nearest vertex is exactly at the logged distance:

    MUJOCO_GL=egl .venv/bin/python challenge/render_frames.py
    MUJOCO_GL=egl .venv/bin/python challenge/render_frames.py --bundled-person
    MUJOCO_GL=egl .venv/bin/python challenge/render_frames.py \\
        --person-mesh /path/to/human.obj --person-up y --person-yaw-deg 180

With ``--no-person`` (or when no mesh is available) the script only writes previews,
to a directory other than ``challenge/media``, with a floor marker at the logged
distance and no figure:

    MUJOCO_GL=egl .venv/bin/python challenge/render_frames.py --no-person --out-dir /tmp/preview
"""

from __future__ import annotations

import os

# Must be set BEFORE importing mujoco for headless offscreen rendering.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.replay_harness import (  # noqa: E402
    HALTED,
    LOGS_DIR,
    Q_COLUMNS,
    RUNNING,
    Row,
    TASK_ENVELOPE_R,
    _in_phase,
    _read_csv_rows,
)
from challenge.safety_gate import (  # noqa: E402
    NUM_JOINTS,
    OBSTACLES,
    SafetyConfig,
    TABLE_SPEC,
    resolve_ur5e_scene_path,
)

MEDIA_DIR = Path(__file__).resolve().parent / "media"
LOG_PATH = LOGS_DIR / "person_intrusion.csv"
BUNDLED_PERSON_DIR = Path(__file__).resolve().parent / "assets" / "person"
BUNDLED_PERSON_HEIGHT_M = 1.814

# The arm and every obstacle are raised by the same amount, so the drawn clearances stay
# the simulated ones. Only the floor is lower than in the simulation.
PED_H = 0.85

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
BANNER_HEIGHT = 106
SCENE_HEIGHT = FRAME_HEIGHT - BANNER_HEIGHT

# The person approaches along +y; the arm pans across that direction.
APPROACH = np.array([0.0, 1.0], dtype=float)
CAMERA = {"lookat": (0.12, 1.15, 0.80), "distance": 4.65, "azimuth": 26.0, "elevation": -16.5}

GREEN = (28, 148, 68)
RED = (200, 38, 38)


@dataclass(frozen=True)
class PersonPart:
    """One mesh and optional texture belonging to a multi-part human model."""

    path: Path
    texture: Path | None = None
    rgba: tuple[float, float, float, float] = (0.80, 0.78, 0.74, 1.0)


@dataclass(frozen=True)
class PersonMesh:
    """External human mesh (single-part or multi-part) and how to stand it up."""

    path: Path | None = None
    height_m: float = 1.75
    up_axis: str = "z"
    yaw_deg: float = 0.0
    texture: Path | None = None
    rgba: tuple[float, float, float, float] = (0.80, 0.78, 0.74, 1.0)
    parts: tuple[PersonPart, ...] = ()

    def resolved_parts(self) -> tuple[PersonPart, ...]:
        """Return the mesh parts for this person model."""
        if self.parts:
            return self.parts
        if self.path is None:
            raise ValueError("PersonMesh requires either path or parts")
        return (PersonPart(path=self.path, texture=self.texture, rgba=self.rgba),)

    def quat(self) -> np.ndarray:
        """Return the rotation from mesh axes to an upright, yawed person."""
        up = np.zeros(4)
        yaw = np.zeros(4)
        out = np.zeros(4)
        tilt = math.pi / 2 if self.up_axis == "y" else 0.0
        mujoco.mju_axisAngle2Quat(up, np.array([1.0, 0.0, 0.0]), tilt)
        mujoco.mju_axisAngle2Quat(yaw, np.array([0.0, 0.0, 1.0]), math.radians(self.yaw_deg))
        mujoco.mju_mulQuat(out, yaw, up)
        return out


@dataclass(frozen=True)
class KeyFrame:
    """One README image and the log row it shows."""

    filename: str
    title: str
    badge: str
    color: tuple[int, int, int]
    row: Row
    handoff: str


# ---------------------------------------------------------------------------
# Person placement
# ---------------------------------------------------------------------------

def _bundled_person_parts() -> tuple[PersonPart, ...]:
    """Return the body and head parts for the bundled Rocketbox avatar."""
    return tuple(
        PersonPart(
            path=BUNDLED_PERSON_DIR / f"person_{suffix}.obj",
            texture=BUNDLED_PERSON_DIR / f"person_{suffix}.png",
        )
        for suffix in ("body", "head")
    )


def bundled_person_available() -> bool:
    """Return True if all bundled Rocketbox avatar files are present."""
    return all(
        part.path.is_file() and (part.texture is None or part.texture.is_file())
        for part in _bundled_person_parts()
    )


def _facing_robot_yaw_deg() -> float:
    """Return yaw (deg) turning a mesh that faces -Y in its own frame toward the robot."""
    return math.degrees(math.atan2(-float(APPROACH[0]), float(APPROACH[1])))


def load_bundled_person(
    height_m: float = BUNDLED_PERSON_HEIGHT_M,
    yaw_deg: float | None = None,
) -> PersonMesh:
    """Construct a PersonMesh for the bundled multi-part Delivery_Male_01 avatar."""
    parts = _bundled_person_parts()
    missing = [p for part in parts for p in (part.path, part.texture) if p is not None and not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Bundled person asset missing: {missing[0]}")
    return PersonMesh(
        height_m=height_m,
        up_axis="z",
        yaw_deg=_facing_robot_yaw_deg() if yaw_deg is None else yaw_deg,
        parts=parts,
    )


def _add_mesh_geom(spec: mujoco.MjSpec, body, person: PersonMesh, scale: float) -> list:
    """Attach all person mesh parts to ``body`` as visual-only geoms."""
    parts = person.resolved_parts()
    multi_part = bool(person.parts)
    geoms = []
    for idx, part in enumerate(parts):
        suffix = f"_part_{idx}" if multi_part else ""
        mesh = spec.add_mesh()
        mesh.name = f"person_mesh{suffix}"
        mesh.file = str(part.path.resolve())
        mesh.scale = [scale] * 3
        # Scanned/rigged humans are rarely watertight; shell inertia needs no volume.
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

        geom = body.add_geom()
        geom.name = f"person{suffix}"
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = mesh.name
        geom.quat = person.quat()
        geom.contype = 0
        geom.conaffinity = 0
        if part.texture is None:
            geom.rgba = list(part.rgba)
        else:
            texture = spec.add_texture()
            texture.name = f"person_texture{suffix}"
            texture.type = mujoco.mjtTexture.mjTEXTURE_2D
            texture.file = str(part.texture.resolve())
            material = spec.add_material()
            material.name = f"person_material{suffix}"
            textures = list(material.textures)
            textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
            material.textures = textures
            material.specular = 0.1
            material.shininess = 0.1
            geom.material = material.name
        geoms.append(geom)
    return geoms


def _geom_world_vertices(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> np.ndarray:
    """Return the world-space vertices of a single mesh geom."""
    mesh = int(model.geom_dataid[geom_id])
    start = int(model.mesh_vertadr[mesh])
    vertices = model.mesh_vert[start : start + int(model.mesh_vertnum[mesh])]
    return vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]


def _person_vertices(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return the world positions of the single-mesh ``person`` geom vertices."""
    mujoco.mj_kinematics(model, data)
    return _geom_world_vertices(model, data, model.geom("person").id)


def _all_person_vertices(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return combined world positions of all person mesh parts."""
    mujoco.mj_kinematics(model, data)
    chunks: list[np.ndarray] = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name == "person" or name.startswith("person_part_"):
            chunks.append(_geom_world_vertices(model, data, geom_id))
    if not chunks:
        raise ValueError("Scene has no person mesh geoms")
    return np.vstack(chunks)


def measure_person_mesh(person: PersonMesh) -> tuple[float, np.ndarray]:
    """Return the scale and the scaled, upright vertices before any translation."""
    spec = mujoco.MjSpec()
    _add_mesh_geom(spec, spec.worldbody, person, 1.0)
    model = spec.compile()
    vertices = _all_person_vertices(model, mujoco.MjData(model))
    height = float(np.ptp(vertices[:, 2]))
    if height <= 0.0:
        raise ValueError(f"{person.resolved_parts()[0].path} has no vertical extent; check --person-up")
    scale = person.height_m / height
    return scale, vertices * scale


def person_center_radius(vertices_xy: np.ndarray, separation: float) -> float:
    """Return how far to move the person so the nearest vertex is at ``separation``.

    ``separation`` is measured from the edge of the arm's task envelope, which is
    what ``person_dist`` means in the log.
    """
    target = TASK_ENVELOPE_R + separation
    low, high = 0.0, target + 2.0 * float(np.max(np.linalg.norm(vertices_xy, axis=1)))
    for _ in range(60):
        mid = 0.5 * (low + high)
        nearest = float(np.min(np.linalg.norm(vertices_xy + mid * APPROACH, axis=1)))
        low, high = (mid, high) if nearest < target else (low, mid)
    return high


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

def _add_visual(parent, name: str, geom_type, size, pos, rgba) -> None:
    geom = parent.add_geom()
    geom.name = name
    geom.type = geom_type
    geom.size = list(size)
    geom.pos = list(pos)
    geom.rgba = list(rgba)
    geom.contype = 0
    geom.conaffinity = 0


def _add_floor_ring(spec: mujoco.MjSpec, name: str, radius: float, width: float, rgba) -> None:
    """Draw a flat ring on the floor out of short box segments."""
    segments = 120
    half_length = math.pi * radius / segments * 1.04
    for k in range(segments):
        angle = 2.0 * math.pi * k / segments
        geom = spec.worldbody.add_geom()
        geom.name = f"{name}_{k}"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [0.5 * width, half_length, 0.002]
        geom.pos = [radius * math.cos(angle), radius * math.sin(angle), 0.004]
        geom.quat = [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]
        geom.rgba = list(rgba)
        geom.contype = 0
        geom.conaffinity = 0


def _add_pedestal(spec: mujoco.MjSpec) -> None:
    """Add a dark industrial steel pedestal whose top face is flush at z = PED_H."""
    ped = spec.worldbody.add_body()
    ped.name = "pedestal"
    x0, x1, y0, y1 = -0.32, 0.92, -0.56, 0.56
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    _add_visual(
        ped, "pedestal_top", mujoco.mjtGeom.mjGEOM_BOX,
        (hx, hy, 0.02), (cx, cy, PED_H - 0.02), (0.20, 0.22, 0.25, 1.0),
    )
    _add_visual(
        ped, "pedestal_column", mujoco.mjtGeom.mjGEOM_BOX,
        (hx - 0.06, hy - 0.06, 0.5 * (PED_H - 0.04)), (cx, cy, 0.5 * (PED_H - 0.04)),
        (0.13, 0.14, 0.17, 1.0),
    )
    _add_visual(
        ped, "pedestal_foot", mujoco.mjtGeom.mjGEOM_BOX,
        (hx - 0.02, hy - 0.02, 0.015), (cx, cy, 0.015), (0.10, 0.11, 0.13, 1.0),
    )


def _add_table_legs(spec: mujoco.MjSpec) -> None:
    """Stand the table plate on the pedestal; it floats above the arm base in the simulation."""
    half_x, half_y, half_z = TABLE_SPEC.half_extents
    half_leg = 0.5 * (TABLE_SPEC.position[2] - half_z)
    inset = 0.05
    for k, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        _add_visual(
            spec.worldbody, f"table_leg_{k}", mujoco.mjtGeom.mjGEOM_BOX,
            (0.02, 0.02, half_leg),
            (
                TABLE_SPEC.position[0] + sx * (half_x - inset),
                TABLE_SPEC.position[1] + sy * (half_y - inset),
                PED_H + half_leg,
            ),
            (0.20, 0.22, 0.25, 1.0),
        )


def drawn_clearance(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Return the smallest drawn distance (m) from the arm to the table and boxes."""
    obstacles = [model.geom(f"{o.name}_geom").id for o in (TABLE_SPEC, *OBSTACLES)]
    arm_root = model.body("base").id
    arm = [
        g
        for g in range(model.ngeom)
        if model.geom_contype[g] != 0 and model.body_rootid[model.geom_bodyid[g]] == arm_root
    ]
    return min(mujoco.mj_geomDistance(model, data, a, o, 10.0, None) for a in arm for o in obstacles)


def build_visual_scene(
    row: Row, color: tuple[int, int, int], person: PersonMesh | None
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build the scene for one log row: arm on pedestal, zones, separation line, and person."""
    scene_path, _ = resolve_ur5e_scene_path()
    spec = mujoco.MjSpec.from_file(str(scene_path))
    spec.visual.global_.offwidth = FRAME_WIDTH
    spec.visual.global_.offheight = SCENE_HEIGHT
    # A wider shadow range leaves dark slivers on the distant floor.
    spec.visual.map.shadowclip = 1.5
    for light in spec.lights:
        light.pos = [light.pos[0], light.pos[1], light.pos[2] + PED_H]

    for body in list(spec.worldbody.bodies):
        if body.name == "base":
            pos = list(body.pos)
            pos[2] += PED_H
            body.pos = pos
        elif body.name in ("target_red", "target_green"):
            # Old floor-level markers sit at z=0.44 and would float next to the pedestal.
            spec.delete(body)

    _add_pedestal(spec)
    _add_table_legs(spec)

    existing = {b.name for b in spec.worldbody.bodies}
    for obs in (TABLE_SPEC, *OBSTACLES):
        if obs.name in existing:
            continue
        body = spec.worldbody.add_body()
        body.name = obs.name
        body.pos = [obs.position[0], obs.position[1], obs.position[2] + PED_H]
        geom = body.add_geom()
        geom.name = f"{obs.name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(obs.half_extents)
        geom.rgba = list(obs.rgba)

    stop_radius = TASK_ENVELOPE_R + float(row["S"])
    warn_radius = stop_radius + SafetyConfig().warn_band
    rgb = [c / 255.0 for c in color]
    _add_visual(
        spec.worldbody, "stop_zone", mujoco.mjtGeom.mjGEOM_CYLINDER,
        (stop_radius, 0.001, 0.0), (0.0, 0.0, 0.002), (*rgb, 0.16),
    )
    _add_floor_ring(spec, "stop_ring", stop_radius, 0.030, (*rgb, 1.0))
    _add_floor_ring(spec, "warn_ring", warn_radius, 0.020, (0.95, 0.65, 0.10, 1.0))
    _add_floor_ring(spec, "envelope_ring", TASK_ENVELOPE_R, 0.012, (0.90, 0.90, 0.90, 1.0))

    separation = float(row["person_dist"])
    middle = (TASK_ENVELOPE_R + 0.5 * separation) * APPROACH
    line = spec.worldbody.add_geom()
    line.name = "separation_line"
    line.type = mujoco.mjtGeom.mjGEOM_BOX
    line.size = [0.5 * separation, 0.008, 0.003]
    line.pos = [*middle, 0.006]
    half_angle = 0.5 * math.atan2(APPROACH[1], APPROACH[0])
    line.quat = [math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)]
    line.rgba = [1.0, 1.0, 1.0, 1.0]
    line.contype = 0
    line.conaffinity = 0

    if person is None:
        nearest = (TASK_ENVELOPE_R + separation) * APPROACH
        _add_visual(
            spec.worldbody, "person_marker", mujoco.mjtGeom.mjGEOM_CYLINDER,
            (0.05, 0.004, 0.0), (*nearest, 0.008), (0.95, 0.55, 0.10, 1.0),
        )
    else:
        scale, vertices = measure_person_mesh(person)
        center = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
        radius = person_center_radius(vertices[:, :2] - center[:2], separation)
        body = spec.worldbody.add_body()
        body.name = "person_body"
        body.pos = [*(radius * APPROACH - center[:2]), -float(vertices[:, 2].min())]
        _add_mesh_geom(spec, body, person, scale)

    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:NUM_JOINTS] = [float(row[c]) for c in Q_COLUMNS]
    mujoco.mj_forward(model, data)
    return model, data


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _overlay_banner(rgb: np.ndarray, frame: KeyFrame) -> Image.Image:
    """Add the status banner above the scene and the zone legend inside it."""
    row = frame.row
    img = Image.new("RGBA", (FRAME_WIDTH, FRAME_HEIGHT), (12, 16, 24, 255))
    img.paste(Image.fromarray(rgb), (0, BANNER_HEIGHT))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    draw.line(
        [(0, BANNER_HEIGHT), (FRAME_WIDTH, BANNER_HEIGHT)], fill=(*frame.color, 255), width=4
    )
    draw.rounded_rectangle([(18, 16), (344, 90)], radius=10, fill=(*frame.color, 255))
    draw.text((181, 53), frame.badge, fill="white", font=_load_font(22), anchor="mm")
    draw.text((364, 14), frame.title, fill=(242, 246, 252), font=_load_font(21))
    draw.text(
        (364, 46),
        f"Person {float(row['person_dist']):.2f} m  |  S = {float(row['S']):.2f} m  |  "
        f"command: {row['mode']}  |  obstacle clearance {float(row['min_clearance']):.3f} m",
        fill=(210, 222, 238),
        font=_load_font(15),
    )
    draw.text(
        (364, 74),
        f"{frame.handoff}  |  log tick {row['tick']}, t = {float(row['t_mono']):.3f} s",
        fill=(168, 186, 210),
        font=_load_font(13),
    )

    legend = [
        ((230, 230, 230), "arm task envelope; person distance starts here"),
        (frame.color, "stop zone: envelope + S"),
        ((242, 166, 26), "slowdown zone: S + 0.50 m"),
    ]
    top = FRAME_HEIGHT - 26 * len(legend) - 16
    draw.rectangle([(12, top), (420, FRAME_HEIGHT - 12)], fill=(12, 16, 24, 190))
    for k, (color, text) in enumerate(legend):
        y = top + 8 + 26 * k
        draw.rectangle([(24, y + 5), (52, y + 11)], fill=(*color, 255))
        draw.text((62, y), text, fill=(225, 232, 242), font=_load_font(13))
    return Image.alpha_composite(img, overlay).convert("RGB")


# ---------------------------------------------------------------------------
# Frame selection & rendering
# ---------------------------------------------------------------------------

def select_keyframes(rows: list[Row]) -> list[KeyFrame]:
    """Pick the log rows to show: sweeping, halted by the person, and resumed."""
    # The planner's first turning point is the pose farthest from where it is stopped.
    running = max(_in_phase(rows, "nominal"), key=lambda r: float(r["q0"]))
    halted = _in_phase(rows, "person_inside")[-1]
    resumed = _in_phase(rows, "resumed")
    resumed_row = min(resumed, key=lambda r: float(r["q0"]))
    if (running["state"], halted["state"], resumed_row["state"]) != (RUNNING, HALTED, RUNNING):
        raise RuntimeError("person_intrusion.csv does not show run -> halt -> resume")
    trip = next(r["tick"] for r in rows if r["state"] == HALTED)
    ack = next(r["tick"] for r in rows if "HUMAN_RESET_GRANTED" in r["reasons"])
    return [
        KeyFrame(
            "01_running_safe.png", "01 / Person far away: the arm runs normally",
            running["state"], GREEN, running, "No latch",
        ),
        KeyFrame(
            "02_halted_intrusion.png", "02 / Person inside S: the arm has stopped and holds",
            halted["state"], RED, halted, f"Latched since tick {trip}, waiting for a human",
        ),
        KeyFrame(
            "03_after_human_handoff.png", "03 / After human ack and start: the arm runs again",
            f"{resumed_row['state']} (RESUMED)", GREEN, resumed_row, f"Human reset at tick {ack}",
        ),
    ]


def _robot_mask(renderer: mujoco.Renderer, model: mujoco.MjModel) -> np.ndarray:
    """Return which pixels of the current scene show the moving arm."""
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render()
    renderer.disable_segmentation_rendering()
    ids, types = segmentation[..., 0], segmentation[..., 1]
    is_geom = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    moving = np.array(
        [model.body_dofnum[model.geom_bodyid[g]] > 0 for g in range(model.ngeom)], dtype=bool
    )
    return is_geom & moving[np.where(is_geom, ids, 0)]


def render_all_frames(out_dir: Path, person: PersonMesh | None) -> list[Path]:
    """Render the keyframes and check that the arm is visible and really moved."""
    if not resolve_ur5e_scene_path()[1]:
        raise RuntimeError("Menagerie UR5e meshes are missing; run tools/setup_env.sh first")
    if person is None and out_dir.resolve() == MEDIA_DIR:
        raise ValueError(
            "Refusing to overwrite challenge/media without a person: pass --person-mesh, "
            "or --out-dir for a preview"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAMERA["lookat"]
    cam.distance = CAMERA["distance"]
    cam.azimuth = CAMERA["azimuth"]
    cam.elevation = CAMERA["elevation"]

    images: list[tuple[Path, Image.Image]] = []
    masks: list[np.ndarray] = []
    for frame in select_keyframes(_read_csv_rows(LOG_PATH)):
        model, data = build_visual_scene(frame.row, frame.color, person)
        logged_clearance = float(frame.row["min_clearance"])
        clearance = drawn_clearance(model, data)
        if abs(clearance - logged_clearance) > 1e-3:
            raise RuntimeError(
                f"{frame.filename}: drawn obstacle clearance {clearance:.6f} m differs from "
                f"CSV min_clearance {logged_clearance:.6f} m by more than 1e-3"
            )
        logged_dist = float(frame.row["person_dist"])
        dist_msg = f"logged person_dist = {logged_dist:.3f} m"
        if person is not None:
            verts = _all_person_vertices(model, data)
            rendered_dist = float(np.min(np.linalg.norm(verts[:, :2], axis=1))) - TASK_ENVELOPE_R
            if abs(rendered_dist - logged_dist) > 1e-3:
                raise RuntimeError(
                    f"{frame.filename}: rendered person_dist {rendered_dist:.6f} m differs from "
                    f"CSV person_dist {logged_dist:.6f} m by more than 1e-3"
                )
            dist_msg = (
                f"rendered person_dist = {rendered_dist:.4f} m (CSV {logged_dist:.3f} m)"
            )
        with mujoco.Renderer(model, height=SCENE_HEIGHT, width=FRAME_WIDTH) as renderer:
            renderer.update_scene(data, camera=cam)
            images.append((out_dir / frame.filename, _overlay_banner(renderer.render(), frame)))
            masks.append(_robot_mask(renderer, model))
        print(
            f"{frame.filename}: log tick {frame.row['tick']}, {dist_msg}, "
            f"drawn clearance = {clearance:.4f} m (CSV {logged_clearance:.4f} m), "
            f"arm covers {100.0 * masks[-1].mean():.1f}% of the image"
        )

    # Save only after every check passes, so a bad set never replaces a good one.
    for (first, a), (second, b) in (((1, masks[0]), (2, masks[1])), ((2, masks[1]), (3, masks[2]))):
        overlap = float(np.sum(a & b) / np.sum(a | b))
        print(f"arm silhouette overlap between frames {first} and {second}: {100.0 * overlap:.0f}%")
        if overlap > 0.6:
            raise RuntimeError(f"The arm barely moves between frames {first} and {second}")
    for path, image in images:
        image.save(path)
        print(f"Saved {path}")
    return [path for path, _ in images]


def main() -> int:
    parser = argparse.ArgumentParser(description="Render README keyframes from the replay log")
    parser.add_argument("--out-dir", type=Path, default=MEDIA_DIR)
    parser.add_argument("--person-mesh", type=Path, help="Human mesh: OBJ, STL or MSH")
    parser.add_argument("--person-texture", type=Path, help="PNG texture; needs UVs in the mesh")
    parser.add_argument("--person-height", type=float, default=None, help="Height in metres")
    parser.add_argument("--person-up", choices=("y", "z"), default="z", help="Mesh up axis")
    parser.add_argument("--person-yaw-deg", type=float, default=None, help="Turn about vertical")
    parser.add_argument(
        "--bundled-person",
        action="store_true",
        help="Use bundled Delivery_Male_01 model under challenge/assets/person",
    )
    parser.add_argument(
        "--no-person",
        action="store_true",
        help="Render floor-marker preview without a human model",
    )
    args = parser.parse_args()

    person: PersonMesh | None = None
    try:
        if args.person_mesh is not None:
            person = PersonMesh(
                path=args.person_mesh,
                height_m=1.75 if args.person_height is None else args.person_height,
                up_axis=args.person_up,
                yaw_deg=0.0 if args.person_yaw_deg is None else args.person_yaw_deg,
                texture=args.person_texture,
            )
        elif not args.no_person and (args.bundled_person or bundled_person_available()):
            person = load_bundled_person(
                height_m=BUNDLED_PERSON_HEIGHT_M if args.person_height is None else args.person_height,
                yaw_deg=args.person_yaw_deg,
            )
        render_all_frames(args.out_dir, person)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
