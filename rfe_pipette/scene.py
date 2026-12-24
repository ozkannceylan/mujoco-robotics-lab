"""UR5e pipette scene.

The arm is the MuJoCo Menagerie UR5e (BSD-3-Clause, meshes and MJCF under
``models/universal_robots_ur5e/``). Position actuators from that file are
replaced with joint-torque motors so the Cartesian impedance controller
keeps the same joint-space contract. A pipette is fixed to the flange at
the Menagerie ``attachment_site`` frame, whose +Z axis is the tool axis
(world −Z at the published home keyframe).

Labware sits on a bench in front of the base, in the arm's reachable
volume. XY of the plate, rack, and reservoir can shift per trial.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import mujoco

MODEL_DIR = Path(__file__).resolve().parent / "models" / "universal_robots_ur5e"
UR5E_XML = MODEL_DIR / "ur5e.xml"

PITCH_M = 0.009
# Menagerie home reaches toward +Y. Keep the plate in that volume.
PLATE_POS = np.array([0.00, 0.50, 0.0])
RACK_POS = np.array([-0.22, 0.34, 0.0])
RESERVOIR_POS = np.array([0.22, 0.36, 0.0])
NOMINAL_BODY_POS = {
    "plate": PLATE_POS.copy(),
    "rack": RACK_POS.copy(),
    "reservoir": RESERVOIR_POS.copy(),
}

# Clearance from the labware site up to the tip site.
TRAVEL_CLEARANCE_M = 0.145
ACTION_CLEARANCE_M = {
    "well": 0.008,
    "reservoir": 0.010,
    "tip": 0.006,
    "drop": 0.012,
}

ROWS = "ABCDEFGH"
# Published Menagerie home keyframe. Elbow-up, tool axis down.
READY_SEED = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
HOVER_XYZ = np.array([0.00, 0.45, 0.24])

# UR5e max joint torques: 150 Nm on the first three joints, 28 Nm on the wrists.
TORQUE_LIMITS = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0])
_JOINTS = (
    ("shoulder_pan_joint", 150.0),
    ("shoulder_lift_joint", 150.0),
    ("elbow_joint", 150.0),
    ("wrist_1_joint", 28.0),
    ("wrist_2_joint", 28.0),
    ("wrist_3_joint", 28.0),
)
# attachment_site quat="-1 1 0 0", normalized. +Z leaves the flange.
_TOOL_QUAT = np.array([-0.7071067811865476, 0.7071067811865476, 0.0, 0.0])


def well_local(row_index: int, col_index: int) -> np.ndarray:
    """Local XYZ of a well site. Row 0 is A, column 0 is column 1."""
    return np.array(
        [
            -0.0495 + col_index * PITCH_M,
            0.0315 - row_index * PITCH_M,
            0.020,
        ]
    )


def _site(body, **kwargs) -> None:
    """Sites are frames for the controller, not decorations."""
    kwargs.setdefault("group", 4)
    kwargs.setdefault("rgba", [0.0, 0.0, 0.0, 0.0])
    body.add_site(**kwargs)


def _capsule(
    body,
    name: str,
    radius: float,
    z0: float,
    z1: float,
    rgba: list[float],
    *,
    collide: bool = True,
) -> None:
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[radius, 0.01, 0.0],
        fromto=[0.0, 0.0, z0, 0.0, 0.0, z1],
        rgba=rgba,
        contype=1 if collide else 0,
        conaffinity=1 if collide else 0,
    )


def _torque_actuators(spec: mujoco.MjSpec) -> None:
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    for joint_name, torque in _JOINTS:
        spec.add_actuator(
            name=f"motor_{joint_name}",
            target=joint_name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            dyntype=mujoco.mjtDyn.mjDYN_NONE,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            biastype=mujoco.mjtBias.mjBIAS_NONE,
            gear=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            forcerange=[-torque, torque],
            ctrllimited=True,
            ctrlrange=[-torque, torque],
            gainprm=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
    for joint in spec.joints:
        joint.damping[:] = 1.5


# Procedural tool stack matching the flange kinematics: camera mount at tool0 -26.5 mm,
# F/T sensor at tool0, pipette holder 24.5 mm further out.
HANDE_Z = 0.0245
FINGER_Q = 0.0103  # jaw travel reference for the 28 mm pipette body
PIPETTE_Z0 = 0.1605  # pipette body starts just below the holder housing
BASLER_HFOV = 0.8718
BASLER_SIZE = (1152, 1024)
BASLER_SENSOR = (0.02174, 0.0, 0.0145)
CAMERAS = {
    # name: (xyz, rpy) of camera_link in the camera-mount frame
    "center": ((0.0, -0.1077, -0.00719), (0.0, -1.3089963, 1.57079623)),
    "left": ((-0.09326, -0.053843, -0.007188), (0.0, -1.3089963, 0.523599027)),
    "right": ((0.09326, -0.053843, -0.007188), (0.0, -1.3089963, 2.61799343)),
}
WRIST_CAMERA = "wrist_center"


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _quat(matrix: np.ndarray) -> list[float]:
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(matrix, dtype=float).reshape(9))
    return out.tolist()


def _inertial(body, mass: float, pos, radius: float, length: float) -> None:
    ixx = mass * (3 * radius**2 + length**2) / 12.0
    izz = 0.5 * mass * radius**2
    body.mass = mass
    body.ipos = list(pos)
    body.inertia = [ixx, ixx, izz]
    body.explicitinertial = True


def _visual_geom(body, name: str, kind, size, pos, rgba, quat=(1, 0, 0, 0)) -> None:
    """Visual-only primitive geom for the procedural tool stack."""
    body.add_geom(
        name=name,
        type=kind,
        size=list(size),
        pos=list(pos),
        quat=list(quat),
        rgba=list(rgba),
        group=2,
        contype=0,
        conaffinity=0,
        density=0.0,
        mass=0.0,
    )


def _collider(body, name: str, kind, size, pos, quat=(1, 0, 0, 0)) -> None:
    """Collision primitive for the procedural tool stack. Group 3 is hidden."""
    body.add_geom(
        name=name,
        type=kind,
        size=list(size),
        pos=list(pos),
        quat=list(quat),
        rgba=[0.9, 0.2, 0.2, 0.3],
        group=3,
        contype=1,
        conaffinity=1,
    )


def _add_gripper_stack(spec: mujoco.MjSpec, tool0) -> None:
    """Procedural camera mount, F/T sensor, three wrist cameras, and two-jaw pipette holder.

    Built solely from MuJoCo primitives (cylinders, boxes, capsules) with no
    external meshes and no extra joints.
    """
    cyl, box, cap = (
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
    )
    mount = tool0.add_body(name="cam_mount", pos=[0.0, 0.0, -0.0265])
    _inertial(mount, 0.15, [0, 0, 0.01], 0.06, 0.02)
    _visual_geom(mount, "cam_mount_plate", cyl, [0.060, 0.005, 0], [0, 0, 0.0215], [0.20, 0.22, 0.25, 1.0])
    _visual_geom(mount, "cam_mount_ring", cyl, [0.072, 0.003, 0], [0, 0, 0.0215], [0.14, 0.16, 0.18, 1.0])
    _collider(mount, "cam_mount_collider", cyl, [0.06, 0.005, 0], [0, 0, 0.0215])

    ft_sensor = tool0.add_body(name="ft_sensor", pos=[0.0, 0.0, 0.0])
    _inertial(ft_sensor, 0.22, [0, 0, 0.0127], 0.0415, 0.0254)
    _visual_geom(ft_sensor, "ft_sensor_visual", cyl, [0.0415, 0.0127, 0], [0, 0, 0.0127], [0.52, 0.55, 0.60, 1.0])
    _visual_geom(ft_sensor, "ft_sensor_band", cyl, [0.0422, 0.0025, 0], [0, 0, 0.0127], [0.18, 0.20, 0.22, 1.0])
    _collider(ft_sensor, "ft_sensor_collider", cyl, [0.041519, 0.0127, 0], [0, 0, 0.012699])

    lens_quat = _quat(_rpy_matrix(0, 1.5708, 0))
    for name, (xyz, rpy) in CAMERAS.items():
        mount.add_geom(
            name=f"cam_mount_arm_{name}",
            type=cap,
            size=[0.006, 0.01, 0.0],
            fromto=[0.0, 0.0, 0.0215, float(xyz[0]) * 0.88, float(xyz[1]) * 0.88, 0.012],
            rgba=[0.18, 0.20, 0.23, 1.0],
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
        )
        cam = mount.add_body(name=f"{name}_camera_link", pos=list(xyz), quat=_quat(_rpy_matrix(*rpy)))
        _inertial(cam, 0.06, [0.01, 0, 0.0145], 0.015, 0.05)
        _visual_geom(cam, f"{name}_cam_body_visual", box, [0.02415, 0.0145, 0.0145], [0.00255, 0, 0.0145], [0.16, 0.18, 0.22, 1.0])
        _visual_geom(cam, f"{name}_cam_lens_visual", cyl, [0.0156, 0.0216, 0], [0.04833, 0, 0.0145], [0.09, 0.10, 0.12, 1.0], lens_quat)
        _collider(cam, f"{name}_cam_body", box, [0.02415, 0.0145, 0.0145], [0.00255, 0, 0.0145])
        _collider(cam, f"{name}_cam_lens", cyl, [0.015631, 0.02163, 0], [0.04833, 0, 0.0145], lens_quat)
        # Optical frame: +x right, +y up (ROS +z), looks along link +x.
        cam.add_camera(
            name=f"wrist_{name}",
            pos=list(BASLER_SENSOR),
            xyaxes=[0, -1, 0, 0, 0, 1],
            fovy=float(np.degrees(2 * np.arctan(np.tan(BASLER_HFOV / 2) * BASLER_SIZE[1] / BASLER_SIZE[0]))),
        )

    holder = tool0.add_body(name="pipette_holder", pos=[0.0, 0.0, HANDE_Z])
    _inertial(holder, 0.78, [0, 0, 0.06], 0.038, 0.12)
    _visual_geom(holder, "pipette_holder_flange_visual", cyl, [0.043, 0.006, 0], [0, 0, 0.006], [0.22, 0.24, 0.27, 1.0])
    _visual_geom(holder, "pipette_holder_body_visual", cyl, [0.038, 0.05655, 0], [0, 0, 0.06855], [0.28, 0.30, 0.34, 1.0])
    _visual_geom(holder, "pipette_holder_collar_visual", cyl, [0.039, 0.006, 0], [0, 0, 0.119], [0.55, 0.58, 0.62, 1.0])
    _collider(holder, "pipette_holder_body", cyl, [0.038, 0.05655, 0], [0, 0, 0.06855])
    _collider(holder, "pipette_holder_flange", cyl, [0.043, 0.006, 0], [0, 0, 0.006])
    for side, sign in (("l", 1.0), ("r", -1.0)):
        # Two fixed jaws clasping the 28 mm pipette body (inner faces at +/-14 mm).
        finger = holder.add_body(name=f"holder_finger_{side}", pos=[sign * 0.0185, 0.0, 0.158])
        _inertial(finger, 0.05, [0.0, 0.0, 0.0], 0.01, 0.06)
        _visual_geom(finger, f"holder_finger_{side}_jaw_visual", box, [0.0045, 0.0105, 0.024], [0.0, 0.0, 0.0], [0.18, 0.20, 0.23, 1.0])
        _visual_geom(finger, f"holder_finger_{side}_base_visual", box, [0.011, 0.009, 0.005], [sign * 0.0025, 0.0, -0.028], [0.52, 0.55, 0.60, 1.0])
        _visual_geom(finger, f"holder_finger_{side}_pad_visual", box, [0.001, 0.0095, 0.015], [-sign * 0.004, 0.0, 0.006], [0.10, 0.11, 0.13, 1.0])
        _collider(finger, f"holder_finger_{side}_jaw", box, [0.0045, 0.0105, 0.024], [0.0, 0.0, 0.0])
        _collider(finger, f"holder_finger_{side}_base", box, [0.011, 0.009, 0.005], [sign * 0.0025, 0.0, -0.028])


def _add_pipette(spec: mujoco.MjSpec, gripper: bool = True) -> None:
    wrist = spec.body("wrist_3_link")
    tool0 = wrist.add_body(name="tool0", pos=[0.0, 0.1, 0.0], quat=_TOOL_QUAT.tolist())
    if gripper:
        _add_gripper_stack(spec, tool0)
        pipette = tool0.add_body(name="pipette", pos=[0.0, 0.0, PIPETTE_Z0])
    else:
        pipette = tool0.add_body(name="pipette", pos=[0.0, 0.0, 0.0])
        # Collar overlaps the flange mesh so the tool reads as bolted on, not floating.
        _capsule(pipette, "pipette_collar", 0.018, -0.006, 0.014, [0.62, 0.64, 0.66, 1.0])
        _capsule(pipette, "pipette_plunger", 0.005, -0.018, 0.010, [0.82, 0.83, 0.85, 1.0], collide=False)
    _capsule(pipette, "pipette_body", 0.014, 0.006, 0.062, [0.10, 0.16, 0.30, 1.0])
    _capsule(pipette, "pipette_shaft", 0.0055, 0.052, 0.118, [0.18, 0.20, 0.22, 1.0])
    _capsule(pipette, "pipette_ejector", 0.0085, 0.100, 0.122, [0.12, 0.13, 0.15, 1.0])
    _capsule(pipette, "pipette_tip", 0.0034, 0.114, 0.160, [0.96, 0.78, 0.18, 1.0])
    # Liquid drawn into the tip, drawn only while the ledger holds volume.
    _capsule(pipette, "pipette_tip_liquid", 0.0038, 0.124, 0.156, [0.10, 0.55, 0.95, 0.0], collide=False)
    _site(pipette, name="tip", pos=[0.0, 0.0, 0.164], size=[0.003, 0.0, 0.0], zaxis=[0.0, 0.0, 1.0])


def _add_lab(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    world.add_light(
        pos=[1.1, -0.4, 1.8],
        dir=[-0.45, 0.55, -1.0],
        diffuse=[0.90, 0.88, 0.84],
        specular=[0.25, 0.25, 0.25],
        castshadow=True,
    )
    world.add_light(
        pos=[-0.9, 1.3, 1.4],
        dir=[0.35, -0.55, -0.9],
        diffuse=[0.40, 0.46, 0.55],
        specular=[0.05, 0.05, 0.05],
        castshadow=False,
    )
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.30, -0.76],
        size=[3.0, 3.0, 0.1],
        rgba=[0.72, 0.73, 0.75, 1.0],
        contype=0,
        conaffinity=0,
    )
    world.add_geom(
        name="bench",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.30, -0.022],
        size=[0.70, 0.52, 0.022],
        rgba=[0.66, 0.65, 0.62, 1.0],
    )
    # A slightly darker front edge so the top reads as a slab, not a plane.
    world.add_geom(
        name="bench_edge",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.81, -0.018],
        size=[0.70, 0.012, 0.028],
        rgba=[0.55, 0.54, 0.50, 1.0],
        contype=0,
        conaffinity=0,
    )
    for index, (x, y) in enumerate(((-0.58, -0.12), (0.58, -0.12), (-0.58, 0.70), (0.58, 0.70))):
        world.add_geom(
            name=f"bench_leg_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, -0.40],
            size=[0.028, 0.028, 0.36],
            rgba=[0.42, 0.43, 0.45, 1.0],
            contype=0,
            conaffinity=0,
        )

    plate = world.add_body(name="plate", pos=PLATE_POS.tolist())
    plate.add_geom(
        name="plate_skirt",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.004],
        size=[0.067, 0.046, 0.004],
        rgba=[0.55, 0.58, 0.62, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Collision slab only. Group 3 is hidden; the visible plate is the recess grid below.
    plate.add_geom(
        name="plate_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.008],
        size=[0.0639, 0.0427, 0.004],
        rgba=[0.93, 0.94, 0.96, 1.0],
        group=3,
    )
    plate.add_geom(
        name="plate_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0055],
        size=[0.060, 0.040, 0.0012],
        rgba=[0.78, 0.80, 0.83, 1.0],
        contype=0,
        conaffinity=0,
    )
    for index in range(11):
        x = -0.045 + index * PITCH_M
        plate.add_geom(
            name=f"plate_wall_x_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, 0.0, 0.0102],
            size=[0.00085, 0.036, 0.0032],
            rgba=[0.90, 0.91, 0.93, 1.0],
            contype=0,
            conaffinity=0,
        )
    for index in range(7):
        y = 0.027 - index * PITCH_M
        plate.add_geom(
            name=f"plate_wall_y_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, y, 0.0102],
            size=[0.054, 0.00085, 0.0032],
            rgba=[0.90, 0.91, 0.93, 1.0],
            contype=0,
            conaffinity=0,
        )
    for name, pos, size in (
        ("plate_rim_y0", [0.0, -0.042, 0.010], [0.066, 0.0032, 0.004]),
        ("plate_rim_y1", [0.0, 0.042, 0.010], [0.066, 0.0032, 0.004]),
        ("plate_rim_x0", [-0.063, 0.0, 0.010], [0.0032, 0.039, 0.004]),
        ("plate_rim_x1", [0.063, 0.0, 0.010], [0.0032, 0.039, 0.004]),
    ):
        plate.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=[0.62, 0.65, 0.69, 1.0],
            contype=0,
            conaffinity=0,
        )
    for row_index, row in enumerate(ROWS):
        for col_index in range(12):
            local = well_local(row_index, col_index)
            name = f"{row}{col_index + 1}"
            _site(plate, name=f"well_{name}", pos=local.tolist(), size=[0.002, 0.0, 0.0])
            # Dark floor of the pocket, below the grid walls, so the well reads as a hole.
            plate.add_geom(
                name=f"cup_{name}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[float(local[0]), float(local[1]), 0.0066],
                size=[0.00315, 0.0007, 0.0],
                rgba=[0.05, 0.06, 0.08, 1.0],
                contype=0,
                conaffinity=0,
            )
            if row == "A" and col_index < 6:
                plate.add_geom(
                    name=f"liquid_{name}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[float(local[0]), float(local[1]), 0.008],
                    size=[0.0029, 0.0005, 0.0],
                    rgba=[0.55, 0.75, 0.92, 0.0],
                    contype=0,
                    conaffinity=0,
                )

    rack = world.add_body(name="rack", pos=RACK_POS.tolist())
    rack.add_geom(
        name="rack_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.008],
        size=[0.055, 0.028, 0.008],
        rgba=[0.95, 0.78, 0.18, 1.0],
    )
    rack.add_geom(
        name="rack_insert",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.016],
        size=[0.050, 0.022, 0.0015],
        rgba=[0.55, 0.42, 0.12, 1.0],
        contype=0,
        conaffinity=0,
    )
    for index in range(8):
        x = -0.0315 + index * PITCH_M
        rack.add_geom(
            name=f"tip_post_{index + 1}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.0024, 0.008, 0.0],
            fromto=[x, 0.0, 0.017, x, 0.0, 0.034],
            rgba=[0.98, 0.90, 0.40, 1.0],
            contype=0,
            conaffinity=0,
        )
        rack.add_geom(
            name=f"tip_point_{index + 1}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.00115, 0.008, 0.0],
            fromto=[x, 0.0, 0.032, x, 0.0, 0.050],
            rgba=[0.96, 0.84, 0.22, 1.0],
            contype=0,
            conaffinity=0,
        )
        _site(rack, name=f"tip_T{index + 1}", pos=[x, 0.0, 0.054], size=[0.002, 0.0, 0.0])
    rack.add_geom(
        name="waste",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.064, 0.014],
        size=[0.016, 0.014, 0.0],
        rgba=[0.32, 0.34, 0.37, 1.0],
    )
    _site(rack, name="drop", pos=[0.0, 0.064, 0.032], size=[0.003, 0.0, 0.0])

    reservoir = world.add_body(name="reservoir", pos=RESERVOIR_POS.tolist())
    # Open reagent tray: floor, four walls, liquid sitting in the well.
    reservoir.add_geom(
        name="reservoir_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.003],
        size=[0.055, 0.034, 0.003],
        rgba=[0.12, 0.28, 0.52, 1.0],
    )
    for name, pos, size in (
        ("reservoir_wall_x0", [-0.052, 0.0, 0.012], [0.003, 0.034, 0.009]),
        ("reservoir_wall_x1", [0.052, 0.0, 0.012], [0.003, 0.034, 0.009]),
        ("reservoir_wall_y0", [0.0, -0.031, 0.012], [0.049, 0.003, 0.009]),
        ("reservoir_wall_y1", [0.0, 0.031, 0.012], [0.049, 0.003, 0.009]),
    ):
        reservoir.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=[0.18, 0.40, 0.70, 1.0],
        )
    reservoir.add_geom(
        name="reservoir_liquid",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.013],
        size=[0.046, 0.025, 0.007],
        rgba=[0.25, 0.62, 0.92, 0.95],
        contype=0,
        conaffinity=0,
    )
    _site(reservoir, name="reservoir", pos=[0.0, 0.0, 0.028], size=[0.004, 0.0, 0.0])


def _visual(spec: mujoco.MjSpec) -> None:
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.headlight.ambient[:] = [0.35, 0.35, 0.36]
    spec.visual.headlight.diffuse[:] = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular[:] = [0.20, 0.20, 0.20]
    spec.visual.rgba.haze[:] = [0.84, 0.87, 0.90, 1.0]
    spec.add_texture(
        name="lab_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.86, 0.92],
        rgb2=[0.38, 0.46, 0.56],
        width=512,
        height=3072,
    )


def build_scene_spec(gripper: bool = True) -> mujoco.MjSpec:
    """Build the UR5e + pipette + lab MjSpec before compilation."""
    if not UR5E_XML.is_file():
        raise FileNotFoundError(f"UR5e model missing: {UR5E_XML}")
    spec = mujoco.MjSpec.from_file(str(UR5E_XML))
    _torque_actuators(spec)
    _add_pipette(spec, gripper)
    _add_lab(spec)
    _visual(spec)
    return spec


def load_scene(gripper: bool = True) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """UR5e + pipette. ``gripper`` mounts the procedural pipette holder, F/T sensor, camera mount and cameras."""
    spec = build_scene_spec(gripper)
    model = spec.compile()
    if gripper:
        # Clip at 0.07 m so the camera view clears the front of its own lens barrel.
        model.vis.map.znear = 0.07 / float(model.stat.extent)
    data = mujoco.MjData(model)
    return model, data


def site_id(model: mujoco.MjModel, name: str) -> int:
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if index < 0:
        raise KeyError(name)
    return index


def geom_id(model: mujoco.MjModel, name: str) -> int:
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if index < 0:
        raise KeyError(name)
    return index


def robot_geom_ids(model: mujoco.MjModel) -> set[int]:
    """Collision geoms on the UR5e kinematic chain, including the pipette."""
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    if root < 0:
        raise KeyError("base")
    bodies: set[int] = set()
    for body in range(model.nbody):
        parent = body
        while parent != 0:
            if parent == root:
                bodies.add(body)
                break
            parent = int(model.body_parentid[parent])
    ids = {
        geom
        for geom in range(model.ngeom)
        if int(model.geom_bodyid[geom]) in bodies and int(model.geom_contype[geom]) != 0
    }
    if not ids:
        raise RuntimeError("UR5e model has no collision geoms")
    return ids


def labware_target_name(target: str) -> str:
    if target == "reservoir":
        return "reservoir"
    if target == "drop":
        return "drop"
    if target.startswith("T"):
        return f"tip_{target}"
    return f"well_{target}"


def target_kind(target: str) -> str:
    if target == "reservoir":
        return "reservoir"
    if target == "drop":
        return "drop"
    if target.startswith("T"):
        return "tip"
    return "well"


def site_xyz(data: mujoco.MjData, model: mujoco.MjModel, target: str) -> np.ndarray:
    return data.site_xpos[site_id(model, labware_target_name(target))].copy()


def pose_above(site_xyz: np.ndarray, kind: str, level: str) -> np.ndarray:
    clearance = TRAVEL_CLEARANCE_M if level == "travel" else ACTION_CLEARANCE_M[kind]
    return np.array([site_xyz[0], site_xyz[1], site_xyz[2] + clearance])


def randomize_labware(model: mujoco.MjModel, rng: np.random.Generator, amplitude_m: float) -> dict:
    """Set plate, rack, and reservoir XY from the nominal pose plus uniform noise."""
    offsets: dict[str, list[float]] = {}
    for name, nominal in NOMINAL_BODY_POS.items():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        dx = float(rng.uniform(-amplitude_m, amplitude_m)) if amplitude_m else 0.0
        dy = float(rng.uniform(-amplitude_m, amplitude_m)) if amplitude_m else 0.0
        model.body_pos[body, 0] = nominal[0] + dx
        model.body_pos[body, 1] = nominal[1] + dy
        model.body_pos[body, 2] = nominal[2]
        offsets[name] = [dx, dy]
    return offsets


def set_tip_visible(model: mujoco.MjModel, visible: bool) -> None:
    geom = geom_id(model, "pipette_tip")
    model.geom_rgba[geom, 3] = 1.0 if visible else 0.0
    if not visible:
        set_tip_liquid(model, 0.0)


def set_tip_liquid(model: mujoco.MjModel, volume_ul: float) -> None:
    """Show the liquid column inside the tip while the tip holds volume."""
    geom = geom_id(model, "pipette_tip_liquid")
    model.geom_rgba[geom, 3] = 0.95 if volume_ul > 0.5 else 0.0


def set_liquids(model: mujoco.MjModel, wells: dict) -> None:
    """Set the liquid column inside each row-A well from the volume ledger.

    The column sits on the recess floor. 100 µL fills most of the pocket;
    200 µL stands higher, still inside the grid.
    """
    floor_z = 0.0074
    for col in range(1, 7):
        name = f"A{col}"
        geom = geom_id(model, f"liquid_{name}")
        volume = float(wells[name]["volume_ul"])
        conc = float(wells[name]["concentration"])
        local = well_local(0, col - 1)
        model.geom_pos[geom, 0] = local[0]
        model.geom_pos[geom, 1] = local[1]
        if volume < 1.0:
            model.geom_rgba[geom, 3] = 0.0
            model.geom_size[geom, 0] = 0.0029
            model.geom_size[geom, 1] = 0.0003
            model.geom_pos[geom, 2] = floor_z
            continue
        half_h = 0.0009 + 0.0026 * min(volume / 100.0, 2.0)
        model.geom_size[geom, 0] = 0.0029
        model.geom_size[geom, 1] = half_h
        model.geom_pos[geom, 2] = floor_z + half_h
        # Diluent is pale; stock concentration deepens the blue.
        model.geom_rgba[geom, 0] = 0.35 - 0.22 * conc
        model.geom_rgba[geom, 1] = 0.78 - 0.40 * conc
        model.geom_rgba[geom, 2] = 0.95 - 0.20 * conc
        model.geom_rgba[geom, 3] = 0.95


def set_reservoir(model: mujoco.MjModel, volume_ul: float) -> None:
    """Drop the reservoir meniscus so a 200 µL aspirate is visible.

    The ledger keeps the real microlitres (50 mL stock). A 200 µL removal
    is 0.4% of that stock, which would not read on camera, so the drawn
    column falls 6 mm per 200 µL taken out.
    """
    from rfe_pipette.protocol import RESERVOIR_INIT_UL

    geom = geom_id(model, "reservoir_liquid")
    removed = max(0.0, float(RESERVOIR_INIT_UL) - float(volume_ul))
    drop = min(0.012, removed / 200.0 * 0.008)
    half = max(0.0015, 0.006 - 0.5 * drop)
    bottom = 0.006
    model.geom_size[geom, 0] = 0.046
    model.geom_size[geom, 1] = 0.025
    model.geom_size[geom, 2] = half
    model.geom_pos[geom, 2] = bottom + half
