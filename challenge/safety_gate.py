"""Pre-action physical AI safety gate wrapping UR5e constraints and MuJoCo monitoring.

Architecture:
  - Wraps ``lab-2-Ur5e-robotics-lab/src/b3_constraints.py`` for joint limits,
    velocity scaling, torque saturation, and Pinocchio self-collision checking.
  - Uses ``ObstacleMonitor`` with the ``"mjspec_fallback"`` backend (bare UR5e +
    ``lab4_common.OBSTACLES`` + ``TABLE_SPEC`` + ``mujoco.mj_geomDistance``) or,
    on request, the ``"lab4"`` backend (UR5e with a Robotiq 2F-85 attached).
  - Enforces an ISO 13855-style protective separation distance ``S``, a
    monotonic-clock sensor watchdog, stopping-distance look-ahead for obstacles,
    self-collision and joint limits, single-expression command output with a
    mandatory ``ELSE`` hold branch, and latched rising-edge human handoff/reset.

Run self-test:
    .venv/bin/python challenge/safety_gate.py --selftest
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
import pinocchio as pin

# ---------------------------------------------------------------------------
# Path & Import Discipline (sys.path.append only; b3_constraints imported first)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAB2_DIR = PROJECT_ROOT / "lab-2-Ur5e-robotics-lab"
LAB2_SRC_DIR = LAB2_DIR / "src"
LAB2_MODELS_DIR = LAB2_DIR / "models"
LAB4_SRC_DIR = PROJECT_ROOT / "lab-4-motion-planning" / "src"

MENAGERIE_UR5E_XML = LAB2_MODELS_DIR / "mujoco_menagerie" / "universal_robots_ur5e" / "ur5e.xml"
LAB_SCENE_XML = LAB2_MODELS_DIR / "lab_scene.xml"
FALLBACK_UR5E_XML = LAB2_MODELS_DIR / "ur5e.xml"
ROBOTIQ_2F85_XML = LAB2_MODELS_DIR / "mujoco_menagerie" / "robotiq_2f85" / "2f85.xml"

if str(LAB2_SRC_DIR) not in sys.path:
    sys.path.append(str(LAB2_SRC_DIR))

import b3_constraints  # noqa: E402
import ur5e_common  # noqa: E402


def _require_module_from(module_name: str, src_dir: Path) -> None:
    """Fail loudly (also under ``python -O``) if a same-named module was picked up."""
    module_file = getattr(sys.modules[module_name], "__file__", None)
    if module_file is None or not Path(module_file).resolve().is_relative_to(src_dir.resolve()):
        raise ImportError(f"{module_name} resolved to {module_file}, expected it under {src_dir}")


_require_module_from("b3_constraints", LAB2_SRC_DIR)
_require_module_from("ur5e_common", LAB2_SRC_DIR)

if str(LAB4_SRC_DIR) not in sys.path:
    sys.path.append(str(LAB4_SRC_DIR))

from lab4_common import OBSTACLES, TABLE_SPEC, ObstacleSpec  # noqa: E402

# lab4_common prepends other labs' src/ directories, so check again after it.
_require_module_from("ur5e_common", LAB2_SRC_DIR)
_require_module_from("lab4_common", LAB4_SRC_DIR)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_JOINTS: int = ur5e_common.NUM_JOINTS
Q_HOME: np.ndarray = ur5e_common.Q_HOME.copy()
JOINT_LIMITS_LOWER: np.ndarray = ur5e_common.JOINT_LIMITS_LOWER.copy()
JOINT_LIMITS_UPPER: np.ndarray = ur5e_common.JOINT_LIMITS_UPPER.copy()
VELOCITY_LIMITS: np.ndarray = ur5e_common.VELOCITY_LIMITS.copy()
TORQUE_LIMITS: np.ndarray = ur5e_common.TORQUE_LIMITS.copy()

# Menagerie UR5e position-servo gains (size3: 2000/400, size1: 500/100)
DEFAULT_SERVO_KP = np.array([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0], dtype=float)
DEFAULT_SERVO_KD = np.array([400.0, 400.0, 400.0, 100.0, 100.0, 100.0], dtype=float)
DEFAULT_MOTOR_KP = np.array([200.0, 200.0, 200.0, 50.0, 50.0, 50.0], dtype=float)
DEFAULT_MOTOR_KD = np.array([40.0, 40.0, 40.0, 12.0, 12.0, 12.0], dtype=float)

# Demo credential only. A shared constant is not authentication; a real device
# must take this input from a hard-wired button or a cryptographic challenge.
DEMO_OPERATOR_TOKEN = "HUMAN_OP_VALID"


class GateState(str, Enum):
    """Safety gate finite-state machine states."""

    READY = "READY"
    RUNNING = "RUNNING"
    WARNING_SLOWDOWN = "WARNING_SLOWDOWN"
    HALTED_WAIT_HUMAN = "HALTED_WAIT_HUMAN"


# ---------------------------------------------------------------------------
# Model Selection & Pinocchio Gravity Helper
# ---------------------------------------------------------------------------

def resolve_ur5e_scene_path() -> tuple[Path, bool]:
    """Return canonical scene path and whether Menagerie meshes are available."""
    if LAB_SCENE_XML.exists() and MENAGERIE_UR5E_XML.exists():
        return LAB_SCENE_XML, True
    return FALLBACK_UR5E_XML, False


def detect_model_kind(mj_model: mujoco.MjModel) -> str:
    """Detect whether MuJoCo actuators are position servos or direct torque motors."""
    if mj_model.nu >= NUM_JOINTS and np.any(mj_model.actuator_biasprm[:NUM_JOINTS, 1] < -1.0):
        return "servo"
    return "motor"


def extract_servo_gains(mj_model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-joint Kp and Kd from Menagerie-style general actuators."""
    if mj_model.nu < NUM_JOINTS:
        return DEFAULT_SERVO_KP.copy(), DEFAULT_SERVO_KD.copy()
    kp = np.maximum(np.abs(mj_model.actuator_gainprm[:NUM_JOINTS, 0]), 1.0)
    kd = np.maximum(np.abs(mj_model.actuator_biasprm[:NUM_JOINTS, 2]), 1.0)
    return kp.astype(float), kd.astype(float)


class _PinocchioHelper:
    """Cached Pinocchio model for gravity and self-collision.

    ``b3_constraints.check_self_collision`` re-parses the URDF from disk on every
    call, which has no place inside a 500 Hz safety loop. ``self_collision_distance``
    computes the same non-adjacent link-frame distance from the cached model; the
    test suite cross-checks it against ``b3_constraints.self_collision_score``.
    """

    def __init__(self) -> None:
        self.model, self.data, _ = ur5e_common.load_pinocchio_model()
        self._zero_v = np.zeros(self.model.nv, dtype=float)

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """Compute generalized gravity torque g(q) via Pinocchio RNEA."""
        q_arr = np.asarray(q, dtype=float).reshape(NUM_JOINTS)
        return np.asarray(
            pin.rnea(self.model, self.data, q_arr, self._zero_v, self._zero_v),
            dtype=float,
        ).copy()

    def self_collision_distance(self, q: np.ndarray) -> float:
        """Return the minimum distance (m) between non-adjacent link frames."""
        pin.forwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
        points = [self.data.oMi[i].translation for i in range(1, self.model.njoints)]
        return min(
            float(np.linalg.norm(points[j] - points[i]))
            for i in range(len(points))
            for j in range(i + 2, len(points))
        )


# ---------------------------------------------------------------------------
# ObstacleMonitor
# ---------------------------------------------------------------------------

class ObstacleMonitor:
    """Environment obstacle clearance monitor with lab4 and MjSpec fallback backends.

    ``"mjspec_fallback"`` (the default) models the bare UR5e from
    ``MjSpec`` + ``lab4_common.OBSTACLES`` + ``TABLE_SPEC`` + ``mj_geomDistance``.
    ``"lab4"`` wraps ``CollisionChecker``, whose robot carries a Robotiq 2F-85.

    The backend is never auto-selected from the files on disk: which geometry is
    being protected is a safety parameter and must match the robot being driven.

    ``"mjspec_fallback"`` always monitors the floor as well, for the links that can
    reach it (forearm outwards). ``"lab4"`` has no floor geometry.
    """

    def __init__(
        self,
        backend: str = "mjspec_fallback",
        obstacle_specs: tuple[ObstacleSpec, ...] | None = None,
        include_table: bool = False,
        scene_path: Path | None = None,
    ) -> None:
        self.obstacle_specs = tuple(OBSTACLES if obstacle_specs is None else obstacle_specs)
        self.include_table = bool(include_table)

        if backend not in ("lab4", "mjspec_fallback"):
            raise ValueError(f"Unknown ObstacleMonitor backend: {backend!r}")
        if backend == "lab4" and not ROBOTIQ_2F85_XML.exists():
            raise RuntimeError(
                f"Requested 'lab4' obstacle backend, but {ROBOTIQ_2F85_XML} is missing."
            )

        self.backend_name: str = backend
        self._checker: Any = None
        self._mj_model: mujoco.MjModel | None = None
        self._mj_data: mujoco.MjData | None = None
        self._robot_geoms: list[int] = []
        self._obstacle_geoms: list[int] = []
        self._table_geoms: list[int] = []
        self._floor_geoms: list[int] = []
        self._floor_robot_geoms: list[int] = []
        self._fromto = np.zeros(6, dtype=float)

        if self.backend_name == "lab4":
            from collision_checker import CollisionChecker  # noqa: E402

            _require_module_from("collision_checker", LAB4_SRC_DIR)
            self._checker = CollisionChecker(
                obstacle_specs=self.obstacle_specs,
                include_table=self.include_table,
            )
            self.scene_path = LAB_SCENE_XML
        else:
            if scene_path is not None:
                chosen_path = Path(scene_path)
            else:
                chosen_path, _ = resolve_ur5e_scene_path()
            self.scene_path = chosen_path
            self._init_mjspec_fallback(chosen_path)

    def _init_mjspec_fallback(self, scene_path: Path) -> None:
        """Compile an MjSpec combining the UR5e scene with TABLE_SPEC and OBSTACLES."""
        spec = mujoco.MjSpec.from_file(str(scene_path))
        existing_bodies = {b.name for b in spec.bodies}
        clashes = sorted(o.name for o in self.obstacle_specs if o.name in existing_bodies)
        if clashes:
            raise ValueError(f"Obstacle names already used by scene bodies: {clashes}")
        specs_to_add = [TABLE_SPEC, *self.obstacle_specs]

        for obs in specs_to_add:
            if obs.name in existing_bodies:
                continue
            body = spec.worldbody.add_body()
            body.name = obs.name
            body.pos = list(obs.position)

            geom = body.add_geom()
            geom.name = f"{obs.name}_geom"
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = list(obs.half_extents)
            geom.rgba = list(obs.rgba)

        self._mj_model = spec.compile()
        self._mj_data = mujoco.MjData(self._mj_model)

        body_names = [
            mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            for b_id in range(self._mj_model.nbody)
        ]
        obstacle_names = {o.name for o in self.obstacle_specs}
        non_robot_names = obstacle_names | {"table", "world", "target_red", "target_green"}

        robot_body_ids = {
            b_id
            for b_id, name in enumerate(body_names)
            if b_id != 0 and name not in non_robot_names
        }
        obstacle_body_ids = {
            b_id for b_id, name in enumerate(body_names) if name in obstacle_names
        }
        table_body_ids = {b_id for b_id, name in enumerate(body_names) if name == "table"}

        self._robot_geoms = [
            g_id
            for g_id in range(self._mj_model.ngeom)
            if self._mj_model.geom_contype[g_id] != 0
            and self._mj_model.geom_bodyid[g_id] in robot_body_ids
        ]
        self._obstacle_geoms = [
            g_id
            for g_id in range(self._mj_model.ngeom)
            if self._mj_model.geom_contype[g_id] != 0
            and self._mj_model.geom_bodyid[g_id] in obstacle_body_ids
        ]
        self._table_geoms = [
            g_id
            for g_id in range(self._mj_model.ngeom)
            if self._mj_model.geom_contype[g_id] != 0
            and self._mj_model.geom_bodyid[g_id] in table_body_ids
        ]
        # An empty robot set would report infinite clearance forever (fail-open).
        if not self._robot_geoms:
            raise RuntimeError(f"No collidable robot geoms found in {scene_path}")

        self._floor_geoms = [
            g_id
            for g_id in range(self._mj_model.ngeom)
            if self._mj_model.geom_contype[g_id] != 0
            and self._mj_model.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_PLANE
        ]
        # The first two joints cannot lower the base or shoulder, and the elbow end
        # of the upper arm coincides with the forearm, so start at the third joint.
        self._floor_robot_geoms = [
            g_id
            for g_id in self._robot_geoms
            if self._joint_depth(int(self._mj_model.geom_bodyid[g_id])) >= 3
        ]

    def _joint_depth(self, body_id: int) -> int:
        """Return how many joints move ``body_id``."""
        assert self._mj_model is not None
        depth = 0
        while body_id != 0:
            depth += int(self._mj_model.body_jntnum[body_id])
            body_id = int(self._mj_model.body_parentid[body_id])
        return depth

    def min_clearance(self, q: np.ndarray, include_table: bool | None = None) -> float:
        """Compute minimum signed clearance (m) from the robot to obstacles and floor."""
        q_arr = np.asarray(q, dtype=float).reshape(NUM_JOINTS)
        if not np.all(np.isfinite(q_arr)):
            return -math.inf

        use_table = self.include_table if include_table is None else include_table
        if self.backend_name == "lab4":
            return float(
                self._checker.compute_min_environment_distance(q_arr, include_table=use_table)
            )

        assert self._mj_model is not None and self._mj_data is not None
        self._mj_data.qpos[:] = 0.0
        self._mj_data.qvel[:] = 0.0
        self._mj_data.qpos[:NUM_JOINTS] = q_arr
        mujoco.mj_kinematics(self._mj_model, self._mj_data)

        target_geoms = list(self._obstacle_geoms)
        if use_table:
            target_geoms.extend(self._table_geoms)
        pairs = [(r, t) for r in self._robot_geoms for t in target_geoms]
        pairs += [(r, f) for r in self._floor_robot_geoms for f in self._floor_geoms]
        min_dist = math.inf
        for r_gid, t_gid in pairs:
            dist = float(
                mujoco.mj_geomDistance(
                    self._mj_model, self._mj_data, r_gid, t_gid, 10.0, self._fromto
                )
            )
            if math.isnan(dist):
                return -math.inf
            min_dist = min(min_dist, dist)
        return 0.0 if abs(min_dist) < 1e-8 else min_dist


# ---------------------------------------------------------------------------
# Public Data Structures (Frozen Interface)
# ---------------------------------------------------------------------------

@dataclass
class SafetyConfig:
    """Configuration parameters for ``SafetyGate`` (SI units throughout).

    The defaults are engineering assumptions for the simulated cell, not values
    from a risk assessment. ``replay_harness.py`` measures the simulated stopping
    time and reports it next to the assumed ``t_stop``.
    """

    # Protective separation distance, see ``compute_protective_distance``.
    v_person_min: float = 1.6  # m/s, ISO 13855 walking-speed floor
    t_detect: float = 0.05  # s, worst-case age of the person measurement
    t_stop: float = 0.25  # s, ASSUMED worst-case time to standstill
    c_intrusion: float = 0.10  # m, reach allowance (needs a nearest-body-part sensor)
    z_robot: float = 0.15  # m, position-uncertainty allowance
    v_robot_approach: float = 0.0  # m/s, see ``compute_protective_distance``
    warn_band: float = 0.50
    warn_vel_scale: float = 0.35

    # Watchdogs. Their sum must fit inside t_detect (checked in __post_init__).
    max_sensor_age: float = 0.04
    max_loop_dt: float = 0.01
    max_missed_heartbeats: int = 2
    person_dist_range: tuple[float, float] = (0.0, 50.0)
    person_speed_range: tuple[float, float] = (0.0, 10.0)
    joint_pos_abs_max: float = 10.0
    joint_vel_abs_max: float = 50.0

    # Joint limits, overspeed, self-collision, and obstacle thresholds
    joint_limit_buffer: float = 0.08
    joint_limit_vel_eps: float = 1e-4
    overspeed_factor: float = 1.10
    min_self_collision_dist: float = 0.05
    min_obstacle_clearance: float = 0.03
    warn_obstacle_clearance: float = 0.08
    use_obstacle_monitor: bool = True
    obstacle_backend: str = "mjspec_fallback"
    include_table_clearance: bool = False

    # Human handoff / authentication
    valid_operator_tokens: tuple[str, ...] = (DEMO_OPERATOR_TOKEN,)

    # Model-aware command mapping
    model_kind: str = "servo"  # "servo" or "motor"
    kp: np.ndarray = field(default_factory=lambda: DEFAULT_SERVO_KP.copy())
    kd_servo: np.ndarray = field(default_factory=lambda: DEFAULT_SERVO_KD.copy())
    kp_motor: np.ndarray = field(default_factory=lambda: DEFAULT_MOTOR_KP.copy())
    kd_motor: np.ndarray = field(default_factory=lambda: DEFAULT_MOTOR_KD.copy())
    hold_capture_speed: float = 0.05  # rad/s, freeze the hold pose below this speed
    dt_nominal: float = 0.002

    def __post_init__(self) -> None:
        """Reject configurations that would silently weaken the gate."""
        for name in (
            "v_person_min", "t_detect", "t_stop", "max_sensor_age", "max_loop_dt",
            "dt_nominal", "min_obstacle_clearance", "min_self_collision_dist",
            "hold_capture_speed",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        for name in ("c_intrusion", "z_robot", "v_robot_approach", "warn_band", "joint_limit_buffer"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        if not 0.0 < self.warn_vel_scale <= 1.0:
            raise ValueError(f"warn_vel_scale must be in (0, 1], got {self.warn_vel_scale!r}")
        if self.max_sensor_age + self.max_loop_dt > self.t_detect + 1e-9:
            raise ValueError(
                "max_sensor_age + max_loop_dt exceeds t_detect: S would assume fresher "
                "person data than the watchdogs guarantee"
            )
        if self.model_kind not in ("servo", "motor"):
            raise ValueError(f"model_kind must be 'servo' or 'motor', got {self.model_kind!r}")
        if not self.valid_operator_tokens or "" in self.valid_operator_tokens:
            raise ValueError("valid_operator_tokens must be non-empty and contain no empty token")

    @property
    def stop_horizon(self) -> float:
        """Look-ahead (s) covering the braking travel ``v * t_stop / 2``."""
        return 0.5 * self.t_stop


@dataclass
class SensorFrame:
    """Sensor snapshot consumed by ``SafetyGate.step``.

    ``person_dist`` is the separation between the nearest detected body part and
    the robot's static swept envelope. ``packet_received``, ``sensor_stamp`` and
    ``seq`` describe that perception packet; a packet only counts as fresh if its
    stamp (and ``seq``, when given) advances. ``q``/``qd``/``qfrc_bias`` are read
    from the drives every tick; report drive-bus loss through ``missed_heartbeats``.
    """

    q: np.ndarray
    qd: np.ndarray
    person_dist: float
    person_speed: float = 1.6
    sensor_stamp: float = 0.0
    packet_received: bool = True
    missed_heartbeats: int = 0
    seq: int | None = None
    qfrc_bias: np.ndarray | None = None


@dataclass
class OperatorInput:
    """Operator / supervisor control input.

    Unauthenticated by default: a caller that omits ``source`` and ``token`` can
    neither start nor reset the robot. ``start`` and ``ack`` act on rising edges.
    """

    start: bool = False
    ack: bool = False
    source: str = ""
    token: str = ""
    bypass: bool = False


@dataclass
class ProposedCmd:
    """Nominal motion command proposed by the planner/controller.

    ``q_target`` takes precedence over ``qd``. ``tau`` only drives torque-motor
    models; leave it ``None`` to have the gate track the bounded velocity.
    """

    qd: np.ndarray
    tau: np.ndarray | None = None
    q_target: np.ndarray | None = None
    active_motion: bool | None = None


@dataclass
class Command:
    """Gated command emitted by ``SafetyGate.step``."""

    qd: np.ndarray
    tau: np.ndarray
    q_des: np.ndarray
    ctrl: np.ndarray
    ctrl_servo: np.ndarray
    ctrl_motor: np.ndarray
    mode: str  # "FULL", "SLOW", or "HOLD"
    permitted: bool


@dataclass
class Event:
    """Structured per-tick audit event emitted by ``SafetyGate.step``."""

    tick: int
    t_mono: float
    state: str
    reasons: str
    reset_ok: bool
    run_permissive: bool
    person_dist: float
    S: float
    min_clearance: float
    sensor_age: float
    ack_edge: bool
    reject_reason: str
    bypass_blocked: bool
    cmd_norm: float
    obstacle_backend: str
    pred_clearance: float
    mode: str

    def to_dict(self) -> dict[str, Any]:
        """Return flattened dictionary suitable for CSV logging."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure Check Helpers
# ---------------------------------------------------------------------------

def compute_protective_distance(person_speed: float, config: SafetyConfig) -> float:
    """Compute the protective separation distance S in metres.

    ``S = (v_person + v_robot) * (T_detect + T_stop) + C + Z_robot``

    ``v_person`` is floored at ``v_person_min``. ``v_robot`` defaults to zero
    because ``person_dist`` is measured to the robot's static swept envelope,
    which the robot cannot leave. If distance is measured to the moving robot
    surface instead, set ``v_robot_approach`` to its maximum surface speed.
    """
    v_eff = max(float(person_speed), float(config.v_person_min)) + float(config.v_robot_approach)
    return v_eff * (float(config.t_detect) + float(config.t_stop)) + float(
        config.c_intrusion
    ) + float(config.z_robot)


def check_directional_joint_limit_abort(
    q: np.ndarray,
    qd: np.ndarray,
    buffer: float,
    vel_eps: float = 1e-4,
) -> tuple[bool, list[int], float]:
    """Check whether any joint violates hard limits or moves deeper into the buffer.

    If a joint is past its hard limit (``dist < 0.0``), this check always aborts
    regardless of velocity direction. Inside the ``[0, buffer)`` buffer zone,
    motion further toward the limit aborts while back-out motion away from the
    limit is permitted so an operator or recovery controller can exit safely.
    """
    _, margin = b3_constraints.check_joint_limits(q)
    aborted_joints: list[int] = []
    for idx in range(NUM_JOINTS):
        dist_lower = float(q[idx] - JOINT_LIMITS_LOWER[idx])
        dist_upper = float(JOINT_LIMITS_UPPER[idx] - q[idx])
        v = float(qd[idx])
        in_lower_abort = dist_lower < 0.0 or (dist_lower < buffer and v < -vel_eps)
        in_upper_abort = dist_upper < 0.0 or (dist_upper < buffer and v > vel_eps)
        if in_lower_abort or in_upper_abort:
            aborted_joints.append(idx)
    return len(aborted_joints) > 0, aborted_joints, float(np.min(margin))


def _is_finite_vector(value: np.ndarray) -> bool:
    """Return True for a finite ``(NUM_JOINTS,)`` array."""
    return value.shape == (NUM_JOINTS,) and bool(np.all(np.isfinite(value)))


# ---------------------------------------------------------------------------
# SafetyGate
# ---------------------------------------------------------------------------

class SafetyGate:
    """Pre-action safety gate with monotonic watchdog and latched human handoff."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        obstacle_monitor: ObstacleMonitor | None = None,
    ) -> None:
        self.config = config or SafetyConfig()

        if obstacle_monitor is not None:
            self.obstacle_monitor: ObstacleMonitor | None = obstacle_monitor
        elif self.config.use_obstacle_monitor:
            self.obstacle_monitor = ObstacleMonitor(
                backend=self.config.obstacle_backend,
                include_table=self.config.include_table_clearance,
            )
        else:
            self.obstacle_monitor = None

        self._pin = _PinocchioHelper()
        self.reset_gate_state()

    def reset_gate_state(self, q_init: np.ndarray | None = None) -> None:
        """Re-initialise the state machine, as at power-up.

        The gate comes up in READY, which holds position: motion still needs an
        authenticated ``start`` rising edge. This is also the only way to accept a
        sensor whose stamp or ``seq`` restarted, e.g. after a sensor reboot.
        """
        self.state: GateState = GateState.READY
        self.latched: bool = False
        self.latch_reasons: list[str] = []
        self.tick_count: int = 0

        self._prev_now_mono: float | None = None
        self._last_sensor_rx_mono: float | None = None
        self._prev_sensor_stamp: float | None = None
        self._prev_seq: int | None = None
        # Buttons count as pressed until seen released, so one that is stuck at
        # power-up never produces a rising edge.
        self._prev_ack: bool = True
        self._prev_start: bool = True

        base_q = Q_HOME if q_init is None else np.asarray(q_init, dtype=float).reshape(NUM_JOINTS)
        self._q_hold: np.ndarray = base_q.copy()
        self._last_valid_q: np.ndarray = base_q.copy()
        self._last_valid_bias: np.ndarray | None = None
        self._last_person: tuple[float, float] | None = None
        self._begin_hold_capture()

    @property
    def obstacle_backend_name(self) -> str:
        """Return active obstacle monitor backend name."""
        if self.obstacle_monitor is None:
            return "disabled"
        return self.obstacle_monitor.backend_name

    # -- hold pose ----------------------------------------------------------

    def _begin_hold_capture(self) -> None:
        """Start braking: the hold pose follows the arm until it has slowed down."""
        self._capture_ticks_left: int = max(1, round(self.config.t_stop / self.config.dt_nominal))

    def _update_hold_pose(self, q: np.ndarray, qd: np.ndarray, joints_valid: bool) -> None:
        """Track the braking arm, then freeze the hold pose until the next trip.

        Holding the pose from the trip instant would pull the arm back after it
        overshoots. Capture is time-limited so an external push cannot drag it.
        """
        if self._capture_ticks_left <= 0:
            return
        self._q_hold = q.copy()
        self._capture_ticks_left -= 1
        if not joints_valid or float(np.max(np.abs(qd))) < self.config.hold_capture_speed:
            self._capture_ticks_left = 0

    # -- command construction -------------------------------------------------

    def _build_hold_command(self, q: np.ndarray, qd: np.ndarray, bias: np.ndarray) -> Command:
        """Construct model-aware hold command (never raw ctrl=0 on position servos)."""
        cfg = self.config
        q_hold = b3_constraints.clamp_joint_positions(self._q_hold)
        ctrl_servo = b3_constraints.clamp_joint_positions(q_hold + bias / cfg.kp)
        tau_motor = b3_constraints.saturate_torques(
            bias + cfg.kp_motor * (q_hold - q) - cfg.kd_motor * qd
        )
        return Command(
            qd=np.zeros(NUM_JOINTS, dtype=float),
            tau=tau_motor,
            q_des=q_hold,
            ctrl=ctrl_servo if cfg.model_kind == "servo" else tau_motor,
            ctrl_servo=ctrl_servo,
            ctrl_motor=tau_motor,
            mode="HOLD",
            permitted=False,
        )

    def _build_motion_command(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        qd_exec: np.ndarray,
        tau_req: np.ndarray | None,
        bias: np.ndarray,
        dt: float,
        scale: float,
        mode: str,
    ) -> Command:
        """Construct a FULL or SLOW command from an already limited velocity."""
        cfg = self.config
        if tau_req is None:
            tau_scaled = bias + cfg.kd_motor * (qd_exec - qd)
        else:
            # Scale effort around gravity so slowing down never drops the arm.
            tau_scaled = bias + scale * (tau_req - bias)
        qd_safe, tau_safe, _ = b3_constraints.safe_command(q, qd_exec, tau_scaled, dt)
        q_des = b3_constraints.clamp_joint_positions(q + qd_safe * dt)
        ctrl_servo = b3_constraints.clamp_joint_positions(
            q_des + (bias + cfg.kd_servo * qd_safe) / cfg.kp
        )
        return Command(
            qd=qd_safe,
            tau=tau_safe,
            q_des=q_des,
            ctrl=ctrl_servo if cfg.model_kind == "servo" else tau_safe,
            ctrl_servo=ctrl_servo,
            ctrl_motor=tau_safe,
            mode=mode,
            permitted=True,
        )

    # -- look-ahead -----------------------------------------------------------

    def _predicted_poses(self, q: np.ndarray, velocities: list[np.ndarray]) -> list[np.ndarray]:
        """Return poses along the braking travel for each candidate velocity.

        The midpoint is included so a sudden fast proposal cannot step over a thin
        obstacle between the current pose and the end of the horizon.
        """
        poses: list[np.ndarray] = []
        for velocity in velocities:
            travel = velocity * self.config.stop_horizon
            if float(np.max(np.abs(travel))) > 1e-3:
                poses.extend((q + 0.5 * travel, q + travel))
        return poses

    def _clearance(self, q: np.ndarray) -> float:
        if self.obstacle_monitor is None:
            return math.inf
        return float(
            self.obstacle_monitor.min_clearance(
                q, include_table=self.config.include_table_clearance
            )
        )

    # -- main entry point -------------------------------------------------------

    def step(
        self,
        sensor: SensorFrame,
        operator: OperatorInput,
        proposed: ProposedCmd,
        now_mono: float,
    ) -> tuple[Command, Event]:
        """Run one deterministic safety-gate tick; never raises on bad input.

        Any exception while evaluating (malformed message, monitor failure) latches
        the gate and returns a hold command, so the caller always has a safe output.
        """
        self.tick_count += 1
        try:
            return self._evaluate(sensor, operator, proposed, now_mono)
        except Exception as exc:  # noqa: BLE001 - fail safe on anything unexpected
            return self._internal_fault(exc, now_mono)

    def _internal_fault(self, exc: Exception, now_mono: Any) -> tuple[Command, Event]:
        """Latch and hold the last valid pose after an unexpected evaluation error."""
        reason = f"INTERNAL_FAULT_{type(exc).__name__}"
        if self.state != GateState.HALTED_WAIT_HUMAN:
            self._q_hold = self._last_valid_q.copy()
            self._capture_ticks_left = 0
        self.state = GateState.HALTED_WAIT_HUMAN
        self.latched = True
        if reason not in self.latch_reasons:
            self.latch_reasons.append(reason)
        self._prev_ack = True
        self._prev_start = True
        try:
            t_mono = float(now_mono)
        except (TypeError, ValueError):
            t_mono = -1.0

        q = self._last_valid_q
        bias = self._last_valid_bias if self._last_valid_bias is not None else self._pin.gravity(q)
        cmd = self._build_hold_command(q, np.zeros(NUM_JOINTS, dtype=float), bias)
        person_dist, person_speed = self._last_person or (0.0, self.config.v_person_min)
        event = Event(
            tick=self.tick_count,
            t_mono=t_mono if math.isfinite(t_mono) else -1.0,
            state=self.state.value,
            reasons=reason,
            reset_ok=False,
            run_permissive=False,
            person_dist=person_dist,
            S=compute_protective_distance(person_speed, self.config),
            min_clearance=-math.inf,
            sensor_age=math.inf,
            ack_edge=False,
            reject_reason="",
            bypass_blocked=False,
            cmd_norm=0.0,
            obstacle_backend=self.obstacle_backend_name,
            pred_clearance=-math.inf,
            mode=cmd.mode,
        )
        return cmd, event

    def _evaluate(
        self,
        sensor: SensorFrame,
        operator: OperatorInput,
        proposed: ProposedCmd,
        now_mono: float,
    ) -> tuple[Command, Event]:
        cfg = self.config
        now = float(now_mono)
        reasons: list[str] = []
        reject_reason = ""

        # ------------------------------------------------------------------
        # 1. Monotonic clock & loop-deadline validation
        # ------------------------------------------------------------------
        dt = cfg.dt_nominal
        dt_valid = math.isfinite(now)
        if dt_valid and self._prev_now_mono is not None:
            dt_valid = now > self._prev_now_mono
            if dt_valid:
                dt = now - self._prev_now_mono
        if not dt_valid:
            reasons.append("INVALID_DT")
        # A stalled loop delays detection, and q + qd * dt would command a large jump.
        loop_overrun = dt > cfg.max_loop_dt
        if loop_overrun:
            reasons.append("LOOP_DEADLINE_MISSED")
            dt = cfg.dt_nominal
        if dt_valid:
            self._prev_now_mono = now

        # ------------------------------------------------------------------
        # 2. Sensor finiteness, range, freshness & watchdog
        # ------------------------------------------------------------------
        q_raw = np.asarray(sensor.q, dtype=float).reshape(-1)
        qd_raw = np.asarray(sensor.qd, dtype=float).reshape(-1)
        dist_raw = float(sensor.person_dist)
        speed_raw = float(sensor.person_speed)
        stamp = float(sensor.sensor_stamp)

        joints_finite = _is_finite_vector(q_raw) and _is_finite_vector(qd_raw)
        person_finite = all(math.isfinite(v) for v in (dist_raw, speed_raw, stamp))
        bias_raw = None if sensor.qfrc_bias is None else np.asarray(sensor.qfrc_bias, dtype=float)
        bias_finite = bias_raw is None or _is_finite_vector(bias_raw)
        vals_finite = joints_finite and person_finite and bias_finite
        if not vals_finite:
            reasons.append("SENSOR_NAN_INF")

        joints_valid = (
            joints_finite
            and bool(np.all(np.abs(q_raw) <= cfg.joint_pos_abs_max))
            and bool(np.all(np.abs(qd_raw) <= cfg.joint_vel_abs_max))
        )
        person_valid = (
            person_finite
            and cfg.person_dist_range[0] <= dist_raw <= cfg.person_dist_range[1]
            and cfg.person_speed_range[0] <= speed_raw <= cfg.person_speed_range[1]
        )
        if (joints_finite and not joints_valid) or (person_finite and not person_valid):
            reasons.append("SENSOR_OUT_OF_RANGE")

        received = bool(sensor.packet_received)
        backwards = (
            received
            and person_finite
            and (
                (self._prev_sensor_stamp is not None and stamp < self._prev_sensor_stamp)
                or (
                    sensor.seq is not None
                    and self._prev_seq is not None
                    and sensor.seq < self._prev_seq
                )
            )
        )
        if backwards:
            reasons.append("SENSOR_BACKWARDS_STAMP")

        # Repeating an old stamp or seq is a frozen source: do not feed the watchdog.
        repeated = (self._prev_sensor_stamp is not None and stamp == self._prev_sensor_stamp) or (
            sensor.seq is not None and self._prev_seq is not None and sensor.seq == self._prev_seq
        )
        if dt_valid and received and person_valid and not backwards and not repeated:
            self._last_sensor_rx_mono = now
            self._prev_sensor_stamp = stamp
            if sensor.seq is not None:
                self._prev_seq = int(sensor.seq)
            self._last_person = (dist_raw, speed_raw)

        if not dt_valid or self._last_sensor_rx_mono is None:
            sensor_age = math.inf
        else:
            sensor_age = max(0.0, now - self._last_sensor_rx_mono)
        stale = sensor_age > cfg.max_sensor_age
        if stale:
            reasons.append("SENSOR_STALE")

        missed_heartbeat = int(sensor.missed_heartbeats) >= cfg.max_missed_heartbeats
        if missed_heartbeat:
            reasons.append("MISSED_HEARTBEAT")

        inputs_healthy = (
            dt_valid
            and not loop_overrun
            and vals_finite
            and joints_valid
            and person_valid
            and not backwards
            and not stale
            and not missed_heartbeat
        )

        # Judge separation on the last ACCEPTED packet. Values in a packet that was
        # not accepted may only make the estimate more conservative.
        p_dist, p_speed = self._last_person or (0.0, cfg.v_person_min)
        if person_valid:
            p_dist = min(p_dist, dist_raw)
            p_speed = max(p_speed, speed_raw)

        if joints_valid:
            q_eval = q_raw.copy()
            qd_eval = qd_raw.copy()
            self._last_valid_q = q_eval.copy()
        else:
            q_eval = self._last_valid_q.copy()
            qd_eval = np.zeros(NUM_JOINTS, dtype=float)

        if bias_raw is not None and bias_finite:
            self._last_valid_bias = bias_raw.copy()
        if self._last_valid_bias is not None and (bias_raw is not None or not joints_valid):
            bias = self._last_valid_bias.copy()
        else:
            bias = self._pin.gravity(q_eval)

        # ------------------------------------------------------------------
        # 3. Hazards at the current pose. Comparisons are written so that a NaN
        #    distance counts as a breach.
        # ------------------------------------------------------------------
        S_val = compute_protective_distance(p_speed, cfg)
        zone_breach = not p_dist > S_val
        zone_warn = not zone_breach and p_dist <= S_val + cfg.warn_band
        if zone_breach:
            reasons.append("PROTECTIVE_ZONE_BREACH")
        elif zone_warn:
            reasons.append("PROTECTIVE_ZONE_WARNING")

        min_clearance = self._clearance(q_eval)
        obs_breach = not min_clearance > cfg.min_obstacle_clearance
        obs_warn = not obs_breach and min_clearance <= cfg.warn_obstacle_clearance
        if obs_breach:
            reasons.append("OBSTACLE_CLEARANCE_BREACH")
        elif obs_warn:
            reasons.append("OBSTACLE_CLEARANCE_WARNING")

        self_coll = not self._pin.self_collision_distance(q_eval) >= cfg.min_self_collision_dist
        if self_coll:
            reasons.append("SELF_COLLISION")

        overspeed = bool(np.any(np.abs(qd_eval) > cfg.overspeed_factor * VELOCITY_LIMITS))
        if overspeed:
            reasons.append("JOINT_OVERSPEED")

        # ------------------------------------------------------------------
        # 4. Proposed action: normalise it to one bounded velocity, then check the
        #    poses the arm would sweep while braking from it.
        # ------------------------------------------------------------------
        prop_qd = np.asarray(proposed.qd, dtype=float).reshape(-1)
        prop_tau = (
            None if proposed.tau is None else np.asarray(proposed.tau, dtype=float).reshape(-1)
        )
        q_target = (
            None
            if proposed.q_target is None
            else np.asarray(proposed.q_target, dtype=float).reshape(-1)
        )
        prop_finite = (
            _is_finite_vector(prop_qd)
            and (prop_tau is None or _is_finite_vector(prop_tau))
            and (q_target is None or _is_finite_vector(q_target))
        )
        scale = cfg.warn_vel_scale if (zone_warn or obs_warn) else 1.0
        if prop_finite:
            qd_req = prop_qd if q_target is None else (q_target - q_eval) / dt
            # Limit first, then scale: the reverse order lets a fast proposal keep
            # full speed inside the warning zone.
            qd_exec = b3_constraints.scale_velocity(qd_req) * scale
            motion_requested = (
                bool(proposed.active_motion)
                or float(np.linalg.norm(qd_req)) > 1e-6
                or (prop_tau is not None and float(np.linalg.norm(prop_tau)) > 1e-6)
            )
        else:
            reasons.append("PROPOSED_CMD_NAN_INF")
            qd_exec = np.zeros(NUM_JOINTS, dtype=float)
            motion_requested = True

        # Measured velocity is checked too: a proposal to back away does not cancel
        # momentum the arm already has.
        velocities = [qd_exec, qd_eval]
        limit_abort = any(
            check_directional_joint_limit_abort(
                q_eval, v, cfg.joint_limit_buffer, cfg.joint_limit_vel_eps
            )[0]
            or check_directional_joint_limit_abort(
                q_eval + v * cfg.stop_horizon, v, 0.0, cfg.joint_limit_vel_eps
            )[0]
            for v in velocities
        )
        if limit_abort:
            reasons.append("JOINT_LIMIT_ABORT")

        predicted = self._predicted_poses(q_eval, velocities)
        pred_clearance = min([min_clearance, *(self._clearance(p) for p in predicted)])
        obs_pred_breach = not obs_breach and not pred_clearance > cfg.min_obstacle_clearance
        if obs_pred_breach:
            reasons.append("OBSTACLE_PREDICTED_BREACH")
        self_pred_coll = not self_coll and any(
            not self._pin.self_collision_distance(p) >= cfg.min_self_collision_dist
            for p in predicted
        )
        if self_pred_coll:
            reasons.append("SELF_COLLISION_PREDICTED")

        # ------------------------------------------------------------------
        # 5. Bypass checks & reset_ok vs run_permissive split
        # ------------------------------------------------------------------
        bypass_blocked = bool(operator.bypass)
        if bypass_blocked:
            reasons.append("BYPASS_ATTEMPT")

        # reset_ok looks at the LIVE world only (never at the latches).
        reset_ok = bool(
            inputs_healthy
            and prop_finite
            and not bypass_blocked
            and not zone_breach
            and not obs_breach
            and not obs_pred_breach
            and not self_coll
            and not self_pred_coll
            and not overspeed
            and not limit_abort
        )

        # ------------------------------------------------------------------
        # 6. Latch & human handoff / reset state machine
        # ------------------------------------------------------------------
        ack_edge = bool(operator.ack) and not self._prev_ack
        start_edge = bool(operator.start) and not self._prev_start
        self._prev_ack = bool(operator.ack)
        self._prev_start = bool(operator.start)
        human_auth = (
            operator.source == "human_operator"
            and operator.token in cfg.valid_operator_tokens
        )
        auth_error = (
            "NON_HUMAN_OPERATOR"
            if operator.source != "human_operator"
            else "INVALID_OPERATOR_TOKEN"
        )

        if not reset_ok:
            if self.state != GateState.HALTED_WAIT_HUMAN:
                self._begin_hold_capture()
            self.latched = True
            self.state = GateState.HALTED_WAIT_HUMAN
            for r in reasons:
                if r not in self.latch_reasons and not r.endswith("_WARNING"):
                    self.latch_reasons.append(r)

        if self.latched and motion_requested:
            reasons.append("MOTION_WHILE_LATCHED_BLOCKED")

        if self.latched:
            if ack_edge:
                if not human_auth:
                    reject_reason = auth_error
                    reasons.append(f"RESET_REJECTED_{reject_reason}")
                elif not reset_ok:
                    reject_reason = "HAZARD_OR_FAULT_ACTIVE"
                    reasons.append("RESET_REJECTED_WORLD_NOT_OK")
                else:
                    self.latched = False
                    self.latch_reasons.clear()
                    self.state = GateState.READY
                    reasons.append("HUMAN_RESET_GRANTED")
            elif operator.ack:
                reject_reason = "STUCK_ACK_IGNORED"
                reasons.append("STUCK_ACK_IGNORED")
        elif self.state == GateState.READY:
            if start_edge and not human_auth:
                reject_reason = auth_error
                reasons.append(f"START_REJECTED_{reject_reason}")
            elif start_edge:
                self.state = GateState.RUNNING

        if self.state in (GateState.RUNNING, GateState.WARNING_SLOWDOWN):
            self.state = (
                GateState.WARNING_SLOWDOWN if (zone_warn or obs_warn) else GateState.RUNNING
            )

        # run_permissive requires BOTH live world OK and latches clear
        run_permissive = reset_ok and not self.latched

        # ------------------------------------------------------------------
        # 7. Single-expression command output with mandatory ELSE hold branch
        # ------------------------------------------------------------------
        permit_full = run_permissive and self.state == GateState.RUNNING
        permit_slow = run_permissive and self.state == GateState.WARNING_SLOWDOWN

        if not (permit_full or permit_slow):
            self._update_hold_pose(q_eval, qd_eval, joints_valid)
        hold_cmd = self._build_hold_command(q_eval, qd_eval, bias)
        motion_cmd = (
            self._build_motion_command(
                q_eval, qd_eval, qd_exec, prop_tau, bias, dt, scale,
                "FULL" if permit_full else "SLOW",
            )
            if permit_full or permit_slow
            else hold_cmd
        )
        cmd = motion_cmd if permit_full else (motion_cmd if permit_slow else hold_cmd)

        event = Event(
            tick=self.tick_count,
            t_mono=now if math.isfinite(now) else -1.0,
            state=self.state.value,
            reasons=";".join(reasons) if reasons else "OK",
            reset_ok=reset_ok,
            run_permissive=run_permissive,
            person_dist=p_dist,
            S=S_val,
            min_clearance=min_clearance,
            sensor_age=sensor_age,
            ack_edge=ack_edge,
            reject_reason=reject_reason,
            bypass_blocked=bypass_blocked,
            cmd_norm=float(np.linalg.norm(cmd.qd)),
            obstacle_backend=self.obstacle_backend_name,
            pred_clearance=pred_clearance,
            mode=cmd.mode,
        )
        return cmd, event


# ---------------------------------------------------------------------------
# Self-Test CLI
# ---------------------------------------------------------------------------

def run_selftest() -> int:
    """Exercise all core SafetyGate invariants and print SELFTEST PASS."""
    cfg = SafetyConfig(model_kind="servo")
    gate = SafetyGate(cfg)
    dt = cfg.dt_nominal
    t = 0.0
    q = Q_HOME.copy()
    qd_zero = np.zeros(NUM_JOINTS)
    human = {"source": "human_operator", "token": DEMO_OPERATOR_TOKEN}
    gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=2.5, sensor_stamp=t, seq=0),
        OperatorInput(),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    t += dt

    # 1. Start in READY -> transition to RUNNING on valid start
    cmd, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=2.5, sensor_stamp=t, seq=1),
        OperatorInput(start=True, **human),
        ProposedCmd(qd=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        now_mono=t,
    )
    assert ev.state == GateState.RUNNING.value and cmd.permitted, ev

    # 2. Warning slowdown band
    t += dt
    cmd, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=1.0, sensor_stamp=t, seq=2),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])),
        now_mono=t,
    )
    assert ev.state == GateState.WARNING_SLOWDOWN.value and cmd.mode == "SLOW", ev

    # 3. Protective zone breach -> HALTED_WAIT_HUMAN & latched
    t += dt
    cmd, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=0.5, sensor_stamp=t, seq=3),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and cmd.mode == "HOLD", ev
    assert not cmd.permitted and np.allclose(cmd.qd, 0.0)

    # 4. Clear hazard without ack -> MUST stay latched (no auto-restart)
    t += dt
    cmd, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=4),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and ev.reset_ok and not ev.run_permissive, ev

    # 5. Non-human reset rejected
    t += dt
    _, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=5),
        OperatorInput(ack=True, source="ai_planner", token="AUTO"),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and ev.reject_reason == "NON_HUMAN_OPERATOR", ev

    # 6. Held/stuck ack ignored while still True; then released and rising edge accepted
    t += dt
    _, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=6),
        OperatorInput(ack=True, **human),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and ev.reject_reason == "STUCK_ACK_IGNORED", ev

    t += dt
    _, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=7),
        OperatorInput(),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value, ev

    t += dt
    _, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=8),
        OperatorInput(ack=True, **human),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    assert ev.state == GateState.READY.value and ev.ack_edge and ev.run_permissive, ev

    # 7. Directional joint limit abort (moving into limit trips, moving out permitted)
    q_near = Q_HOME.copy()
    q_near[2] = JOINT_LIMITS_UPPER[2] - 0.02
    abort_out, _, _ = check_directional_joint_limit_abort(q_near, np.array([0, 0, -0.5, 0, 0, 0]), 0.08)
    abort_in, _, _ = check_directional_joint_limit_abort(q_near, np.array([0, 0, 0.5, 0, 0, 0]), 0.08)
    assert not abort_out and abort_in

    # 8. dt <= 0 / NaN guard
    t += dt
    cmd, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=float("nan"), sensor_stamp=t, seq=9),
        OperatorInput(start=True, **human),
        ProposedCmd(qd=np.array([0.2, 0, 0, 0, 0, 0])),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and not cmd.permitted

    print(f"SELFTEST PASS (obstacle_backend={gate.obstacle_backend_name})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Drawerrr Safety Gate CLI")
    parser.add_argument("--selftest", action="store_true", help="Run built-in safety gate self-test")
    args = parser.parse_args()
    if args.selftest:
        return run_selftest()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
