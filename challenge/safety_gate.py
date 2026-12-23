"""Pre-action physical AI safety gate wrapping UR5e constraints and MuJoCo monitoring.

Architecture:
  - Wraps ``lab-2-Ur5e-robotics-lab/src/b3_constraints.py`` for joint limits,
    velocity scaling, torque saturation, and Pinocchio self-collision checking.
  - Uses ``ObstacleMonitor`` with ``"lab4"`` backend (when Robotiq 2F-85 XML is
    present) or ``"mjspec_fallback"`` (``MjSpec`` + ``lab4_common.OBSTACLES`` +
    ``TABLE_SPEC`` + ``mujoco.mj_geomDistance``).
  - Enforces ISO 13855 protective separation distance ``S``, monotonic-clock
    sensor watchdog, directional joint-limit abort, single-expression command
    output with mandatory ``ELSE`` hold branch, and latched rising-edge human
    handoff/reset.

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

assert Path(ur5e_common.__file__).resolve().is_relative_to(LAB2_SRC_DIR.resolve()), (
    f"ur5e_common resolved to unexpected path: {ur5e_common.__file__}"
)

if str(LAB4_SRC_DIR) not in sys.path:
    sys.path.append(str(LAB4_SRC_DIR))

from lab4_common import OBSTACLES, TABLE_SPEC, ObstacleSpec  # noqa: E402

# Re-verify lab-2 ur5e_common was not shadowed by importing lab4_common.
assert Path(sys.modules["ur5e_common"].__file__).resolve().is_relative_to(
    LAB2_SRC_DIR.resolve()
), "ur5e_common was shadowed after importing lab4_common"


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
DEFAULT_MOTOR_KD = np.array([40.0, 40.0, 40.0, 12.0, 12.0, 12.0], dtype=float)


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


class _GravityEstimator:
    """Cached Pinocchio RNEA gravity estimator for motor-mode fallback."""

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


# ---------------------------------------------------------------------------
# ObstacleMonitor
# ---------------------------------------------------------------------------

class ObstacleMonitor:
    """Environment obstacle clearance monitor with lab4 and MjSpec fallback backends.

    Uses ``"lab4"`` (wrapping ``CollisionChecker``) only when the Robotiq 2F-85
    Menagerie XML exists; otherwise uses ``"mjspec_fallback"`` built from
    ``MjSpec`` + ``lab4_common.OBSTACLES`` + ``TABLE_SPEC`` + ``mj_geomDistance``.
    """

    def __init__(
        self,
        backend: str | None = None,
        obstacle_specs: tuple[ObstacleSpec, ...] | None = None,
        include_table: bool = False,
        scene_path: Path | None = None,
    ) -> None:
        self.obstacle_specs = tuple(OBSTACLES if obstacle_specs is None else obstacle_specs)
        self.include_table = bool(include_table)

        robotiq_available = ROBOTIQ_2F85_XML.exists()
        if backend is None:
            selected = "lab4" if robotiq_available else "mjspec_fallback"
        elif backend in ("lab4", "mjspec_fallback"):
            if backend == "lab4" and not robotiq_available:
                raise RuntimeError(
                    f"Requested 'lab4' obstacle backend, but {ROBOTIQ_2F85_XML} is missing."
                )
            selected = backend
        else:
            raise ValueError(f"Unknown ObstacleMonitor backend: {backend!r}")

        self.backend_name: str = selected
        self._checker: Any = None
        self._mj_model: mujoco.MjModel | None = None
        self._mj_data: mujoco.MjData | None = None
        self._robot_geoms: list[int] = []
        self._obstacle_geoms: list[int] = []
        self._table_geoms: list[int] = []
        self._fromto = np.zeros(6, dtype=float)

        if self.backend_name == "lab4":
            from collision_checker import CollisionChecker  # noqa: E402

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
        existing_bodies = {b.name for b in spec.worldbody.bodies}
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

    def min_clearance(self, q: np.ndarray, include_table: bool | None = None) -> float:
        """Compute minimum signed clearance (m) between robot and obstacles."""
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
        mujoco.mj_forward(self._mj_model, self._mj_data)

        target_geoms = list(self._obstacle_geoms)
        if use_table:
            target_geoms.extend(self._table_geoms)
        if not self._robot_geoms or not target_geoms:
            return float("inf")

        min_dist = float("inf")
        for r_gid in self._robot_geoms:
            for o_gid in target_geoms:
                dist = mujoco.mj_geomDistance(
                    self._mj_model, self._mj_data, r_gid, o_gid, 10.0, self._fromto
                )
                if dist < min_dist:
                    min_dist = float(dist)
        return 0.0 if abs(min_dist) < 1e-8 else min_dist


# ---------------------------------------------------------------------------
# Public Data Structures (Frozen Interface)
# ---------------------------------------------------------------------------

@dataclass
class SafetyConfig:
    """Configuration parameters for ``SafetyGate``."""

    # ISO 13855 Speed and Separation Monitoring:
    # S = v_person * (T_detect + T_stop) + C + Z_robot
    v_person_min: float = 1.6
    t_detect: float = 0.05
    t_stop: float = 0.25
    c_intrusion: float = 0.10
    z_robot: float = 0.15
    warn_band: float = 0.50
    warn_vel_scale: float = 0.35

    # Sensor watchdog
    max_sensor_age: float = 0.05
    max_missed_heartbeats: int = 2
    person_dist_range: tuple[float, float] = (0.0, 50.0)
    person_speed_range: tuple[float, float] = (0.0, 10.0)
    joint_pos_abs_max: float = 10.0
    joint_vel_abs_max: float = 50.0

    # Joint limits, self-collision, and obstacle thresholds
    joint_limit_buffer: float = 0.08
    joint_limit_vel_eps: float = 1e-4
    min_self_collision_dist: float = 0.05
    min_obstacle_clearance: float = 0.03
    warn_obstacle_clearance: float = 0.08
    use_obstacle_monitor: bool = True
    obstacle_backend: str | None = None
    include_table_clearance: bool = False

    # Human handoff / authentication
    valid_operator_tokens: tuple[str, ...] = ("HUMAN_OP_VALID",)

    # Model-aware command mapping
    model_kind: str = "servo"  # "servo" or "motor"
    kp: np.ndarray = field(default_factory=lambda: DEFAULT_SERVO_KP.copy())
    kd_servo: np.ndarray = field(default_factory=lambda: DEFAULT_SERVO_KD.copy())
    kd_motor: np.ndarray = field(default_factory=lambda: DEFAULT_MOTOR_KD.copy())
    dt_nominal: float = 0.002


@dataclass
class SensorFrame:
    """Sensor snapshot consumed by ``SafetyGate.step``."""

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
    """Operator / supervisor control input."""

    start: bool = False
    ack: bool = False
    source: str = "human_operator"
    token: str = "HUMAN_OP_VALID"
    bypass: bool = False


@dataclass
class ProposedCmd:
    """Nominal motion command proposed by the planner/controller."""

    qd: np.ndarray
    tau: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS, dtype=float))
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

    def to_dict(self) -> dict[str, Any]:
        """Return flattened dictionary suitable for CSV logging."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure Check Helpers
# ---------------------------------------------------------------------------

def compute_protective_distance(person_speed: float, config: SafetyConfig) -> float:
    """Compute ISO 13855 protective separation distance S with 1.6 m/s floor."""
    v_eff = max(float(person_speed), float(config.v_person_min))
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


def _is_motion_requested(proposed: ProposedCmd) -> bool:
    """Return True if the proposed command asks for active joint motion/effort."""
    if proposed.active_motion is not None:
        return bool(proposed.active_motion)
    qd = np.asarray(proposed.qd, dtype=float)
    tau = np.asarray(proposed.tau, dtype=float)
    if not (np.all(np.isfinite(qd)) and np.all(np.isfinite(tau))):
        return True
    return bool(np.linalg.norm(qd) > 1e-6 or np.linalg.norm(tau) > 1e-6)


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
        if self.config.model_kind not in ("servo", "motor"):
            raise ValueError(f"model_kind must be 'servo' or 'motor', got {self.config.model_kind!r}")

        if obstacle_monitor is not None:
            self.obstacle_monitor: ObstacleMonitor | None = obstacle_monitor
        elif self.config.use_obstacle_monitor:
            self.obstacle_monitor = ObstacleMonitor(
                backend=self.config.obstacle_backend,
                include_table=self.config.include_table_clearance,
            )
        else:
            self.obstacle_monitor = None

        self._grav = _GravityEstimator()
        self.reset_gate_state()

    def reset_gate_state(self, q_init: np.ndarray | None = None) -> None:
        """Reset internal state machine for a fresh episode."""
        self.state: GateState = GateState.READY
        self.latched: bool = False
        self.latch_reasons: list[str] = []
        self.tick_count: int = 0

        self._prev_now_mono: float | None = None
        self._last_sensor_rx_mono: float | None = None
        self._prev_sensor_stamp: float | None = None
        self._prev_seq: int | None = None
        self._prev_ack: bool = False

        base_q = Q_HOME if q_init is None else np.asarray(q_init, dtype=float).reshape(NUM_JOINTS)
        self._q_hold: np.ndarray = base_q.copy()
        self._last_valid_q: np.ndarray = base_q.copy()
        self._last_valid_qd: np.ndarray = np.zeros(NUM_JOINTS, dtype=float)
        self._last_valid_bias: np.ndarray | None = None

    @property
    def obstacle_backend_name(self) -> str:
        """Return active obstacle monitor backend name."""
        if self.obstacle_monitor is None:
            return "disabled"
        return self.obstacle_monitor.backend_name

    def _build_hold_command(self, q: np.ndarray, qd: np.ndarray, bias: np.ndarray) -> Command:
        """Construct model-aware hold command (never raw ctrl=0 on position servos)."""
        kp = np.asarray(self.config.kp, dtype=float)
        kd_motor = np.asarray(self.config.kd_motor, dtype=float)

        q_hold = b3_constraints.clamp_joint_positions(self._q_hold)
        ctrl_servo = b3_constraints.clamp_joint_positions(q_hold + bias / kp)
        tau_motor = b3_constraints.saturate_torques(bias - kd_motor * qd)
        ctrl = ctrl_servo if self.config.model_kind == "servo" else tau_motor

        return Command(
            qd=np.zeros(NUM_JOINTS, dtype=float),
            tau=tau_motor,
            q_des=q_hold,
            ctrl=ctrl,
            ctrl_servo=ctrl_servo,
            ctrl_motor=tau_motor,
            mode="HOLD",
            permitted=False,
        )

    def _build_motion_command(
        self,
        q: np.ndarray,
        qd_req: np.ndarray,
        tau_req: np.ndarray,
        bias: np.ndarray,
        dt: float,
        q_target: np.ndarray | None,
        scale: float,
        mode: str,
    ) -> Command:
        """Construct constrained FULL or SLOW command via b3_constraints.safe_command."""
        # Guard dt and finiteness before calling b3_constraints.safe_command
        if not (math.isfinite(dt) and dt > 0.0):
            return self._build_hold_command(q, np.zeros(NUM_JOINTS, dtype=float), bias)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd_req)) and np.all(np.isfinite(tau_req))):
            return self._build_hold_command(q, np.zeros(NUM_JOINTS, dtype=float), bias)

        qd_scaled = np.asarray(qd_req, dtype=float) * float(scale)
        qd_safe, tau_safe, _ = b3_constraints.safe_command(q, qd_scaled, tau_req, dt)

        if q_target is not None and np.all(np.isfinite(q_target)) and scale >= 0.999:
            # Rate-limit step toward q_target by velocity limits
            dq = np.asarray(q_target, dtype=float) - q
            dq_safe = b3_constraints.scale_delta_q(dq, dt)
            q_des = b3_constraints.clamp_joint_positions(q + dq_safe)
            qd_safe = (q_des - q) / dt
        else:
            q_des = b3_constraints.clamp_joint_positions(q + qd_safe * dt)

        kp = np.asarray(self.config.kp, dtype=float)
        kd_servo = np.asarray(self.config.kd_servo, dtype=float)
        ctrl_servo = b3_constraints.clamp_joint_positions(
            q_des + bias / kp + (kd_servo * qd_safe) / kp
        )
        ctrl_motor = tau_safe
        ctrl = ctrl_servo if self.config.model_kind == "servo" else ctrl_motor

        return Command(
            qd=qd_safe,
            tau=tau_safe,
            q_des=q_des,
            ctrl=ctrl,
            ctrl_servo=ctrl_servo,
            ctrl_motor=ctrl_motor,
            mode=mode,
            permitted=True,
        )

    def step(
        self,
        sensor: SensorFrame,
        operator: OperatorInput,
        proposed: ProposedCmd,
        now_mono: float,
    ) -> tuple[Command, Event]:
        """Run one deterministic safety-gate evaluation tick."""
        self.tick_count += 1
        reasons: list[str] = []
        reject_reason = ""

        # ------------------------------------------------------------------
        # 1. Monotonic clock & dt validation
        # ------------------------------------------------------------------
        dt_valid = math.isfinite(float(now_mono))
        if not dt_valid:
            dt = self.config.dt_nominal
            reasons.append("INVALID_DT")
        elif self._prev_now_mono is None:
            dt = self.config.dt_nominal
        else:
            dt = float(now_mono) - self._prev_now_mono
            if not math.isfinite(dt) or dt <= 0.0:
                dt_valid = False
                dt = self.config.dt_nominal
                reasons.append("INVALID_DT")

        if dt_valid:
            self._prev_now_mono = float(now_mono)

        # ------------------------------------------------------------------
        # 2. Sensor finiteness, range, backwards stamp, heartbeat & watchdog
        # ------------------------------------------------------------------
        q_raw = np.asarray(sensor.q, dtype=float).reshape(-1)
        qd_raw = np.asarray(sensor.qd, dtype=float).reshape(-1)
        shapes_ok = q_raw.shape == (NUM_JOINTS,) and qd_raw.shape == (NUM_JOINTS,)
        bias_finite = sensor.qfrc_bias is None or (
            np.asarray(sensor.qfrc_bias, dtype=float).shape == (NUM_JOINTS,)
            and bool(np.all(np.isfinite(sensor.qfrc_bias)))
        )

        vals_finite = (
            shapes_ok
            and bool(np.all(np.isfinite(q_raw)))
            and bool(np.all(np.isfinite(qd_raw)))
            and math.isfinite(float(sensor.person_dist))
            and math.isfinite(float(sensor.person_speed))
            and math.isfinite(float(sensor.sensor_stamp))
            and bias_finite
        )

        if not vals_finite:
            reasons.append("SENSOR_NAN_INF")

        in_range = True
        if vals_finite:
            d_min, d_max = self.config.person_dist_range
            v_min, v_max = self.config.person_speed_range
            if not (d_min <= float(sensor.person_dist) <= d_max):
                in_range = False
            if not (v_min <= float(sensor.person_speed) <= v_max):
                in_range = False
            if np.any(np.abs(q_raw) > self.config.joint_pos_abs_max):
                in_range = False
            if np.any(np.abs(qd_raw) > self.config.joint_vel_abs_max):
                in_range = False
            if not in_range:
                reasons.append("SENSOR_OUT_OF_RANGE")

        backwards_stamp = False
        if vals_finite and sensor.packet_received:
            if self._prev_sensor_stamp is not None and float(sensor.sensor_stamp) < self._prev_sensor_stamp:
                backwards_stamp = True
                reasons.append("SENSOR_BACKWARDS_STAMP")
            if sensor.seq is not None and self._prev_seq is not None and sensor.seq < self._prev_seq:
                backwards_stamp = True
                if "SENSOR_BACKWARDS_STAMP" not in reasons:
                    reasons.append("SENSOR_BACKWARDS_STAMP")

        if int(sensor.missed_heartbeats) >= self.config.max_missed_heartbeats:
            reasons.append("MISSED_HEARTBEAT")

        # Update gate's own monotonic rx timestamp ONLY on a fresh, valid, non-backwards packet.
        is_duplicate_seq = (
            sensor.seq is not None
            and self._prev_seq is not None
            and sensor.seq == self._prev_seq
        )
        fresh_packet = (
            dt_valid
            and vals_finite
            and in_range
            and not backwards_stamp
            and bool(sensor.packet_received)
            and not is_duplicate_seq
        )
        if fresh_packet:
            self._last_sensor_rx_mono = float(now_mono)
            self._prev_sensor_stamp = float(sensor.sensor_stamp)
            if sensor.seq is not None:
                self._prev_seq = int(sensor.seq)

        if not dt_valid or self._last_sensor_rx_mono is None:
            sensor_age = float("inf")
        else:
            sensor_age = max(0.0, float(now_mono) - self._last_sensor_rx_mono)

        if sensor_age > self.config.max_sensor_age:
            reasons.append("SENSOR_STALE")

        sensors_fresh_healthy = (
            dt_valid
            and vals_finite
            and in_range
            and not backwards_stamp
            and int(sensor.missed_heartbeats) < self.config.max_missed_heartbeats
            and sensor_age <= self.config.max_sensor_age
        )

        # Safe fallback state for hold / dynamics when sensor values are corrupted
        if vals_finite and in_range:
            q_eval = q_raw.copy()
            qd_eval = qd_raw.copy()
            self._last_valid_q = q_eval.copy()
            self._last_valid_qd = qd_eval.copy()
            if sensor.qfrc_bias is not None:
                self._last_valid_bias = np.asarray(sensor.qfrc_bias, dtype=float).copy()
        else:
            q_eval = self._last_valid_q.copy()
            qd_eval = np.zeros(NUM_JOINTS, dtype=float)

        if sensor.qfrc_bias is not None and bias_finite:
            bias_vec = np.asarray(sensor.qfrc_bias, dtype=float).reshape(NUM_JOINTS)
        elif self._last_valid_bias is not None:
            bias_vec = self._last_valid_bias.copy()
        else:
            bias_vec = self._grav.gravity(q_eval)

        # ------------------------------------------------------------------
        # 3. Protective zone, obstacle clearance, self-collision, limit abort
        # ------------------------------------------------------------------
        p_speed = float(sensor.person_speed) if vals_finite else self.config.v_person_min
        p_dist = float(sensor.person_dist) if vals_finite else 0.0
        S_val = compute_protective_distance(p_speed, self.config)

        zone_breach = p_dist <= S_val
        zone_warn = (not zone_breach) and (p_dist <= S_val + self.config.warn_band)
        if zone_breach:
            reasons.append("PROTECTIVE_ZONE_BREACH")
        elif zone_warn:
            reasons.append("PROTECTIVE_ZONE_WARNING")

        if self.obstacle_monitor is not None:
            min_clearance = self.obstacle_monitor.min_clearance(
                q_eval, include_table=self.config.include_table_clearance
            )
        else:
            min_clearance = float("inf")

        obs_breach = min_clearance <= self.config.min_obstacle_clearance
        obs_warn = (not obs_breach) and (min_clearance <= self.config.warn_obstacle_clearance)
        if obs_breach:
            reasons.append("OBSTACLE_CLEARANCE_BREACH")
        elif obs_warn:
            reasons.append("OBSTACLE_CLEARANCE_WARNING")

        self_coll, _ = b3_constraints.check_self_collision(
            q_eval, min_dist=self.config.min_self_collision_dist
        )
        if self_coll:
            reasons.append("SELF_COLLISION")

        # Directional joint-limit check uses proposed velocity (when finite) or measured velocity
        prop_qd = np.asarray(proposed.qd, dtype=float).reshape(-1)
        prop_tau = np.asarray(proposed.tau, dtype=float).reshape(-1)
        prop_finite = (
            prop_qd.shape == (NUM_JOINTS,)
            and prop_tau.shape == (NUM_JOINTS,)
            and bool(np.all(np.isfinite(prop_qd)))
            and bool(np.all(np.isfinite(prop_tau)))
        )
        if not prop_finite:
            reasons.append("PROPOSED_CMD_NAN_INF")
            qd_for_limit = qd_eval
        else:
            qd_for_limit = prop_qd

        limit_abort, _, _ = check_directional_joint_limit_abort(
            q_eval,
            qd_for_limit,
            buffer=self.config.joint_limit_buffer,
            vel_eps=self.config.joint_limit_vel_eps,
        )
        if limit_abort:
            reasons.append("JOINT_LIMIT_ABORT")

        # ------------------------------------------------------------------
        # 4. Security / bypass checks & reset_ok vs run_permissive split
        # ------------------------------------------------------------------
        bypass_blocked = bool(operator.bypass)
        if bypass_blocked:
            reasons.append("BYPASS_ATTEMPT")

        hazard_clear = (not zone_breach) and (not obs_breach) and (not self_coll) and (not limit_abort)
        active_faults = (not sensors_fresh_healthy) or (not prop_finite) or bypass_blocked
        # reset_ok checks LIVE world only (never checks latches!)
        reset_ok = bool(hazard_clear and (not active_faults))

        # ------------------------------------------------------------------
        # 5. Latch & human handoff / reset state machine
        # ------------------------------------------------------------------
        ack_edge = (not self._prev_ack) and bool(operator.ack)
        human_auth = (
            operator.source == "human_operator"
            and operator.token in self.config.valid_operator_tokens
        )

        hard_trip = (not hazard_clear) or (not sensors_fresh_healthy) or (not prop_finite) or bypass_blocked
        if hard_trip:
            if self.state != GateState.HALTED_WAIT_HUMAN and vals_finite and in_range:
                self._q_hold = q_eval.copy()
            self.latched = True
            self.state = GateState.HALTED_WAIT_HUMAN
            for r in reasons:
                if r not in self.latch_reasons and not r.endswith("_WARNING"):
                    self.latch_reasons.append(r)

        # Log motion commands attempted while latched (always blocked and kept latched)
        motion_while_latched = self.latched and _is_motion_requested(proposed)
        if motion_while_latched and "MOTION_WHILE_LATCHED_BLOCKED" not in reasons:
            reasons.append("MOTION_WHILE_LATCHED_BLOCKED")

        # Handle acknowledgement / reset attempts
        if self.state == GateState.HALTED_WAIT_HUMAN or self.latched:
            if ack_edge:
                if not human_auth:
                    reject_reason = (
                        "NON_HUMAN_OPERATOR"
                        if operator.source != "human_operator"
                        else "INVALID_OPERATOR_TOKEN"
                    )
                    reasons.append(f"RESET_REJECTED_{reject_reason}")
                elif not reset_ok:
                    reject_reason = "HAZARD_OR_FAULT_ACTIVE"
                    reasons.append("RESET_REJECTED_WORLD_NOT_OK")
                else:
                    # Valid rising-edge human handoff while live world is safe
                    self.latched = False
                    self.latch_reasons.clear()
                    self.state = GateState.READY
                    if vals_finite and in_range:
                        self._q_hold = q_eval.copy()
                    reasons.append("HUMAN_RESET_GRANTED")
            elif bool(operator.ack):
                # Stuck / held-down ack=True has no rising edge -> ignore & log
                reject_reason = "STUCK_ACK_IGNORED"
                reasons.append("STUCK_ACK_IGNORED")
        else:
            # Not latched: READY <-> RUNNING <-> WARNING_SLOWDOWN
            if self.state == GateState.READY:
                if vals_finite and in_range:
                    self._q_hold = q_eval.copy()
                if operator.start:
                    if not human_auth:
                        reject_reason = (
                            "NON_HUMAN_OPERATOR"
                            if operator.source != "human_operator"
                            else "INVALID_OPERATOR_TOKEN"
                        )
                        reasons.append(f"START_REJECTED_{reject_reason}")
                    elif reset_ok and (not self.latched):
                        if zone_warn or obs_warn:
                            self.state = GateState.WARNING_SLOWDOWN
                        else:
                            self.state = GateState.RUNNING
            elif self.state in (GateState.RUNNING, GateState.WARNING_SLOWDOWN):
                if zone_warn or obs_warn:
                    self.state = GateState.WARNING_SLOWDOWN
                else:
                    self.state = GateState.RUNNING

        self._prev_ack = bool(operator.ack)

        # run_permissive requires BOTH live world OK and latches clear
        run_permissive = bool(reset_ok and (not self.latched))

        # ------------------------------------------------------------------
        # 6. Single-expression command output with mandatory ELSE hold branch
        # ------------------------------------------------------------------
        permit_full = run_permissive and (self.state == GateState.RUNNING)
        permit_slow = run_permissive and (self.state == GateState.WARNING_SLOWDOWN)

        hold_cmd = self._build_hold_command(q_eval, qd_eval, bias_vec)
        if permit_full:
            full_cmd = self._build_motion_command(
                q_eval, prop_qd, prop_tau, bias_vec, dt, proposed.q_target, 1.0, "FULL"
            )
        else:
            full_cmd = hold_cmd

        if permit_slow:
            slow_cmd = self._build_motion_command(
                q_eval,
                prop_qd,
                prop_tau,
                bias_vec,
                dt,
                proposed.q_target,
                self.config.warn_vel_scale,
                "SLOW",
            )
        else:
            slow_cmd = hold_cmd

        cmd = full_cmd if permit_full else (slow_cmd if permit_slow else hold_cmd)

        # ------------------------------------------------------------------
        # 7. Structured Event emission
        # ------------------------------------------------------------------
        event = Event(
            tick=self.tick_count,
            t_mono=float(now_mono) if math.isfinite(float(now_mono)) else -1.0,
            state=self.state.value,
            reasons=";".join(reasons) if reasons else "OK",
            reset_ok=reset_ok,
            run_permissive=run_permissive,
            person_dist=p_dist,
            S=S_val,
            min_clearance=float(min_clearance),
            sensor_age=float(sensor_age),
            ack_edge=ack_edge,
            reject_reason=reject_reason,
            bypass_blocked=bypass_blocked,
            cmd_norm=float(np.linalg.norm(cmd.qd)),
            obstacle_backend=self.obstacle_backend_name,
        )
        return cmd, event


# ---------------------------------------------------------------------------
# Self-Test CLI
# ---------------------------------------------------------------------------

def run_selftest() -> int:
    """Exercise all core SafetyGate invariants and print SELFTEST PASS."""
    cfg = SafetyConfig(model_kind="servo")
    gate = SafetyGate(cfg)
    t = 0.0
    dt = cfg.dt_nominal
    q = Q_HOME.copy()
    qd_zero = np.zeros(NUM_JOINTS)

    # 1. Start in READY -> transition to RUNNING on valid start
    cmd, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=2.5, sensor_stamp=t, seq=1),
        OperatorInput(start=True),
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
        OperatorInput(ack=True),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and ev.reject_reason == "STUCK_ACK_IGNORED", ev

    t += dt
    _, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=7),
        OperatorInput(ack=False),
        ProposedCmd(qd=qd_zero),
        now_mono=t,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value, ev

    t += dt
    _, ev = gate.step(
        SensorFrame(q=q, qd=qd_zero, person_dist=3.0, sensor_stamp=t, seq=8),
        OperatorInput(ack=True),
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
        OperatorInput(start=True),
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
