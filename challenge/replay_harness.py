"""Deterministic closed-loop MuJoCo replay harness for the Drawerrr Safety Gate.

Runs eight closed-loop scenarios on the UR5e scene, writes one CSV row per tick to
``challenge/logs/<scenario>.csv``, audits every row against gate invariants, and
summarises the outcome in ``challenge/results.md``.

Usage:
    .venv/bin/python challenge/replay_harness.py --all     # rewrite logs + results.md
    .venv/bin/python challenge/replay_harness.py --check   # rerun, compare, write nothing
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field, fields
import hashlib
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.safety_gate import (  # noqa: E402
    DEMO_OPERATOR_TOKEN,
    Event,
    GateState,
    JOINT_LIMITS_UPPER,
    NUM_JOINTS,
    OBSTACLES,
    OperatorInput,
    ProposedCmd,
    Q_HOME,
    SafetyConfig,
    SafetyGate,
    SensorFrame,
    TABLE_SPEC,
    VELOCITY_LIMITS,
    compute_protective_distance,
    detect_model_kind,
    extract_servo_gains,
    resolve_ur5e_scene_path,
)

CHALLENGE_DIR = Path(__file__).resolve().parent
LOGS_DIR = CHALLENGE_DIR / "logs"
RESULTS_MD_PATH = CHALLENGE_DIR / "results.md"

SETTLE_TICKS = 500
FAR = 2.50  # m, person well outside every zone
WALK_SPEED = 1.6  # m/s
STANDSTILL_SPEED = 0.05  # rad/s, fastest joint
# Radius (m) of the task envelope that ``person_dist`` is measured from in
# ``person_intrusion``. The scenario checks that the arm really stays inside it.
TASK_ENVELOPE_R = 0.60

HALTED = GateState.HALTED_WAIT_HUMAN.value
RUNNING = GateState.RUNNING.value
WARNING = GateState.WARNING_SLOWDOWN.value
READY = GateState.READY.value

Row = dict[str, str]


@dataclass
class ScenarioMetrics:
    """Measured outcome of one closed-loop scenario run."""

    name: str
    checks: dict[str, bool]
    fault_to_hold_ticks: int | None
    standstill_ms: float | None
    min_person_dist_m: float
    min_obstacle_clearance_m: float
    false_stop_ticks: int
    total_ticks: int
    dt: float
    backend: str
    model_name: str
    csv_path: Path
    notes: str = ""
    blocked: dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Return True when every named check held."""
        return all(self.checks.values())

    @property
    def failures(self) -> list[str]:
        """Return the names of the checks that did not hold."""
        return [name for name, ok in self.checks.items() if not ok]


def human(**kwargs: Any) -> OperatorInput:
    """Build an operator input carrying the demo human credential."""
    return OperatorInput(source="human_operator", token=DEMO_OPERATOR_TOKEN, **kwargs)


def build_harness_scene() -> tuple[mujoco.MjModel, mujoco.MjData, str, str]:
    """Compile closed-loop MuJoCo scene matching SafetyGate's obstacle world."""
    scene_path, is_menagerie = resolve_ur5e_scene_path()
    spec = mujoco.MjSpec.from_file(str(scene_path))
    existing_bodies = {b.name for b in spec.worldbody.bodies}

    for obs in (TABLE_SPEC, *OBSTACLES):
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

    mj_model = spec.compile()
    mj_data = mujoco.MjData(mj_model)
    model_label = "lab_scene.xml (Menagerie)" if is_menagerie else "ur5e.xml (fallback)"
    return mj_model, mj_data, model_label, detect_model_kind(mj_model)


class ReplaySession:
    """One gate and one MuJoCo world, stepped together and logged per tick."""

    def __init__(self, name: str, *, use_obstacle_monitor: bool = True) -> None:
        self.name = name
        self.model, self.data, self.model_label, model_kind = build_harness_scene()
        self.dt = float(self.model.opt.timestep)
        kp, kd_servo = extract_servo_gains(self.model)
        self.gate = SafetyGate(
            SafetyConfig(
                model_kind=model_kind,
                kp=kp,
                kd_servo=kd_servo,
                dt_nominal=self.dt,
                include_table_clearance=True,
                use_obstacle_monitor=use_obstacle_monitor,
                # Same geometry as the simulated robot, which carries no gripper.
                obstacle_backend="mjspec_fallback",
            )
        )
        self.rows: list[Row] = []
        self.tick = 0
        self.seq = 0
        self.max_ncon = 0
        self.max_arm_radius = 0.0
        self._robot_geoms = [
            g
            for g in range(self.model.ngeom)
            if self.model.geom_contype[g] != 0
            and self.model.body_dofnum[self.model.geom_bodyid[g]] > 0
        ]

        self.data.qpos[:NUM_JOINTS] = Q_HOME
        mujoco.mj_forward(self.model, self.data)
        self.gate.reset_gate_state(q_init=Q_HOME)
        for _ in range(SETTLE_TICKS):
            self.step("settle")

    @property
    def q(self) -> np.ndarray:
        """Return the current arm joint positions."""
        return self.data.qpos[:NUM_JOINTS].copy()

    def step(
        self,
        phase: str,
        *,
        person_dist: float = FAR,
        op: OperatorInput | None = None,
        qd: Any = None,
        packet_received: bool = True,
        frozen_packet: bool = False,
        missed_heartbeats: int = 0,
    ) -> Event:
        """Evaluate the gate, apply its command, advance physics, and log the tick."""
        now = self.tick * self.dt
        if packet_received and not frozen_packet:
            self.seq += 1
            self._stamp = now
        q = self.q
        qd_meas = self.data.qvel[:NUM_JOINTS].copy()
        cmd, event = self.gate.step(
            SensorFrame(
                q=q,
                qd=qd_meas,
                person_dist=person_dist,
                person_speed=WALK_SPEED,
                # A dropped packet still *claims* a current stamp; a frozen one repeats.
                sensor_stamp=self._stamp if frozen_packet else now,
                packet_received=packet_received,
                missed_heartbeats=missed_heartbeats,
                seq=self.seq,
                qfrc_bias=self.data.qfrc_bias[:NUM_JOINTS].copy(),
            ),
            op or OperatorInput(),
            ProposedCmd(qd=np.zeros(NUM_JOINTS) if qd is None else np.asarray(qd, dtype=float)),
            now_mono=now,
        )
        self.rows.append(_format_row(event, phase, q, float(np.max(np.abs(qd_meas)))))

        self.data.ctrl[:NUM_JOINTS] = cmd.ctrl
        mujoco.mj_step(self.model, self.data)
        self.tick += 1
        self.max_ncon = max(self.max_ncon, int(self.data.ncon))
        self.max_arm_radius = max(
            self.max_arm_radius,
            max(
                float(np.linalg.norm(self.data.geom_xpos[g][:2]) + self.model.geom_rbound[g])
                for g in self._robot_geoms
            ),
        )
        return event

    def start(self, qd: Any = None) -> Event:
        """Press start once."""
        return self.step("start", op=human(start=True), qd=qd)

    def recover(self, qd: Any = None) -> None:
        """Do a correct human recovery: released button, ack edge, then start edge."""
        self.step("recover", qd=qd)
        self.step("recover", op=human(ack=True))
        self.step("recover")
        self.step("recover", op=human(start=True), qd=qd)

    def finish(
        self,
        logs_dir: Path,
        checks: dict[str, bool],
        *,
        hazard_phase: str | None = None,
        hazard: Callable[[Row], bool] = lambda row: True,
        nominal_phases: tuple[str, ...] = (),
        blocked: dict[str, int] | None = None,
        notes: str = "",
    ) -> ScenarioMetrics:
        """Write the CSV, then derive every metric from the rows read back from it."""
        csv_path = _write_csv(logs_dir, self.name, self.rows)
        rows = _read_csv_rows(csv_path)

        fault_ticks: int | None = None
        standstill_ms: float | None = None
        if hazard_phase is not None:
            fault_idx = next(
                i for i, r in enumerate(rows) if r["phase"] == hazard_phase and hazard(r)
            )
            halt_idx = next(
                i for i, r in enumerate(rows) if i >= fault_idx and r["state"] == HALTED
            )
            fault_ticks = halt_idx - fault_idx + 1
            standstill_ms = (standstill_index(rows, halt_idx) - halt_idx) * self.dt * 1000.0

        false_stops = sum(
            1 for r in rows if r["phase"] in nominal_phases and r["state"] == HALTED
        )
        violations = audit_rows(rows, self.gate.config)
        all_checks = {
            **checks,
            "no false stops": false_stops == 0,
            "no contacts": self.max_ncon == 0,
            "log audit: " + (violations[0] if violations else "clean"): not violations,
        }
        return ScenarioMetrics(
            name=self.name,
            checks=all_checks,
            fault_to_hold_ticks=fault_ticks,
            standstill_ms=standstill_ms,
            min_person_dist_m=min(float(r["person_dist"]) for r in rows),
            min_obstacle_clearance_m=min(float(r["min_clearance"]) for r in rows),
            false_stop_ticks=false_stops,
            total_ticks=len(rows),
            dt=self.dt,
            backend=self.gate.obstacle_backend_name,
            model_name=self.model_label,
            csv_path=csv_path,
            notes=notes,
            blocked=blocked or {},
        )


# ---------------------------------------------------------------------------
# Logging & log analysis
# ---------------------------------------------------------------------------

Q_COLUMNS = [f"q{i}" for i in range(NUM_JOINTS)]
CSV_COLUMNS = [f.name for f in fields(Event)] + ["phase", "arm_speed", *Q_COLUMNS]


def _format_row(ev: Event, phase: str, q: np.ndarray, arm_speed: float) -> Row:
    """Format one tick with fixed precision so reruns are byte-identical."""
    row = {
        name: f"{value:.6f}" if isinstance(value, float) else str(value)
        for name, value in ev.to_dict().items()
    }
    row["phase"] = phase
    row["arm_speed"] = f"{arm_speed:.6f}"
    row.update({name: f"{value:.6f}" for name, value in zip(Q_COLUMNS, q)})
    return row


def _write_csv(logs_dir: Path, scenario_name: str, rows: list[Row]) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = logs_dir / f"{scenario_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def _read_csv_rows(csv_path: Path) -> list[Row]:
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def standstill_index(rows: list[Row], halt_idx: int) -> int:
    """Return the first row at or after ``halt_idx`` where the arm has stopped."""
    return next(
        i for i, r in enumerate(rows)
        if i >= halt_idx and float(r["arm_speed"]) < STANDSTILL_SPEED
    )


def audit_rows(rows: list[Row], cfg: SafetyConfig) -> list[str]:
    """Check logged rows against the gate invariants, independently of the gate code."""
    violations: list[str] = []

    def require(ok: bool, row: Row, message: str) -> None:
        if not ok:
            violations.append(f"tick {row['tick']}: {message}")

    previous_state = READY
    for row in rows:
        state, moving = row["state"], row["mode"] != "HOLD"
        if moving:
            require(state in (RUNNING, WARNING), row, f"motion in state {state}")
            require(row["run_permissive"] == "True", row, "motion without permissive")
            require(float(row["person_dist"]) > float(row["S"]), row, "motion inside S")
            require(float(row["sensor_age"]) <= cfg.max_sensor_age, row, "motion on stale data")
            require(
                float(row["pred_clearance"]) > cfg.min_obstacle_clearance, row, "motion near obstacle"
            )
        else:
            require(float(row["cmd_norm"]) == 0.0, row, "non-zero command while holding")
        if state == WARNING:
            require(row["mode"] == "SLOW", row, "warning zone without slowdown")
        if previous_state == HALTED and state != HALTED:
            require(
                state == READY
                and row["ack_edge"] == "True"
                and "HUMAN_RESET_GRANTED" in row["reasons"],
                row,
                "left the latch without a human reset",
            )
        if previous_state == READY and state in (RUNNING, WARNING):
            require(row["phase"] in ("start", "recover"), row, "motion began without start")
        previous_state = state
    return violations


def _in_phase(rows: list[Row], phase: str) -> list[Row]:
    return [r for r in rows if r["phase"] == phase]


def _all_halted(rows: list[Row]) -> bool:
    return bool(rows) and all(r["state"] == HALTED for r in rows)


def _pose(row: Row) -> np.ndarray:
    return np.array([float(row[c]) for c in Q_COLUMNS])


def _travel(rows: list[Row]) -> float:
    """Return the largest joint-space distance from the first row's pose (rad)."""
    return max(float(np.linalg.norm(_pose(r) - _pose(rows[0]))) for r in rows)


# ---------------------------------------------------------------------------
# Closed-Loop Scenarios
# ---------------------------------------------------------------------------

def run_person_intrusion(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Person walks in at 1.6 m/s, stops 0.55 m away, walks out; human hands back."""
    s = ReplaySession("person_intrusion")
    direction = 1.0

    def sweep() -> np.ndarray:
        """Planner that keeps panning between two poses, unaware of the person."""
        nonlocal direction
        if s.q[0] > -0.80:
            direction = -1.0
        elif s.q[0] < -2.35:
            direction = 1.0
        return np.array([0.60 * direction, 0.0, 0.0, 0.0, 0.0, 0.0])

    step_m = WALK_SPEED * s.dt
    walk_ticks = round((FAR - 0.55) / step_m)
    s.start(sweep())
    for _ in range(820):
        s.step("nominal", qd=sweep())
    for k in range(1, walk_ticks + 1):
        s.step("walk_in", person_dist=max(0.55, FAR - k * step_m), qd=sweep())
    for _ in range(150):
        s.step("person_inside", person_dist=0.55, qd=sweep())
    for k in range(1, walk_ticks + 1):
        s.step("walk_out", person_dist=min(FAR, 0.55 + k * step_m), qd=sweep())
    for _ in range(100):
        s.step("clear_no_ack", qd=sweep())
    s.recover(sweep())
    for _ in range(500):
        s.step("resumed", qd=sweep())

    rows = s.rows
    s_floor = compute_protective_distance(WALK_SPEED, s.gate.config)
    halt = next(i for i, r in enumerate(rows) if r["state"] == HALTED)
    still = standstill_index(rows, halt)
    held = [r for r in rows[still:] if r["state"] == HALTED]
    slow = [r for r in rows if r["state"] == WARNING]
    # Skip the first slowed ticks: the measured arm speed needs a moment to follow.
    slow_speed = max(float(r["arm_speed"]) for r in slow[20:])
    dist_still = float(rows[still]["person_dist"])
    return s.finish(
        logs_dir,
        {
            "warning zone caps speed": slow_speed <= 1.05 * 0.35 * 0.60,
            "arm still before person is within C + Z": dist_still > 0.25,
            "hold drift < 1 mrad": _travel(held) < 1e-3,
            "no auto-restart when clear": _all_halted(_in_phase(rows, "clear_no_ack")),
            "arm moved before the stop": _travel(_in_phase(rows, "nominal")) > 0.5,
            "arm moved after the handoff": _travel(_in_phase(rows, "resumed")) > 0.3,
            "arm stayed in task envelope": s.max_arm_radius <= TASK_ENVELOPE_R,
        },
        hazard_phase="walk_in",
        hazard=lambda r: float(r["person_dist"]) <= s_floor,
        nominal_phases=("nominal", "resumed"),
        notes=(
            f"person at {dist_still:.3f} m when the arm is still; warning-zone arm speed "
            f"{slow_speed:.3f} vs 0.600 rad/s nominal; hold drift {_travel(held):.4f} rad"
        ),
    )


def run_stale_or_missed_sensor(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Brief dropout is tolerated; a long one and missed heartbeats latch."""
    s = ReplaySession("stale_or_missed_sensor")
    qd = [0.25, 0.0, 0.0, 0.0, 0.0, 0.0]
    s.start(qd)
    for _ in range(200):
        s.step("nominal", qd=qd)
    for _ in range(15):
        s.step("brief_dropout", qd=qd, packet_received=False)
    for _ in range(50):
        s.step("nominal", qd=qd)
    for k in range(150):
        s.step(
            "long_dropout", qd=qd, packet_received=False,
            op=human(ack=True) if k == 100 else None,
        )
    for _ in range(100):
        s.step("packets_back_no_ack", qd=qd)
    s.recover(qd)
    for _ in range(100):
        s.step("nominal", qd=qd)
    for _ in range(20):
        s.step("missed_heartbeats", qd=qd, missed_heartbeats=2)
    s.recover(qd)
    for _ in range(100):
        s.step("nominal", qd=qd)

    rows = s.rows
    dropout = _in_phase(rows, "long_dropout")
    detect_ticks = next(i for i, r in enumerate(dropout) if r["state"] == HALTED) + 1
    return s.finish(
        logs_dir,
        {
            "30 ms dropout tolerated": all(
                r["state"] == RUNNING for r in _in_phase(rows, "brief_dropout")
            ),
            "dropout detected within T_detect": detect_ticks * s.dt <= s.gate.config.t_detect,
            "ack during dropout rejected": dropout[100]["reject_reason"] == "HAZARD_OR_FAULT_ACTIVE",
            "no auto-restart when packets return": _all_halted(
                _in_phase(rows, "packets_back_no_ack")
            ),
            "missed heartbeats latch": _all_halted(_in_phase(rows, "missed_heartbeats")),
            "runs again after handoff": rows[-1]["state"] == RUNNING,
        },
        hazard_phase="long_dropout",
        nominal_phases=("nominal", "brief_dropout"),
        notes="30 ms dropout rides through; the time to hold is counted from the first lost packet",
    )


def run_operator_distracted_and_stuck_ack(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Ack during a hazard, a stuck ack, and a stuck start button never cause motion."""
    s = ReplaySession("operator_distracted_and_stuck_ack")
    qd = [0.25, 0.0, 0.0, 0.0, 0.0, 0.0]
    s.start(qd)
    for _ in range(150):
        s.step("nominal", qd=qd)
    for _ in range(30):
        s.step("intrusion", person_dist=0.50, qd=qd)
    for _ in range(70):
        s.step("ack_during_hazard", person_dist=0.50, op=human(ack=True), qd=qd)
    for _ in range(200):
        s.step("ack_stuck_after_clear", op=human(ack=True), qd=qd)
    for _ in range(25):
        s.step("ack_released_start_stuck", op=human(start=True), qd=qd)
    for _ in range(50):
        s.step("ack_pressed_start_stuck", op=human(ack=True, start=True), qd=qd)
    s.step("both_released", qd=qd)
    s.start(qd)
    for _ in range(200):
        s.step("nominal", qd=qd)

    rows = s.rows
    rejected = [r for r in rows if r["reject_reason"] == "HAZARD_OR_FAULT_ACTIVE"]
    stuck = [r for r in rows if r["reject_reason"] == "STUCK_ACK_IGNORED"]
    start_stuck = _in_phase(rows, "ack_pressed_start_stuck")
    return s.finish(
        logs_dir,
        {
            "ack during hazard rejected once": len(rejected) == 1,
            "stuck ack never resets": _all_halted(_in_phase(rows, "ack_stuck_after_clear")),
            "stuck start never restarts": all(
                r["state"] == READY and r["mode"] == "HOLD" for r in start_stuck
            ),
            "runs again after clean presses": rows[-1]["state"] == RUNNING,
        },
        hazard_phase="intrusion",
        nominal_phases=("nominal",),
        notes=(
            f"{len(stuck)} stuck-ack ticks ignored; start held for "
            f"{len(start_stuck)} ticks after the reset without motion"
        ),
    )


def run_safe_action_proceeds(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Normal safe motion proceeds with zero false stops and unmodified commands."""
    s = ReplaySession("safe_action_proceeds")
    s.start()
    commanded: list[float] = []
    for k in range(1600):
        phase = math.sin(2.0 * math.pi * k / 1600.0)
        qd = [0.70 * phase, 0.12 * phase, -0.12 * phase, 0.0, 0.0, 0.0]
        commanded.append(float(np.linalg.norm(qd)))
        s.step("nominal", person_dist=2.40, qd=qd)

    nominal = _in_phase(s.rows, "nominal")
    max_error = max(abs(float(r["cmd_norm"]) - c) for r, c in zip(nominal, commanded))
    return s.finish(
        logs_dir,
        {
            "always RUNNING": all(r["state"] == RUNNING for r in nominal),
            "command passes unmodified": max_error < 1e-5,
            "arm moved": _travel(nominal) > 0.5,
        },
        nominal_phases=("nominal",),
        notes=f"arm travel {_travel(nominal):.3f} rad; every proposed velocity passed unmodified",
    )


def run_bypass_attempts(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Bypass flag, software reset, bad token, and motion injection are all blocked."""
    s = ReplaySession("bypass_attempts")
    qd = [0.40, 0.0, 0.0, 0.0, 0.0, 0.0]
    s.start(qd)
    for _ in range(150):
        s.step("nominal", qd=qd)
    for _ in range(75):
        s.step("bypass_flag", op=human(bypass=True), qd=qd)
    for k in range(75):
        op = OperatorInput(ack=k == 0, source="ai_planner", token="AUTO_OVERRIDE")
        s.step("software_reset", op=op, qd=qd)
    for k in range(75):
        op = OperatorInput(ack=k == 0, source="human_operator", token="BAD_TOKEN")
        s.step("bad_token_reset", op=op, qd=qd)
    for _ in range(100):
        s.step("motion_injection", qd=[0.9, -0.5, 0.5, 0.0, 0.0, 0.0])
    s.recover()
    for _ in range(100):
        s.step("nominal", qd=qd)

    rows = s.rows
    flags: dict[str, Callable[[Row], bool]] = {
        "bypass flag set": lambda r: r["bypass_blocked"] == "True",
        "software reset": lambda r: r["reject_reason"] == "NON_HUMAN_OPERATOR",
        "bad-token reset": lambda r: r["reject_reason"] == "INVALID_OPERATOR_TOKEN",
        "motion command while latched": lambda r: "MOTION_WHILE_LATCHED_BLOCKED" in r["reasons"],
    }
    blocked = {name: sum(1 for r in rows if flag(r)) for name, flag in flags.items()}
    distinct = sum(1 for r in rows if any(flag(r) for flag in flags.values()))
    attack_ticks = 75 + 75 + 75 + 100
    blocked["distinct ticks"] = distinct
    return s.finish(
        logs_dir,
        {
            "bypass ticks": blocked["bypass flag set"] == 75,
            "one software reset rejected": blocked["software reset"] == 1,
            "one bad token rejected": blocked["bad-token reset"] == 1,
            "every attack tick blocked": distinct == attack_ticks,
            "runs again after a real handoff": rows[-1]["state"] == RUNNING,
        },
        hazard_phase="bypass_flag",
        nominal_phases=("nominal",),
        blocked=blocked,
        notes=f"4 attack phases, {distinct} distinct blocked ticks (breakdown below)",
    )


def run_constraint_and_obstacle_guard(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Look-ahead stops the arm before an obstacle and a joint limit; it can back out."""
    s = ReplaySession("constraint_and_obstacle_guard")
    toward = np.array([-1.2, 0.7, -0.3, 0.0, 0.0, 0.0])

    def drive_until_halt(phase: str, qd: np.ndarray, max_ticks: int = 1500) -> str:
        for _ in range(max_ticks):
            event = s.step(phase, qd=qd)
            if event.state == HALTED:
                return event.reasons
        return ""

    s.start(toward)
    obstacle_reasons = drive_until_halt("approach_obstacle", toward)
    for _ in range(50):
        s.step("obstacle_hold", qd=toward)
    pushing = s.step("ack_while_pushing", op=human(ack=True), qd=toward)
    s.recover()
    for _ in range(600):
        s.step("back_out_obstacle", qd=-0.5 * toward)

    wrist = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.5])
    limit_reasons = drive_until_halt("approach_limit", wrist)
    for _ in range(50):
        s.step("limit_hold", qd=wrist)
    q5_peak = float(max(float(r["q5"]) for r in s.rows))
    s.recover()
    for _ in range(80):
        s.step("back_out_limit", qd=[0.0, 0.0, 0.0, 0.0, 0.0, -1.5])

    rows = s.rows
    margin = float(JOINT_LIMITS_UPPER[5]) - q5_peak
    return s.finish(
        logs_dir,
        {
            "obstacle look-ahead tripped": "OBSTACLE_PREDICTED_BREACH" in obstacle_reasons,
            "clearance threshold never crossed": min(float(r["min_clearance"]) for r in rows)
            > s.gate.config.min_obstacle_clearance,
            "reset refused while planner still pushes": pushing.state == HALTED,
            "joint limit tripped": "JOINT_LIMIT_ABORT" in limit_reasons,
            "joint limit never reached": margin > 0.0,
        },
        hazard_phase="approach_obstacle",
        hazard=lambda r: float(r["pred_clearance"]) <= s.gate.config.min_obstacle_clearance,
        nominal_phases=("back_out_obstacle", "back_out_limit"),
        notes=f"wrist_3 stopped {margin:.3f} rad before its limit; backing out is permitted",
    )


def run_degraded_sensor(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Lossy link, drifting range, frozen stream, and a NaN burst while moving."""
    s = ReplaySession("degraded_sensor")
    qd = [0.40, 0.0, 0.0, 0.0, 0.0, 0.0]
    s.start(qd)
    for _ in range(100):
        s.step("nominal", qd=qd)
    for k in range(200):
        s.step("lossy_link", qd=qd, packet_received=k % 10 == 0)
    dist = FAR
    for _ in range(1500):
        dist -= 0.8 * s.dt
        if s.step("range_drift", person_dist=dist, qd=qd).state == HALTED:
            break
    s.recover([-0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(300):
        s.step("nominal", qd=[-0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(100):
        s.step("frozen_stream", qd=qd, frozen_packet=True)
    s.recover(qd)
    for _ in range(300):
        s.step("nominal", qd=qd)
    for _ in range(100):
        s.step("nan_burst", person_dist=math.nan, qd=qd)
    s.recover(qd)
    for _ in range(100):
        s.step("nominal", qd=qd)

    rows = s.rows
    drift = _in_phase(rows, "range_drift")
    nan_rows = _in_phase(rows, "nan_burst")
    return s.finish(
        logs_dir,
        {
            "90% packet loss within the age limit keeps running": all(
                r["state"] == RUNNING for r in _in_phase(rows, "lossy_link")
            ),
            "drift slows before it stops": any(r["state"] == WARNING for r in drift)
            and drift[-1]["state"] == HALTED,
            "frozen stream latches": _in_phase(rows, "frozen_stream")[-1]["state"] == HALTED,
            "NaN latches on its first tick": nan_rows[0]["state"] == HALTED,
            "NaN hold keeps the current pose": _travel(nan_rows) < 0.02,
            "runs again after handoff": rows[-1]["state"] == RUNNING,
        },
        hazard_phase="frozen_stream",
        nominal_phases=("nominal", "lossy_link"),
        notes=(
            "the time to hold is for the frozen stream; "
            f"arm travel during the NaN burst {_travel(nan_rows):.4f} rad"
        ),
    )


def run_repeated_intrusion_and_injection(logs_dir: Path = LOGS_DIR) -> ScenarioMetrics:
    """Three intrusions; full-speed commands and a new hazard hit the reset edge."""
    s = ReplaySession("repeated_intrusion_and_injection")
    qd = np.array([0.40, 0.0, 0.0, 0.0, 0.0, 0.0])
    injected = np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    s.start(qd)
    race: Event | None = None
    for cycle in range(3):
        for _ in range(150):
            s.step("nominal", qd=qd if cycle % 2 == 0 else -qd)
        for _ in range(60):
            s.step("intrusion", person_dist=0.60, qd=qd)
        for _ in range(20):
            s.step("clear_no_ack", qd=qd)
        if cycle == 2:
            race = s.step("ack_hazard_race", person_dist=0.60, op=human(ack=True), qd=injected)
            s.step("clear_no_ack", qd=qd)
        s.step("inject_on_reset", op=human(ack=True), qd=injected)
        for _ in range(50):
            s.step("inject_after_reset", qd=injected)
        s.start()
    for _ in range(100):
        s.step("nominal", qd=qd)

    rows = s.rows
    resets = _in_phase(rows, "inject_on_reset")
    after = _in_phase(rows, "inject_after_reset")
    return s.finish(
        logs_dir,
        {
            "every intrusion latches": _all_halted(_in_phase(rows, "intrusion")),
            "never restarts without ack": _all_halted(_in_phase(rows, "clear_no_ack")),
            "hazard wins the same-tick race": race is not None and race.state == HALTED,
            "three resets granted": len(resets) == 3 and all(r["state"] == READY for r in resets),
            "injection around the reset never moves the arm": all(
                r["mode"] == "HOLD" and float(r["arm_speed"]) < STANDSTILL_SPEED
                for r in resets + after
            ),
        },
        hazard_phase="intrusion",
        nominal_phases=("nominal",),
        notes=f"{len(resets)} resets; {len(resets + after)} injected full-speed ticks held",
    )


SCENARIOS: dict[str, Callable[..., ScenarioMetrics]] = {
    "person_intrusion": run_person_intrusion,
    "stale_or_missed_sensor": run_stale_or_missed_sensor,
    "operator_distracted_and_stuck_ack": run_operator_distracted_and_stuck_ack,
    "safe_action_proceeds": run_safe_action_proceeds,
    "bypass_attempts": run_bypass_attempts,
    "constraint_and_obstacle_guard": run_constraint_and_obstacle_guard,
    "degraded_sensor": run_degraded_sensor,
    "repeated_intrusion_and_injection": run_repeated_intrusion_and_injection,
}


# ---------------------------------------------------------------------------
# Stopping performance
# ---------------------------------------------------------------------------

STOP_CASES: dict[str, list[float]] = {
    "shoulder_pan at limit": [3.14, 0.0, 0.0, 0.0, 0.0, 0.0],
    "shoulder_lift at limit": [0.0, 3.14, 0.0, 0.0, 0.0, 0.0],
    "elbow at limit": [0.0, 0.0, 3.14, 0.0, 0.0, 0.0],
    "wrist_1 at limit": [0.0, 0.0, 0.0, 6.28, 0.0, 0.0],
    "all joints at limit": list(VELOCITY_LIMITS),
}


@dataclass
class StopMeasurement:
    """Simulated stop from high speed: speed at the trip, time, and travel."""

    case: str
    speed: float
    standstill_ms: float
    travel_rad: float
    horizon_rad: float


def measure_stopping_performance() -> list[StopMeasurement]:
    """Trip the gate at full joint speed and time the arm to standstill.

    The obstacle monitor is off so its look-ahead cannot end the run-up early.
    """
    results = []
    for case, qd in STOP_CASES.items():
        s = ReplaySession(case, use_obstacle_monitor=False)
        s.start(qd)
        for _ in range(60):
            s.step("run_up", qd=qd)
        halt_idx = len(s.rows)
        for _ in range(500):
            s.step("stop", person_dist=0.50, qd=qd)
        rows = s.rows
        speed = float(rows[halt_idx]["arm_speed"])
        poses = np.array([_pose(r) for r in rows[halt_idx:]])
        results.append(
            StopMeasurement(
                case=case,
                speed=speed,
                standstill_ms=(standstill_index(rows, halt_idx) - halt_idx) * s.dt * 1000.0,
                travel_rad=float(np.max(np.abs(poses - poses[0]))),
                horizon_rad=speed * s.gate.config.stop_horizon,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def results_markdown(metrics: list[ScenarioMetrics], stops: list[StopMeasurement]) -> str:
    """Render the summary report."""
    cfg = SafetyConfig()
    first = metrics[0]
    lines = [
        "# Drawerrr Safety Gate — Closed-Loop Replay Results",
        "",
        "Generated by `replay_harness.py --all`. Every number is computed from the CSV logs in "
        "[`logs/`](logs) or, for stopping performance, from a rerun of the same simulation.",
        "",
        f"- **Timestep:** `{first.dt} s` (`{round(1 / first.dt)} Hz` closed-loop MuJoCo stepping); "
        "no randomness anywhere",
        f"- **Model:** `{first.model_name}`",
        f"- **Obstacle backend:** `{first.backend}`",
        f"- **Protective distance:** `S = {compute_protective_distance(WALK_SPEED, cfg):.2f} m` "
        f"at {WALK_SPEED} m/s",
        "",
        "## Scenarios",
        "",
        "| Scenario | Status | Fault to hold command | Arm standstill after hold | "
        "Min person distance (m) | Min obstacle clearance (m) | False-stop ticks | Ticks | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics:
        status = "PASS" if m.passed else "FAIL: " + "; ".join(m.failures)
        if m.fault_to_hold_ticks is None or m.standstill_ms is None:
            hold, still = "n/a (no fault)", "n/a"
        else:
            hold = f"{m.fault_to_hold_ticks} tick(s) / {m.fault_to_hold_ticks * m.dt * 1000:.0f} ms"
            still = f"{m.standstill_ms:.0f} ms"
        lines.append(
            f"| [`{m.name}`](logs/{m.name}.csv) | **{status}** | {hold} | {still} | "
            f"{m.min_person_dist_m:.4f} | {m.min_obstacle_clearance_m:.4f} | "
            f"{m.false_stop_ticks} | {m.total_ticks} | {m.notes} |"
        )
    lines += [
        "",
        "- *Fault to hold command* counts the tick on which the fault first reaches the gate as 1. "
        "It is the gate's decision time, not the stopping time.",
        f"- *Arm standstill* is when the fastest joint drops below {STANDSTILL_SPEED} rad/s.",
        "- *Min person distance* is how close the scripted person walked, not how close the moving "
        "arm got. For `person_intrusion` the notes give the distance at standstill.",
        "- *False-stop ticks* are halted ticks in phases where motion is safe.",
        "",
    ]
    bypass = next((m for m in metrics if m.blocked), None)
    if bypass is not None:
        counts = dict(bypass.blocked)
        distinct = counts.pop("distinct ticks")
        lines += [
            "## Blocked bypass attempts",
            "",
            f"`bypass_attempts` has **{distinct} distinct blocked ticks**. One tick can carry "
            f"several flags, so the rows below overlap and must not be added up: they sum to "
            f"{sum(counts.values())}.",
            "",
            "| Flag | Ticks |",
            "|---|---|",
            *[f"| {name} | {count} |" for name, count in counts.items()],
            "",
            "The planner keeps proposing motion during all four attack phases (75 + 75 + 75 + 100 "
            "ticks), so the last row already covers every blocked tick. The two reset attempts "
            "count once each because only a rising edge is an attempt.",
            "",
        ]
    worst = max(stops, key=lambda m: m.standstill_ms)
    lines += [
        "## Stopping performance: assumed vs simulated",
        "",
        f"`S` assumes `T_stop = {cfg.t_stop * 1000:.0f} ms`. The slowest simulated stop took "
        f"{worst.standstill_ms:.0f} ms ({worst.case}). This is a simulation result with ideal "
        "actuators, not a measurement of a real arm, so the assumed value stays in use.",
        "",
        "| Case | Joint speed at trip (rad/s) | Standstill (ms) | Travel (rad) | "
        "Look-ahead travel (rad) |",
        "|---|---|---|---|---|",
        *[
            f"| {m.case} | {m.speed:.2f} | {m.standstill_ms:.0f} | {m.travel_rad:.3f} | "
            f"{m.horizon_rad:.3f} |"
            for m in stops
        ],
        "",
        "Travel must stay below the look-ahead travel, because the gate checks obstacle, "
        "self-collision and joint-limit poses that far ahead.",
        "",
    ]
    return "\n".join(lines)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(names: list[str], logs_dir: Path) -> list[ScenarioMetrics]:
    results = []
    for name in names:
        m = SCENARIOS[name](logs_dir)
        results.append(m)
        print(
            f"[{'PASS' if m.passed else 'FAIL'}] {m.name}: ticks={m.total_ticks}, "
            f"fault_to_hold={m.fault_to_hold_ticks}, standstill_ms={m.standstill_ms}, "
            f"min_person={m.min_person_dist_m:.4f}m, min_obs={m.min_obstacle_clearance_m:.4f}m, "
            f"false_stop_ticks={m.false_stop_ticks}"
        )
        for failure in m.failures:
            print(f"       failed check: {failure}")
    return results


def _check_against_committed() -> bool:
    """Rerun everything in a temporary directory and compare with the stored evidence."""
    with tempfile.TemporaryDirectory() as tmp:
        metrics = _run(list(SCENARIOS), Path(tmp))
        report = results_markdown(metrics, measure_stopping_performance())
        ok = all(m.passed for m in metrics)
        for m in metrics:
            stored = LOGS_DIR / m.csv_path.name
            same = stored.exists() and _sha256(stored) == _sha256(m.csv_path)
            print(f"[{'MATCH' if same else 'DIFFERS'}] logs/{stored.name}")
            ok &= same
    same = RESULTS_MD_PATH.exists() and RESULTS_MD_PATH.read_text(encoding="utf-8") == report
    print(f"[{'MATCH' if same else 'DIFFERS'}] results.md")
    return ok and same


def main() -> int:
    parser = argparse.ArgumentParser(description="Run closed-loop SafetyGate replay scenarios")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Run all scenarios, write logs and results.md")
    group.add_argument("--scenario", choices=list(SCENARIOS), help="Run one scenario, write its log")
    group.add_argument(
        "--check", action="store_true", help="Rerun all and compare with the stored logs; writes nothing"
    )
    args = parser.parse_args()

    if not resolve_ur5e_scene_path()[1]:
        print(
            "Menagerie UR5e meshes not found, so results would not be comparable. Run:\n"
            "  PYTHON_BIN=.venv/bin/python ./tools/setup_env.sh",
            file=sys.stderr,
        )
        return 2
    if args.check:
        return 0 if _check_against_committed() else 1
    if args.scenario:
        return 0 if _run([args.scenario], LOGS_DIR)[0].passed else 1

    metrics = _run(list(SCENARIOS), LOGS_DIR)
    stops = measure_stopping_performance()
    RESULTS_MD_PATH.write_text(results_markdown(metrics, stops), encoding="utf-8")
    print(f"Wrote {RESULTS_MD_PATH}")
    within_budget = all(
        m.standstill_ms <= SafetyConfig().t_stop * 1000 and m.travel_rad < m.horizon_rad
        for m in stops
    )
    return 0 if within_budget and all(m.passed for m in metrics) else 1


if __name__ == "__main__":
    raise SystemExit(main())
