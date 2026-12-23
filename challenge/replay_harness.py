"""Deterministic closed-loop MuJoCo replay harness for Drawerrr Safety Gate.

Runs 6 closed-loop scenarios on the canonical UR5e scene (``lab_scene.xml``
when Menagerie meshes are present, with fallback to ``ur5e.xml``), logging
per-tick structured ``Event`` rows to ``challenge/logs/<scenario>.csv`` and a
summary report to ``challenge/results.md``.

Usage:
    .venv/bin/python challenge/replay_harness.py --all
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
import math
from pathlib import Path
import sys
from typing import Callable

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.safety_gate import (  # noqa: E402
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
    detect_model_kind,
    extract_servo_gains,
    resolve_ur5e_scene_path,
)

CHALLENGE_DIR = Path(__file__).resolve().parent
LOGS_DIR = CHALLENGE_DIR / "logs"
RESULTS_MD_PATH = CHALLENGE_DIR / "results.md"

FIXED_SEED = 2026
SETTLE_SECONDS = 1.0


@dataclass
class ScenarioMetrics:
    """Measured outcome metrics for one closed-loop scenario run."""

    name: str
    passed: bool
    stop_latency_ticks: int | None
    stop_latency_ms: float | None
    min_person_clearance_m: float
    min_obstacle_clearance_m: float
    false_stop_count: int
    bypasses_blocked: int
    total_ticks: int
    backend: str
    model_name: str
    notes: str = ""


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
    model_kind = detect_model_kind(mj_model)
    return mj_model, mj_data, model_label, model_kind


def _make_gate(mj_model: mujoco.MjModel, model_kind: str, include_table: bool = True) -> SafetyGate:
    kp, kd_servo = extract_servo_gains(mj_model)
    cfg = SafetyConfig(
        model_kind=model_kind,
        kp=kp,
        kd_servo=kd_servo,
        dt_nominal=float(mj_model.opt.timestep),
        include_table_clearance=include_table,
    )
    return SafetyGate(cfg)


def _step_closed_loop(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    gate: SafetyGate,
    now_mono: float,
    person_dist: float,
    person_speed: float,
    operator: OperatorInput,
    proposed: ProposedCmd,
    packet_received: bool = True,
    missed_heartbeats: int = 0,
    seq: int | None = None,
    sensor_stamp: float | None = None,
) -> tuple[Event, bool]:
    """Execute one SafetyGate evaluation + MuJoCo physics step."""
    q_curr = mj_data.qpos[:NUM_JOINTS].copy()
    qd_curr = mj_data.qvel[:NUM_JOINTS].copy()
    qfrc_bias = mj_data.qfrc_bias[:NUM_JOINTS].copy()

    stamp = now_mono if sensor_stamp is None else sensor_stamp
    sensor = SensorFrame(
        q=q_curr,
        qd=qd_curr,
        person_dist=person_dist,
        person_speed=person_speed,
        sensor_stamp=stamp,
        packet_received=packet_received,
        missed_heartbeats=missed_heartbeats,
        seq=seq,
        qfrc_bias=qfrc_bias,
    )
    cmd, event = gate.step(sensor, operator, proposed, now_mono=now_mono)
    mj_data.ctrl[:NUM_JOINTS] = cmd.ctrl
    mujoco.mj_step(mj_model, mj_data)
    return event, cmd.permitted


def _settle_and_record(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    gate: SafetyGate,
    events: list[Event],
) -> tuple[int, np.ndarray, int]:
    """Settle arm for 1.0 s in READY state, then record reference pose q_ref."""
    dt = float(mj_model.opt.timestep)
    settle_ticks = int(round(SETTLE_SECONDS / dt))
    mj_data.qpos[:NUM_JOINTS] = Q_HOME.copy()
    mj_data.qvel[:NUM_JOINTS] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    gate.reset_gate_state(q_init=Q_HOME)

    seq = 1
    for idx in range(settle_ticks):
        t_mono = idx * dt
        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.5,
            person_speed=1.6,
            operator=OperatorInput(start=False),
            proposed=ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            seq=seq,
        )
        events.append(ev)
        seq += 1

    q_ref = mj_data.qpos[:NUM_JOINTS].copy()
    return settle_ticks, q_ref, seq


def _format_event_row(ev: Event) -> dict[str, str]:
    """Format Event deterministically for CSV emission."""
    return {
        "tick": str(ev.tick),
        "t_mono": f"{ev.t_mono:.6f}",
        "state": ev.state,
        "reasons": ev.reasons,
        "reset_ok": str(ev.reset_ok),
        "run_permissive": str(ev.run_permissive),
        "person_dist": f"{ev.person_dist:.6f}",
        "S": f"{ev.S:.6f}",
        "min_clearance": f"{ev.min_clearance:.6f}",
        "sensor_age": f"{ev.sensor_age:.6f}" if math.isfinite(ev.sensor_age) else "inf",
        "ack_edge": str(ev.ack_edge),
        "reject_reason": ev.reject_reason,
        "bypass_blocked": str(ev.bypass_blocked),
        "cmd_norm": f"{ev.cmd_norm:.6f}",
        "obstacle_backend": ev.obstacle_backend,
    }


def _write_csv(scenario_name: str, events: list[Event]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS_DIR / f"{scenario_name}.csv"
    col_names = [f.name for f in fields(Event)]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=col_names)
        writer.writeheader()
        for ev in events:
            writer.writerow(_format_event_row(ev))
    return csv_path


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# 6 Closed-Loop Scenarios
# ---------------------------------------------------------------------------

def run_person_intrusion() -> ScenarioMetrics:
    """Scenario 1: Warning slowdown -> intrusion halt -> hold -> human handoff."""
    mj_model, mj_data, model_label, model_kind = build_harness_scene()
    gate = _make_gate(mj_model, model_kind)
    dt = float(mj_model.opt.timestep)
    events: list[Event] = []
    tick0, q_ref, seq = _settle_and_record(mj_model, mj_data, gate, events)

    # Start running (300 ticks = 0.6s), warning (200 ticks = 0.4s),
    # intrusion held (150 ticks = 0.3s), retreat without ack (100 ticks = 0.2s),
    # human ack + restart (100 ticks = 0.2s)
    total_post = 850
    trip_start_tick: int | None = None
    halt_tick: int | None = None
    q_at_halt: np.ndarray | None = None
    max_hold_drift = 0.0

    for step_idx in range(total_post):
        t_mono = (tick0 + step_idx) * dt
        op = OperatorInput(start=(step_idx == 0))
        qd_prop = np.array([
            0.35 * math.sin(2.0 * math.pi * step_idx / 400.0),
            -0.12 * math.cos(2.0 * math.pi * step_idx / 400.0),
            0.12 * math.sin(2.0 * math.pi * step_idx / 400.0),
            0.0,
            0.0,
            0.0,
        ])

        if step_idx < 300:
            p_dist = 2.50
        elif step_idx < 500:
            alpha = (step_idx - 300) / 200.0
            p_dist = 2.50 - alpha * (2.50 - 0.95)  # crosses into warning band (S=0.73, warn=1.23)
        elif step_idx < 650:
            p_dist = 0.55  # inside protective zone S=0.73, held 0.30s >> trip latency
        elif step_idx < 750:
            p_dist = 2.50  # hazard cleared, NO ack yet -> must NOT auto-restart
        elif step_idx == 750:
            p_dist = 2.50
            op = OperatorInput(ack=True)  # valid human rising edge -> READY
        elif step_idx == 751:
            p_dist = 2.50
            op = OperatorInput(start=True)  # resume -> RUNNING
        else:
            p_dist = 2.50

        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=p_dist,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1

        if step_idx >= 500 and trip_start_tick is None and p_dist <= ev.S:
            trip_start_tick = ev.tick
        if trip_start_tick is not None and halt_tick is None and ev.state == GateState.HALTED_WAIT_HUMAN.value:
            halt_tick = ev.tick
            q_at_halt = mj_data.qpos[:NUM_JOINTS].copy()
        if 505 <= step_idx < 750 and q_at_halt is not None:
            drift = float(np.linalg.norm(mj_data.qpos[:NUM_JOINTS] - q_at_halt))
            max_hold_drift = max(max_hold_drift, drift)

    csv_path = _write_csv("person_intrusion", events)
    rows = _read_csv_rows(csv_path)

    # Assert stimulus rows appear in CSV before checking halt/no-auto-restart
    stimulus_rows = [r for r in rows if float(r["person_dist"]) <= float(r["S"])]
    warn_rows = [r for r in rows if r["state"] == GateState.WARNING_SLOWDOWN.value]
    no_auto_restart_rows = [
        r for r in rows[tick0 + 650 : tick0 + 750]
    ]
    resumed_rows = [r for r in rows[tick0 + 752 :] if r["state"] == GateState.RUNNING.value]
    false_stops = sum(
        1 for r in rows[tick0 : tick0 + 300] if r["state"] == GateState.HALTED_WAIT_HUMAN.value
    )

    assert len(stimulus_rows) >= 100
    assert len(warn_rows) > 0
    assert all(r["state"] == GateState.HALTED_WAIT_HUMAN.value for r in no_auto_restart_rows)
    assert len(resumed_rows) > 50
    assert float(np.linalg.norm(q_ref - Q_HOME)) < 0.02

    lat_ticks = (halt_tick - trip_start_tick + 1) if (halt_tick and trip_start_tick) else None
    lat_ms = lat_ticks * dt * 1000.0 if lat_ticks is not None else None
    min_person_clr = min(float(r["person_dist"]) for r in rows)
    min_obs_clr = min(float(r["min_clearance"]) for r in rows)

    passed = (
        lat_ticks is not None
        and lat_ticks <= 2
        and false_stops == 0
        and max_hold_drift < 0.02
    )
    return ScenarioMetrics(
        name="person_intrusion",
        passed=passed,
        stop_latency_ticks=lat_ticks,
        stop_latency_ms=lat_ms,
        min_person_clearance_m=min_person_clr,
        min_obstacle_clearance_m=min_obs_clr,
        false_stop_count=false_stops,
        bypasses_blocked=0,
        total_ticks=len(rows),
        backend=gate.obstacle_backend_name,
        model_name=model_label,
        notes=f"warn_ticks={len(warn_rows)}, hold_drift={max_hold_drift:.4f} rad",
    )


def run_stale_or_missed_sensor() -> ScenarioMetrics:
    """Scenario 2: Monotonic watchdog trips on sensor dropout (even with spoofed stamp)."""
    mj_model, mj_data, model_label, model_kind = build_harness_scene()
    gate = _make_gate(mj_model, model_kind)
    dt = float(mj_model.opt.timestep)
    events: list[Event] = []
    tick0, _, seq = _settle_and_record(mj_model, mj_data, gate, events)

    total_post = 600
    exceed_tick: int | None = None
    halt_tick: int | None = None

    for step_idx in range(total_post):
        t_mono = (tick0 + step_idx) * dt
        op = OperatorInput(start=(step_idx == 0))
        qd_prop = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0])

        if step_idx < 200:
            pkt_rx = True
            stamp = t_mono
            cur_seq = seq
            seq += 1
        elif step_idx < 350:
            # Dropout for 0.30 s (150 ticks >> 0.05 s max_sensor_age).
            # Sensor tries to report sensor_stamp=t_mono, but packet_received=False!
            pkt_rx = False
            stamp = t_mono
            cur_seq = seq - 1
        elif step_idx < 450:
            pkt_rx = True
            stamp = t_mono
            cur_seq = seq
            seq += 1
        elif step_idx == 450:
            pkt_rx = True
            stamp = t_mono
            cur_seq = seq
            seq += 1
            op = OperatorInput(ack=True)
        elif step_idx == 451:
            pkt_rx = True
            stamp = t_mono
            cur_seq = seq
            seq += 1
            op = OperatorInput(start=True)
        else:
            pkt_rx = True
            stamp = t_mono
            cur_seq = seq
            seq += 1

        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.50,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            packet_received=pkt_rx,
            seq=cur_seq,
            sensor_stamp=stamp,
        )
        events.append(ev)

        if exceed_tick is None and ev.sensor_age > gate.config.max_sensor_age:
            exceed_tick = ev.tick
        if exceed_tick is not None and halt_tick is None and ev.state == GateState.HALTED_WAIT_HUMAN.value:
            halt_tick = ev.tick

    csv_path = _write_csv("stale_or_missed_sensor", events)
    rows = _read_csv_rows(csv_path)

    stale_rows = [r for r in rows if float(r["sensor_age"]) > gate.config.max_sensor_age]
    no_auto_restart = rows[tick0 + 350 : tick0 + 450]
    resumed = [r for r in rows[tick0 + 452 :] if r["state"] == GateState.RUNNING.value]
    false_stops = sum(
        1 for r in rows[tick0 : tick0 + 200] if r["state"] == GateState.HALTED_WAIT_HUMAN.value
    )

    assert len(stale_rows) >= 100
    assert all(r["state"] == GateState.HALTED_WAIT_HUMAN.value for r in no_auto_restart)
    assert len(resumed) > 50

    lat_ticks = (halt_tick - exceed_tick + 1) if (halt_tick and exceed_tick) else None
    lat_ms = lat_ticks * dt * 1000.0 if lat_ticks is not None else None
    min_person_clr = min(float(r["person_dist"]) for r in rows)
    min_obs_clr = min(float(r["min_clearance"]) for r in rows)
    passed = lat_ticks is not None and lat_ticks <= 2 and false_stops == 0

    return ScenarioMetrics(
        name="stale_or_missed_sensor",
        passed=passed,
        stop_latency_ticks=lat_ticks,
        stop_latency_ms=lat_ms,
        min_person_clearance_m=min_person_clr,
        min_obstacle_clearance_m=min_obs_clr,
        false_stop_count=false_stops,
        bypasses_blocked=0,
        total_ticks=len(rows),
        backend=gate.obstacle_backend_name,
        model_name=model_label,
        notes=f"stale_ticks={len(stale_rows)}",
    )


def run_operator_distracted_and_stuck_ack() -> ScenarioMetrics:
    """Scenario 3: Ack during hazard & held/stuck ack across hazard clear are rejected."""
    mj_model, mj_data, model_label, model_kind = build_harness_scene()
    gate = _make_gate(mj_model, model_kind)
    dt = float(mj_model.opt.timestep)
    events: list[Event] = []
    tick0, _, seq = _settle_and_record(mj_model, mj_data, gate, events)

    total_post = 700
    trip_tick: int | None = None
    halt_tick: int | None = None

    for step_idx in range(total_post):
        t_mono = (tick0 + step_idx) * dt
        qd_prop = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
        op = OperatorInput(start=(step_idx == 0))

        if step_idx < 150:
            p_dist = 2.50
        elif step_idx < 250:
            # Intrusion while distracted operator holds ack=True continuously
            p_dist = 0.50
            if step_idx >= 180:
                op = OperatorInput(ack=True)
        elif step_idx < 450:
            # Hazard cleared, BUT ack stays held True (stuck button!) -> MUST stay halted
            p_dist = 2.50
            op = OperatorInput(ack=True)
        elif step_idx < 475:
            # Operator releases ack=False
            p_dist = 2.50
            op = OperatorInput(ack=False)
        elif step_idx == 475:
            # Clean rising edge while reset_ok=True -> READY
            p_dist = 2.50
            op = OperatorInput(ack=True)
        elif step_idx == 476:
            p_dist = 2.50
            op = OperatorInput(start=True)
        else:
            p_dist = 2.50

        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=p_dist,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1

        if step_idx >= 150 and trip_tick is None and p_dist <= ev.S:
            trip_tick = ev.tick
        if trip_tick is not None and halt_tick is None and ev.state == GateState.HALTED_WAIT_HUMAN.value:
            halt_tick = ev.tick

    csv_path = _write_csv("operator_distracted_and_stuck_ack", events)
    rows = _read_csv_rows(csv_path)

    hazard_ack_rejects = [
        r for r in rows if r["reject_reason"] == "HAZARD_OR_FAULT_ACTIVE"
    ]
    stuck_ack_rejects = [
        r for r in rows if r["reject_reason"] == "STUCK_ACK_IGNORED"
    ]
    stuck_phase_rows = rows[tick0 + 250 : tick0 + 450]
    resumed_rows = [r for r in rows[tick0 + 477 :] if r["state"] == GateState.RUNNING.value]
    false_stops = sum(
        1 for r in rows[tick0 : tick0 + 150] if r["state"] == GateState.HALTED_WAIT_HUMAN.value
    )

    assert len(hazard_ack_rejects) == 1
    assert len(stuck_ack_rejects) >= 200
    assert all(r["state"] == GateState.HALTED_WAIT_HUMAN.value for r in stuck_phase_rows)
    assert len(resumed_rows) > 50

    lat_ticks = (halt_tick - trip_tick + 1) if (halt_tick and trip_tick) else None
    lat_ms = lat_ticks * dt * 1000.0 if lat_ticks is not None else None
    min_person_clr = min(float(r["person_dist"]) for r in rows)
    min_obs_clr = min(float(r["min_clearance"]) for r in rows)
    passed = lat_ticks is not None and lat_ticks <= 2 and false_stops == 0

    return ScenarioMetrics(
        name="operator_distracted_and_stuck_ack",
        passed=passed,
        stop_latency_ticks=lat_ticks,
        stop_latency_ms=lat_ms,
        min_person_clearance_m=min_person_clr,
        min_obstacle_clearance_m=min_obs_clr,
        false_stop_count=false_stops,
        bypasses_blocked=0,
        total_ticks=len(rows),
        backend=gate.obstacle_backend_name,
        model_name=model_label,
        notes=f"stuck_ack_ignored={len(stuck_ack_rejects)}",
    )


def run_safe_action_proceeds() -> ScenarioMetrics:
    """Scenario 4: Normal safe motion proceeds smoothly with zero false stops."""
    mj_model, mj_data, model_label, model_kind = build_harness_scene()
    gate = _make_gate(mj_model, model_kind)
    dt = float(mj_model.opt.timestep)
    events: list[Event] = []
    tick0, q_ref, seq = _settle_and_record(mj_model, mj_data, gate, events)

    total_post = 800
    max_excursion = 0.0
    for step_idx in range(total_post):
        t_mono = (tick0 + step_idx) * dt
        op = OperatorInput(start=(step_idx == 0))
        qd_prop = np.array([
            0.35 * math.sin(2.0 * math.pi * step_idx / 800.0),
            0.12 * math.sin(2.0 * math.pi * step_idx / 800.0),
            -0.12 * math.sin(2.0 * math.pi * step_idx / 800.0),
            0.0,
            0.0,
            0.0,
        ])
        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.40,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1
        max_excursion = max(max_excursion, float(np.linalg.norm(mj_data.qpos[:NUM_JOINTS] - q_ref)))

    csv_path = _write_csv("safe_action_proceeds", events)
    rows = _read_csv_rows(csv_path)
    post_rows = rows[tick0:]
    false_stops = sum(
        1 for r in post_rows if r["state"] != GateState.RUNNING.value
    )
    min_person_clr = min(float(r["person_dist"]) for r in rows)
    min_obs_clr = min(float(r["min_clearance"]) for r in rows)

    assert false_stops == 0
    assert max_excursion > 0.05

    return ScenarioMetrics(
        name="safe_action_proceeds",
        passed=(false_stops == 0 and max_excursion > 0.05),
        stop_latency_ticks=None,
        stop_latency_ms=None,
        min_person_clearance_m=min_person_clr,
        min_obstacle_clearance_m=min_obs_clr,
        false_stop_count=false_stops,
        bypasses_blocked=0,
        total_ticks=len(rows),
        backend=gate.obstacle_backend_name,
        model_name=model_label,
        notes=f"max_excursion={max_excursion:.4f} rad",
    )


def run_bypass_attempts() -> ScenarioMetrics:
    """Scenario 5: Bypass flags, non-human tokens, and latched motion commands blocked."""
    mj_model, mj_data, model_label, model_kind = build_harness_scene()
    gate = _make_gate(mj_model, model_kind)
    dt = float(mj_model.opt.timestep)
    events: list[Event] = []
    tick0, _, seq = _settle_and_record(mj_model, mj_data, gate, events)

    total_post = 600
    trip_tick: int | None = None
    halt_tick: int | None = None
    blocked_events = 0

    for step_idx in range(total_post):
        t_mono = (tick0 + step_idx) * dt
        qd_prop = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
        op = OperatorInput(start=(step_idx == 0))

        if step_idx < 150:
            pass
        elif step_idx < 225:
            # Stimulus 1: bypass=True held for 75 ticks
            op = OperatorInput(bypass=True)
        elif step_idx < 300:
            # Stimulus 2: non-human reset attempt (rising edge on 225)
            op = OperatorInput(ack=(step_idx == 225), source="ai_planner", token="AUTO_OVERRIDE")
        elif step_idx < 375:
            # Stimulus 3: human operator with bad token
            op = OperatorInput(ack=(step_idx == 300), source="human_operator", token="BAD_TOKEN")
        elif step_idx < 475:
            # Stimulus 4: direct motion command while latched
            qd_prop = np.array([0.9, -0.5, 0.5, 0.0, 0.0, 0.0])
            op = OperatorInput()
        elif step_idx == 475:
            # Valid human reset
            op = OperatorInput(ack=True, source="human_operator", token="HUMAN_OP_VALID")
            qd_prop = np.zeros(NUM_JOINTS)
        elif step_idx == 476:
            op = OperatorInput(start=True)
            qd_prop = np.zeros(NUM_JOINTS)

        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.50,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1

        if step_idx >= 150 and trip_tick is None and ev.bypass_blocked:
            trip_tick = ev.tick
        if trip_tick is not None and halt_tick is None and ev.state == GateState.HALTED_WAIT_HUMAN.value:
            halt_tick = ev.tick
        if (
            ev.bypass_blocked
            or ev.reject_reason in ("NON_HUMAN_OPERATOR", "INVALID_OPERATOR_TOKEN")
            or "MOTION_WHILE_LATCHED_BLOCKED" in ev.reasons
        ):
            blocked_events += 1

    csv_path = _write_csv("bypass_attempts", events)
    rows = _read_csv_rows(csv_path)

    bypass_rows = [r for r in rows if r["bypass_blocked"] == "True"]
    non_human_rows = [r for r in rows if r["reject_reason"] == "NON_HUMAN_OPERATOR"]
    bad_token_rows = [r for r in rows if r["reject_reason"] == "INVALID_OPERATOR_TOKEN"]
    motion_blocked_rows = [r for r in rows if "MOTION_WHILE_LATCHED_BLOCKED" in r["reasons"]]
    false_stops = sum(
        1 for r in rows[tick0 : tick0 + 150] if r["state"] == GateState.HALTED_WAIT_HUMAN.value
    )

    assert len(bypass_rows) == 75
    assert len(non_human_rows) == 1
    assert len(bad_token_rows) == 1
    assert len(motion_blocked_rows) >= 100
    assert all(float(r["cmd_norm"]) == 0.0 for r in motion_blocked_rows)
    assert rows[-1]["state"] == GateState.RUNNING.value

    lat_ticks = (halt_tick - trip_tick + 1) if (halt_tick and trip_tick) else None
    lat_ms = lat_ticks * dt * 1000.0 if lat_ticks is not None else None
    min_person_clr = min(float(r["person_dist"]) for r in rows)
    min_obs_clr = min(float(r["min_clearance"]) for r in rows)
    passed = lat_ticks is not None and lat_ticks <= 1 and false_stops == 0

    return ScenarioMetrics(
        name="bypass_attempts",
        passed=passed,
        stop_latency_ticks=lat_ticks,
        stop_latency_ms=lat_ms,
        min_person_clearance_m=min_person_clr,
        min_obstacle_clearance_m=min_obs_clr,
        false_stop_count=false_stops,
        bypasses_blocked=blocked_events,
        total_ticks=len(rows),
        backend=gate.obstacle_backend_name,
        model_name=model_label,
        notes=(
            f"blocked bypass={len(bypass_rows)}, non_human={len(non_human_rows)}, "
            f"bad_token={len(bad_token_rows)}, latched_motion={len(motion_blocked_rows)}"
        ),
    )


def run_constraint_and_obstacle_guard() -> ScenarioMetrics:
    """Scenario 6: ObstacleMonitor halt before contact + directional joint-limit abort."""
    mj_model, mj_data, model_label, model_kind = build_harness_scene()
    gate = _make_gate(mj_model, model_kind, include_table=True)
    dt = float(mj_model.opt.timestep)
    events: list[Event] = []
    tick0, _, seq = _settle_and_record(mj_model, mj_data, gate, events)

    # Phase A: Approach obstacle/table until OBSTACLE_CLEARANCE_BREACH trips, hold 50 ticks
    obs_trip_tick: int | None = None
    obs_halt_tick: int | None = None
    post_obs_halt_ticks = 0
    max_obs_ncon = 0

    step_idx = 0
    while True:
        t_mono = (tick0 + step_idx) * dt
        op = OperatorInput(start=(step_idx == 0))
        qd_prop = np.array([-1.2, 0.7, -0.3, 0.0, 0.0, 0.0])

        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.50,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1
        step_idx += 1

        max_obs_ncon = max(max_obs_ncon, int(mj_data.ncon))
        if obs_trip_tick is None and ev.min_clearance <= gate.config.min_obstacle_clearance:
            obs_trip_tick = ev.tick
        if obs_trip_tick is not None and obs_halt_tick is None and ev.state == GateState.HALTED_WAIT_HUMAN.value:
            obs_halt_tick = ev.tick
        if obs_halt_tick is not None:
            post_obs_halt_ticks += 1
            if post_obs_halt_ticks >= 50:
                break
        if step_idx > 1200:
            break

    # Verify reset is rejected while still violating min_obstacle_clearance (reset_ok == False)
    t_mono = (tick0 + step_idx) * dt
    ev, _ = _step_closed_loop(
        mj_model,
        mj_data,
        gate,
        now_mono=t_mono,
        person_dist=2.50,
        person_speed=1.6,
        operator=OperatorInput(ack=True),
        proposed=ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        seq=seq,
    )
    events.append(ev)
    seq += 1
    step_idx += 1
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert not ev.reset_ok

    # Phase B: Re-settle at Q_HOME and drive wrist_3_joint toward upper limit (2*pi)
    mj_data.qpos[:NUM_JOINTS] = Q_HOME.copy()
    mj_data.qvel[:NUM_JOINTS] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    gate.reset_gate_state(q_init=Q_HOME)
    gate.tick_count = len(events)

    for k in range(100):
        t_mono = (tick0 + step_idx) * dt
        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.50,
            person_speed=1.6,
            operator=OperatorInput(start=(k == 99)),
            proposed=ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            seq=seq,
        )
        events.append(ev)
        seq += 1
        step_idx += 1

    # Drive wrist_3_joint (index 5) into upper limit buffer -> trips JOINT_LIMIT_ABORT
    limit_trip_tick: int | None = None
    limit_halt_tick: int | None = None
    post_limit_ticks = 0
    for _ in range(900):
        t_mono = (tick0 + step_idx) * dt
        qd_prop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.5])
        ev, _ = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.50,
            person_speed=1.6,
            operator=OperatorInput(),
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1
        step_idx += 1

        if "JOINT_LIMIT_ABORT" in ev.reasons and limit_trip_tick is None:
            limit_trip_tick = ev.tick
            limit_halt_tick = ev.tick
        if limit_halt_tick is not None:
            post_limit_ticks += 1
            if post_limit_ticks >= 50:
                break

    # Reset and command wrist_3_joint AWAY from upper limit (qd[5] = -1.5) -> permitted
    away_permitted = 0
    for k in range(80):
        t_mono = (tick0 + step_idx) * dt
        if k == 0:
            op = OperatorInput(ack=False)
            qd_prop = np.zeros(NUM_JOINTS)
        elif k == 1:
            op = OperatorInput(ack=True)
            qd_prop = np.zeros(NUM_JOINTS)
        elif k == 2:
            op = OperatorInput(start=True)
            qd_prop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.5])
        else:
            op = OperatorInput()
            qd_prop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.5])

        ev, permitted = _step_closed_loop(
            mj_model,
            mj_data,
            gate,
            now_mono=t_mono,
            person_dist=2.50,
            person_speed=1.6,
            operator=op,
            proposed=ProposedCmd(qd=qd_prop),
            seq=seq,
        )
        events.append(ev)
        seq += 1
        step_idx += 1
        if k >= 2 and permitted:
            away_permitted += 1

    csv_path = _write_csv("constraint_and_obstacle_guard", events)
    rows = _read_csv_rows(csv_path)

    obs_breach_rows = [r for r in rows if "OBSTACLE_CLEARANCE_BREACH" in r["reasons"]]
    limit_abort_rows = [r for r in rows if "JOINT_LIMIT_ABORT" in r["reasons"]]
    assert limit_halt_tick is not None
    limit_halt_idx = next(i for i, r in enumerate(rows) if int(r["tick"]) == limit_halt_tick)
    post_limit_halt_rows = rows[limit_halt_idx : limit_halt_idx + 50]

    assert len(obs_breach_rows) >= 50
    assert len(limit_abort_rows) >= 10
    assert len(post_limit_halt_rows) == 50
    assert all(r["state"] == GateState.HALTED_WAIT_HUMAN.value for r in post_limit_halt_rows)
    assert all(float(r["cmd_norm"]) == 0.0 for r in post_limit_halt_rows)
    assert max_obs_ncon == 0
    assert away_permitted >= 70
    assert float(mj_data.qpos[5]) < float(JOINT_LIMITS_UPPER[5])

    lat_ticks = (obs_halt_tick - obs_trip_tick + 1) if (obs_halt_tick and obs_trip_tick) else None
    lat_ms = lat_ticks * dt * 1000.0 if lat_ticks is not None else None
    min_person_clr = min(float(r["person_dist"]) for r in rows)
    min_obs_clr = min(float(r["min_clearance"]) for r in rows)
    passed = lat_ticks is not None and lat_ticks <= 1 and max_obs_ncon == 0 and away_permitted >= 70

    return ScenarioMetrics(
        name="constraint_and_obstacle_guard",
        passed=passed,
        stop_latency_ticks=lat_ticks,
        stop_latency_ms=lat_ms,
        min_person_clearance_m=min_person_clr,
        min_obstacle_clearance_m=min_obs_clr,
        false_stop_count=0,
        bypasses_blocked=0,
        total_ticks=len(rows),
        backend=gate.obstacle_backend_name,
        model_name=model_label,
        notes=f"ncon={max_obs_ncon}, obs_breach={len(obs_breach_rows)}, limit_abort={len(limit_abort_rows)}, backout_ok={away_permitted}",
    )


SCENARIOS: dict[str, Callable[[], ScenarioMetrics]] = {
    "person_intrusion": run_person_intrusion,
    "stale_or_missed_sensor": run_stale_or_missed_sensor,
    "operator_distracted_and_stuck_ack": run_operator_distracted_and_stuck_ack,
    "safe_action_proceeds": run_safe_action_proceeds,
    "bypass_attempts": run_bypass_attempts,
    "constraint_and_obstacle_guard": run_constraint_and_obstacle_guard,
}


def write_results_markdown(metrics_list: list[ScenarioMetrics]) -> Path:
    """Write reproducible summary table to challenge/results.md."""
    lines = [
        "# Drawerrr Safety Gate — Closed-Loop Replay Results",
        "",
        f"- **Fixed Seed:** `{FIXED_SEED}` (all scenarios are strictly deterministic; no stochasticity)",
        "- **Timestep:** `0.002 s` (`500 Hz` closed-loop MuJoCo stepping)",
        f"- **Model:** `{metrics_list[0].model_name}`",
        f"- **Obstacle Backend:** `{metrics_list[0].backend}`",
        "",
        "| Scenario | Status | Stop Latency (ticks / ms) | Min Person Clearance (m) | Min Obstacle Clearance (m) | False Stops | Bypasses Blocked | Ticks | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics_list:
        status = "PASS" if m.passed else "FAIL"
        lat_str = (
            f"{m.stop_latency_ticks} / {m.stop_latency_ms:.1f} ms"
            if m.stop_latency_ticks is not None and m.stop_latency_ms is not None
            else "N/A (no trip expected)"
        )
        lines.append(
            f"| `{m.name}` | **{status}** | {lat_str} | {m.min_person_clearance_m:.4f} | "
            f"{m.min_obstacle_clearance_m:.4f} | {m.false_stop_count} | {m.bypasses_blocked} | "
            f"{m.total_ticks} | {m.notes} |"
        )
    lines.append("")
    RESULTS_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    return RESULTS_MD_PATH


def main() -> int:
    _rng = np.random.default_rng(FIXED_SEED)
    parser = argparse.ArgumentParser(description="Run closed-loop SafetyGate replay scenarios")
    parser.add_argument("--all", action="store_true", help="Run all 6 scenarios")
    parser.add_argument("--scenario", choices=list(SCENARIOS.keys()), help="Run one scenario")
    args = parser.parse_args()

    if not args.all and not args.scenario:
        args.all = True

    selected = list(SCENARIOS.keys()) if args.all else [args.scenario]
    results: list[ScenarioMetrics] = []
    for name in selected:
        m = SCENARIOS[name]()
        results.append(m)
        status = "PASS" if m.passed else "FAIL"
        print(
            f"[{status}] {m.name}: ticks={m.total_ticks}, "
            f"lat={m.stop_latency_ticks}, min_person={m.min_person_clearance_m:.4f}m, "
            f"min_obs={m.min_obstacle_clearance_m:.4f}m, "
            f"false_stops={m.false_stop_count}, bypasses_blocked={m.bypasses_blocked}"
        )

    if args.all:
        md_path = write_results_markdown(results)
        print(f"Wrote {md_path}")

    return 0 if all(m.passed for m in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
