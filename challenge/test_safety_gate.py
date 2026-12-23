"""Comprehensive pytest suite for Drawerrr Safety Gate (>= 25 tests)."""

from __future__ import annotations

from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import b3_constraints  # noqa: E402
import ur5e_common  # noqa: E402
from challenge import replay_harness  # noqa: E402
from challenge.safety_gate import (  # noqa: E402
    FALLBACK_UR5E_XML,
    GateState,
    JOINT_LIMITS_LOWER,
    JOINT_LIMITS_UPPER,
    LAB2_SRC_DIR,
    NUM_JOINTS,
    ObstacleMonitor,
    OperatorInput,
    ProposedCmd,
    Q_HOME,
    SafetyConfig,
    SafetyGate,
    SensorFrame,
    compute_protective_distance,
    detect_model_kind,
    extract_servo_gains,
)


def _running_gate(
    *,
    use_obstacle_monitor: bool = False,
    model_kind: str = "servo",
    **cfg_kwargs,
) -> tuple[SafetyGate, float]:
    """Create a SafetyGate transitioned to RUNNING at t=0.0."""
    cfg = SafetyConfig(
        use_obstacle_monitor=use_obstacle_monitor,
        model_kind=model_kind,
        **cfg_kwargs,
    )
    gate = SafetyGate(cfg)
    _, ev = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=0.0, seq=1),
        OperatorInput(start=True),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=0.0,
    )
    assert ev.state == GateState.RUNNING.value
    return gate, 0.002


# ---------------------------------------------------------------------------
# Import & Backend Architecture Tests
# ---------------------------------------------------------------------------


def test_ur5e_common_resolves_to_lab2() -> None:
    assert Path(ur5e_common.__file__).resolve().is_relative_to(LAB2_SRC_DIR.resolve())
    assert hasattr(b3_constraints, "safe_command")


def test_obstacle_monitor_mjspec_fallback_clearance() -> None:
    mon = ObstacleMonitor(backend="mjspec_fallback", include_table=False)
    assert mon.backend_name == "mjspec_fallback"
    clr = mon.min_clearance(Q_HOME)
    assert 0.25 < clr < 0.40


def test_obstacle_monitor_ur5e_xml_fallback_works() -> None:
    mon = ObstacleMonitor(
        backend="mjspec_fallback",
        include_table=True,
        scene_path=FALLBACK_UR5E_XML,
    )
    assert mon.backend_name == "mjspec_fallback"
    clr = mon.min_clearance(Q_HOME)
    assert 0.05 < clr < 0.20


def test_obstacle_monitor_lab4_raises_when_robotiq_missing() -> None:
    with pytest.raises(RuntimeError, match="robotiq_2f85"):
        ObstacleMonitor(backend="lab4")


# ---------------------------------------------------------------------------
# Protective Zone & Warning Slowdown Tests
# ---------------------------------------------------------------------------


def test_protective_distance_floors_person_speed_at_1_6() -> None:
    cfg = SafetyConfig()
    s_slow = compute_protective_distance(0.2, cfg)
    s_floor = compute_protective_distance(1.6, cfg)
    s_fast = compute_protective_distance(2.6, cfg)
    assert np.isclose(s_slow, s_floor)
    assert np.isclose(s_floor, 1.6 * (cfg.t_detect + cfg.t_stop) + cfg.c_intrusion + cfg.z_robot)
    assert s_fast > s_floor


def test_warning_slowdown_scales_velocity_and_recovers_without_latch() -> None:
    gate, dt = _running_gate()
    prop = ProposedCmd(qd=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    cmd_warn, ev_warn = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=1.0, sensor_stamp=dt, seq=2),
        OperatorInput(),
        prop,
        now_mono=dt,
    )
    assert ev_warn.state == GateState.WARNING_SLOWDOWN.value
    assert cmd_warn.mode == "SLOW"
    assert cmd_warn.permitted
    assert np.isclose(cmd_warn.qd[0], gate.config.warn_vel_scale, atol=1e-4)

    cmd_ok, ev_ok = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=2 * dt, seq=3),
        OperatorInput(),
        prop,
        now_mono=2 * dt,
    )
    assert ev_ok.state == GateState.RUNNING.value
    assert cmd_ok.mode == "FULL"


# ---------------------------------------------------------------------------
# Monotonic Watchdog & Input Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sensor_kwargs",
    [
        {"person_dist": float("nan")},
        {"person_dist": float("inf")},
        {"person_speed": float("nan")},
        {"q": np.array([np.nan, 0, 0, 0, 0, 0])},
        {"qd": np.array([0, np.inf, 0, 0, 0, 0])},
        {"sensor_stamp": float("nan")},
        {"qfrc_bias": np.array([0, 0, np.nan, 0, 0, 0])},
    ],
)
def test_nan_inf_sensor_fields_halt_immediately(bad_sensor_kwargs: dict) -> None:
    gate, dt = _running_gate()
    kwargs = dict(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=dt, seq=2)
    kwargs.update(bad_sensor_kwargs)
    cmd, ev = gate.step(
        SensorFrame(**kwargs),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.4, 0, 0, 0, 0, 0])),
        now_mono=dt,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "SENSOR_NAN_INF" in ev.reasons
    assert not cmd.permitted
    assert np.allclose(cmd.qd, 0.0)


@pytest.mark.parametrize("bad_now", [0.0, -0.002, float("nan"), float("inf")])
def test_zero_negative_nonfinite_dt_halts(bad_now: float) -> None:
    gate, _ = _running_gate()
    cmd, ev = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=0.002, seq=2),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.3, 0, 0, 0, 0, 0])),
        now_mono=bad_now,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "INVALID_DT" in ev.reasons
    assert not cmd.permitted


@pytest.mark.parametrize(
    "out_of_range",
    [
        {"person_dist": -0.1},
        {"person_dist": 100.0},
        {"person_speed": -1.0},
        {"person_speed": 25.0},
    ],
)
def test_out_of_range_sensor_halts(out_of_range: dict) -> None:
    gate, dt = _running_gate()
    kwargs = dict(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=dt, seq=2)
    kwargs.update(out_of_range)
    cmd, ev = gate.step(
        SensorFrame(**kwargs),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.2, 0, 0, 0, 0, 0])),
        now_mono=dt,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "SENSOR_OUT_OF_RANGE" in ev.reasons
    assert not cmd.permitted


def test_watchdog_ignores_spoofed_sensor_stamp_when_no_packet() -> None:
    gate, dt = _running_gate(max_sensor_age=0.01)
    t = 0.0
    ev = None
    for i in range(1, 10):
        t += dt
        # Sensor tries to lie by setting sensor_stamp=t even though packet_received=False
        _, ev = gate.step(
            SensorFrame(
                q=Q_HOME.copy(),
                qd=np.zeros(NUM_JOINTS),
                person_dist=2.5,
                sensor_stamp=t,
                packet_received=False,
                seq=1,
            ),
            OperatorInput(),
            ProposedCmd(qd=np.array([0.2, 0, 0, 0, 0, 0])),
            now_mono=t,
        )
    assert ev is not None
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "SENSOR_STALE" in ev.reasons
    assert ev.sensor_age > 0.01


def test_backwards_sensor_stamp_and_seq_rejected() -> None:
    gate, dt = _running_gate()
    _, ev1 = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=0.5, seq=10),
        OperatorInput(),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=dt,
    )
    assert ev1.state == GateState.RUNNING.value

    _, ev2 = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=0.4, seq=11),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.2, 0, 0, 0, 0, 0])),
        now_mono=2 * dt,
    )
    assert ev2.state == GateState.HALTED_WAIT_HUMAN.value
    assert "SENSOR_BACKWARDS_STAMP" in ev2.reasons


def test_missed_heartbeat_trips_gate() -> None:
    gate, dt = _running_gate(max_missed_heartbeats=2)
    _, ev = gate.step(
        SensorFrame(
            q=Q_HOME.copy(),
            qd=np.zeros(NUM_JOINTS),
            person_dist=2.5,
            sensor_stamp=dt,
            missed_heartbeats=2,
            seq=2,
        ),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.2, 0, 0, 0, 0, 0])),
        now_mono=dt,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "MISSED_HEARTBEAT" in ev.reasons


# ---------------------------------------------------------------------------
# Human Handoff, Latching, Races & Security Tests
# ---------------------------------------------------------------------------


def test_reset_ok_vs_run_permissive_split_on_hazard_clear() -> None:
    gate, dt = _running_gate()
    _, ev_trip = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=0.4, sensor_stamp=dt, seq=2),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.3, 0, 0, 0, 0, 0])),
        now_mono=dt,
    )
    assert ev_trip.state == GateState.HALTED_WAIT_HUMAN.value
    assert not ev_trip.reset_ok
    assert not ev_trip.run_permissive

    # Hazard clears without human ack -> reset_ok=True, run_permissive=False (latched!)
    _, ev_clr = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=2 * dt, seq=3),
        OperatorInput(),
        ProposedCmd(qd=np.array([0.3, 0, 0, 0, 0, 0])),
        now_mono=2 * dt,
    )
    assert ev_clr.state == GateState.HALTED_WAIT_HUMAN.value
    assert ev_clr.reset_ok
    assert not ev_clr.run_permissive


def test_hazard_ack_same_tick_race_stays_halted() -> None:
    gate, dt = _running_gate()
    # Trip first
    gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=0.4, sensor_stamp=dt, seq=2),
        OperatorInput(),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=dt,
    )
    # Same tick: person still in zone (or re-intrudes) while operator pulses ack=True
    cmd, ev = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=0.6, sensor_stamp=2 * dt, seq=3),
        OperatorInput(ack=True),
        ProposedCmd(qd=np.array([0.5, 0, 0, 0, 0, 0])),
        now_mono=2 * dt,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert ev.ack_edge
    assert ev.reject_reason == "HAZARD_OR_FAULT_ACTIVE"
    assert not cmd.permitted


def test_stuck_ack_ignored_until_released_and_repressed() -> None:
    gate, dt = _running_gate()
    t = dt
    # Intrusion + ack pressed during hazard
    gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=0.4, sensor_stamp=t, seq=2),
        OperatorInput(ack=True),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=t,
    )
    # Hazard clears while ack remains held True -> MUST stay halted!
    for s in range(3, 8):
        t += dt
        _, ev = gate.step(
            SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=s),
            OperatorInput(ack=True),
            ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            now_mono=t,
        )
        assert ev.state == GateState.HALTED_WAIT_HUMAN.value
        assert ev.reject_reason == "STUCK_ACK_IGNORED"

    # Release ack=False
    t += dt
    _, ev_rel = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=8),
        OperatorInput(ack=False),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=t,
    )
    assert ev_rel.state == GateState.HALTED_WAIT_HUMAN.value

    # Clean rising edge ack=True -> READY
    t += dt
    _, ev_ok = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=9),
        OperatorInput(ack=True),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=t,
    )
    assert ev_ok.state == GateState.READY.value
    assert ev_ok.ack_edge
    assert ev_ok.run_permissive


def test_repeated_intrusion_halt_reset_cycle() -> None:
    gate, dt = _running_gate()
    t = 0.0
    seq = 2
    for cycle in range(2):
        # Intrude
        t += dt
        _, ev = gate.step(
            SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=0.5, sensor_stamp=t, seq=seq),
            OperatorInput(),
            ProposedCmd(qd=np.array([0.3, 0, 0, 0, 0, 0])),
            now_mono=t,
        )
        seq += 1
        assert ev.state == GateState.HALTED_WAIT_HUMAN.value

        # Clear + ack rising edge + start
        t += dt
        _, ev_ack = gate.step(
            SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=seq),
            OperatorInput(ack=True),
            ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            now_mono=t,
        )
        seq += 1
        assert ev_ack.state == GateState.READY.value

        t += dt
        _, ev_run = gate.step(
            SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=seq),
            OperatorInput(ack=False, start=True),
            ProposedCmd(qd=np.array([0.3, 0, 0, 0, 0, 0])),
            now_mono=t,
        )
        seq += 1
        assert ev_run.state == GateState.RUNNING.value


def test_bypass_nonhuman_and_motion_while_latched_blocked() -> None:
    gate, dt = _running_gate()
    cmd1, ev1 = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=dt, seq=2),
        OperatorInput(bypass=True),
        ProposedCmd(qd=np.array([0.5, 0, 0, 0, 0, 0])),
        now_mono=dt,
    )
    assert ev1.bypass_blocked
    assert ev1.state == GateState.HALTED_WAIT_HUMAN.value
    assert not cmd1.permitted

    cmd2, ev2 = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=2 * dt, seq=3),
        OperatorInput(ack=True, source="planner_node", token="OVERRIDE"),
        ProposedCmd(qd=np.array([0.5, 0, 0, 0, 0, 0])),
        now_mono=2 * dt,
    )
    assert ev2.reject_reason == "NON_HUMAN_OPERATOR"
    assert "MOTION_WHILE_LATCHED_BLOCKED" in ev2.reasons
    assert np.allclose(cmd2.qd, 0.0)


# ---------------------------------------------------------------------------
# Directional Joint Limits, Self-Collision & Model-Aware Hold Tests
# ---------------------------------------------------------------------------


def test_directional_joint_limit_allows_backing_out_aborts_entering() -> None:
    gate, dt = _running_gate()
    q_near_upper = Q_HOME.copy()
    q_near_upper[5] = JOINT_LIMITS_UPPER[5] - 0.03

    # Moving AWAY from upper limit (qd[5] < 0) is permitted
    cmd_out, ev_out = gate.step(
        SensorFrame(q=q_near_upper, qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=dt, seq=2),
        OperatorInput(),
        ProposedCmd(qd=np.array([0, 0, 0, 0, 0, -0.5])),
        now_mono=dt,
    )
    assert ev_out.state == GateState.RUNNING.value
    assert cmd_out.permitted

    # Moving INTO upper limit (qd[5] > 0) aborts
    cmd_in, ev_in = gate.step(
        SensorFrame(q=q_near_upper, qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=2 * dt, seq=3),
        OperatorInput(),
        ProposedCmd(qd=np.array([0, 0, 0, 0, 0, 0.5])),
        now_mono=2 * dt,
    )
    assert ev_in.state == GateState.HALTED_WAIT_HUMAN.value
    assert "JOINT_LIMIT_ABORT" in ev_in.reasons
    assert not cmd_in.permitted


def test_self_collision_trips_gate() -> None:
    gate, dt = _running_gate()
    q_folded = np.array([0.0, -np.pi / 2, np.pi, -np.pi / 2, 0.0, 0.0])
    cmd, ev = gate.step(
        SensorFrame(q=q_folded, qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=dt, seq=2),
        OperatorInput(),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=dt,
    )
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "SELF_COLLISION" in ev.reasons
    assert not cmd.permitted


def test_model_aware_hold_drift_servo_and_motor() -> None:
    # 1. Servo model (lab_scene.xml)
    mj_model, mj_data, _, model_kind = replay_harness.build_harness_scene()
    assert model_kind == "servo"
    kp, kd_servo = extract_servo_gains(mj_model)
    gate_servo = SafetyGate(
        SafetyConfig(use_obstacle_monitor=False, model_kind="servo", kp=kp, kd_servo=kd_servo)
    )
    mj_data.qpos[:NUM_JOINTS] = Q_HOME.copy()
    mj_data.qvel[:NUM_JOINTS] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    gate_servo.reset_gate_state(Q_HOME)

    dt = float(mj_model.opt.timestep)
    for k in range(1000):  # 2.0 s closed-loop hold
        cmd, ev = gate_servo.step(
            SensorFrame(
                q=mj_data.qpos[:NUM_JOINTS].copy(),
                qd=mj_data.qvel[:NUM_JOINTS].copy(),
                person_dist=2.5,
                sensor_stamp=k * dt,
                seq=k + 1,
                qfrc_bias=mj_data.qfrc_bias[:NUM_JOINTS].copy(),
            ),
            OperatorInput(),
            ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            now_mono=k * dt,
        )
        assert ev.state == GateState.READY.value
        assert not np.allclose(cmd.ctrl, 0.0)  # never raw ctrl=0 on position servo
        mj_data.ctrl[:NUM_JOINTS] = cmd.ctrl
        mujoco.mj_step(mj_model, mj_data)
    servo_drift = float(np.linalg.norm(mj_data.qpos[:NUM_JOINTS] - Q_HOME))
    assert servo_drift < 0.005

    # 2. Torque motor model (ur5e.xml fallback)
    m_mot = mujoco.MjModel.from_xml_path(str(FALLBACK_UR5E_XML))
    d_mot = mujoco.MjData(m_mot)
    assert detect_model_kind(m_mot) == "motor"
    gate_motor = SafetyGate(SafetyConfig(use_obstacle_monitor=False, model_kind="motor"))
    d_mot.qpos[:NUM_JOINTS] = Q_HOME.copy()
    d_mot.qvel[:NUM_JOINTS] = 0.0
    mujoco.mj_forward(m_mot, d_mot)
    gate_motor.reset_gate_state(Q_HOME)

    dt_m = float(m_mot.opt.timestep)
    for k in range(1000):
        cmd, _ = gate_motor.step(
            SensorFrame(
                q=d_mot.qpos[:NUM_JOINTS].copy(),
                qd=d_mot.qvel[:NUM_JOINTS].copy(),
                person_dist=2.5,
                sensor_stamp=k * dt_m,
                seq=k + 1,
                qfrc_bias=d_mot.qfrc_bias[:NUM_JOINTS].copy(),
            ),
            OperatorInput(),
            ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            now_mono=k * dt_m,
        )
        d_mot.ctrl[:NUM_JOINTS] = cmd.ctrl
        mujoco.mj_step(m_mot, d_mot)
    motor_drift = float(np.linalg.norm(d_mot.qpos[:NUM_JOINTS] - Q_HOME))
    assert motor_drift < 0.01


# ---------------------------------------------------------------------------
# End-to-End Closed-Loop Replay Scenario Tests (6 Scenarios)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario_name", list(replay_harness.SCENARIOS.keys()))
def test_replay_scenario_passes_and_emits_csv(scenario_name: str) -> None:
    metrics = replay_harness.SCENARIOS[scenario_name]()
    assert metrics.passed, f"{scenario_name} failed: {metrics}"
    csv_path = replay_harness.LOGS_DIR / f"{scenario_name}.csv"
    assert csv_path.exists() and csv_path.stat().st_size > 1000
    rows = replay_harness._read_csv_rows(csv_path)
    assert np.isclose(
        metrics.min_person_clearance_m,
        min(float(r["person_dist"]) for r in rows),
        atol=1e-6,
    )
    assert np.isclose(
        metrics.min_obstacle_clearance_m,
        min(float(r["min_clearance"]) for r in rows),
        atol=1e-6,
    )
