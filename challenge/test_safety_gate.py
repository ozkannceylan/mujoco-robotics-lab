"""Unit, regression, and closed-loop tests for the Drawerrr Safety Gate."""

from __future__ import annotations

import math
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
from challenge import render_frames, replay_harness, safety_gate  # noqa: E402
from challenge.replay_harness import human  # noqa: E402
from challenge.safety_gate import (  # noqa: E402
    FALLBACK_UR5E_XML,
    GateState,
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
    VELOCITY_LIMITS,
    compute_protective_distance,
    detect_model_kind,
    extract_servo_gains,
    resolve_ur5e_scene_path,
)

DT = 0.002
needs_menagerie = pytest.mark.skipif(
    not resolve_ur5e_scene_path()[1], reason="Menagerie UR5e not fetched (tools/setup_env.sh)"
)


def _sensor(t: float, seq: int | None, *, person_dist: float = 2.5, **kwargs) -> SensorFrame:
    """Build a healthy sensor frame at time ``t``; keyword arguments override fields."""
    fields = dict(
        q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=person_dist, sensor_stamp=t, seq=seq
    )
    fields.update(kwargs)
    return SensorFrame(**fields)


def _joint(index: int, value: float) -> np.ndarray:
    """Return a joint vector with one non-zero entry."""
    out = np.zeros(NUM_JOINTS)
    out[index] = value
    return out


def _still() -> ProposedCmd:
    return ProposedCmd(qd=np.zeros(NUM_JOINTS))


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
    # Buttons must be seen released before a start edge counts.
    gate.step(_sensor(-DT, 0), OperatorInput(), _still(), now_mono=-DT)
    _, ev = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=0.0, seq=1),
        human(start=True),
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


def test_obstacle_monitor_lab4_raises_when_robotiq_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(safety_gate, "ROBOTIQ_2F85_XML", tmp_path / "robotiq_2f85" / "2f85.xml")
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
        human(ack=True),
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
        human(ack=True),
        ProposedCmd(qd=np.zeros(NUM_JOINTS)),
        now_mono=t,
    )
    # Hazard clears while ack remains held True -> MUST stay halted!
    for s in range(3, 8):
        t += dt
        _, ev = gate.step(
            SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=s),
            human(ack=True),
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
        human(ack=True),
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
            human(ack=True),
            ProposedCmd(qd=np.zeros(NUM_JOINTS)),
            now_mono=t,
        )
        seq += 1
        assert ev_ack.state == GateState.READY.value

        t += dt
        _, ev_run = gate.step(
            SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=t, seq=seq),
            human(ack=False, start=True),
            ProposedCmd(qd=np.array([0.3, 0, 0, 0, 0, 0])),
            now_mono=t,
        )
        seq += 1
        assert ev_run.state == GateState.RUNNING.value


def test_bypass_nonhuman_and_motion_while_latched_blocked() -> None:
    gate, dt = _running_gate()
    cmd1, ev1 = gate.step(
        SensorFrame(q=Q_HOME.copy(), qd=np.zeros(NUM_JOINTS), person_dist=2.5, sensor_stamp=dt, seq=2),
        human(bypass=True),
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


@needs_menagerie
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
# Regression tests: each of these failed on the first version of the gate
# ---------------------------------------------------------------------------


def test_default_backend_does_not_depend_on_files_on_disk() -> None:
    # tools/setup_env.sh also fetches the Robotiq gripper; that must not change
    # which geometry the gate protects.
    assert ObstacleMonitor().backend_name == "mjspec_fallback"


@pytest.mark.parametrize("bad", [{"person_dist": math.nan}, {"q": np.full(NUM_JOINTS, np.nan)}])
def test_corrupt_sensor_mid_motion_holds_current_pose_not_start_pose(bad: dict) -> None:
    gate, _ = _running_gate()
    q = Q_HOME.copy()
    for k in range(1, 400):
        q[0] = Q_HOME[0] + 0.002 * k
        qd = _joint(0, 1.0)
        gate.step(_sensor(k * DT, k + 1, q=q.copy(), qd=qd), OperatorInput(), ProposedCmd(qd=qd), k * DT)
    fields = {"q": q.copy(), **bad}
    cmd, ev = gate.step(_sensor(400 * DT, 401, **fields), OperatorInput(), _still(), 400 * DT)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert np.max(np.abs(cmd.q_des - q)) < 0.005


@pytest.mark.parametrize("use_seq", [True, False])
def test_frozen_stream_with_repeated_stamp_goes_stale(use_seq: bool) -> None:
    gate, _ = _running_gate()
    for k in range(1, 40):
        # Packets keep arriving, but the source repeats its first stamp.
        _, ev = gate.step(_sensor(0.0, 1 + k if use_seq else None), OperatorInput(), _still(), k * DT)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "SENSOR_STALE" in ev.reasons


def test_warning_zone_caps_speed_of_a_too_fast_proposal() -> None:
    gate, dt = _running_gate()
    cmd, ev = gate.step(
        _sensor(dt, 2, person_dist=1.0), OperatorInput(), ProposedCmd(qd=_joint(0, 30.0)), dt
    )
    assert ev.state == GateState.WARNING_SLOWDOWN.value
    assert cmd.qd[0] <= gate.config.warn_vel_scale * VELOCITY_LIMITS[0] + 1e-9


def test_q_target_is_limited_and_checked_like_a_velocity() -> None:
    q_near = Q_HOME + _joint(5, JOINT_LIMITS_UPPER[5] - 0.03 - Q_HOME[5])
    toward_limit = ProposedCmd(qd=np.zeros(NUM_JOINTS), q_target=q_near + _joint(5, 0.02))
    gate, dt = _running_gate()
    cmd, ev = gate.step(_sensor(dt, 2, q=q_near), OperatorInput(), toward_limit, dt)
    assert "JOINT_LIMIT_ABORT" in ev.reasons and not cmd.permitted

    gate, dt = _running_gate()
    nan_target = ProposedCmd(qd=np.zeros(NUM_JOINTS), q_target=np.full(NUM_JOINTS, np.nan))
    cmd, ev = gate.step(_sensor(dt, 2), OperatorInput(), nan_target, dt)
    assert "PROPOSED_CMD_NAN_INF" in ev.reasons and not cmd.permitted

    gate, dt = _running_gate()
    far = ProposedCmd(qd=np.zeros(NUM_JOINTS), q_target=Q_HOME + _joint(0, 1.0))
    cmd, ev = gate.step(_sensor(dt, 2, person_dist=1.0), OperatorInput(), far, dt)
    assert cmd.mode == "SLOW"
    assert 0.0 < cmd.qd[0] <= gate.config.warn_vel_scale * VELOCITY_LIMITS[0] + 1e-9


@pytest.mark.parametrize("override", [{"packet_received": False}, {"seq": 2}])
def test_reset_needs_an_accepted_packet_showing_the_person_left(override: dict) -> None:
    gate, dt = _running_gate()
    gate.step(_sensor(dt, 2, person_dist=0.4), OperatorInput(), _still(), dt)
    # A dropped or repeated packet claims the zone is clear while a human acks.
    claim = _sensor(2 * dt, 3, person_dist=2.5)
    for name, value in override.items():
        setattr(claim, name, value)
    _, ev = gate.step(claim, human(ack=True), _still(), 2 * dt)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert ev.person_dist == pytest.approx(0.4)


def test_stuck_start_button_does_not_restart_after_reset() -> None:
    gate, dt = _running_gate()
    prop = ProposedCmd(qd=_joint(0, 0.3))
    gate.step(_sensor(dt, 2, person_dist=0.4), human(start=True), prop, dt)
    for k in range(2, 6):
        cmd, ev = gate.step(_sensor(k * dt, k + 1), human(ack=True, start=True), prop, k * dt)
        assert ev.state == GateState.READY.value and not cmd.permitted
    gate.step(_sensor(6 * dt, 7), OperatorInput(), prop, 6 * dt)
    cmd, ev = gate.step(_sensor(7 * dt, 8), human(start=True), prop, 7 * dt)
    assert ev.state == GateState.RUNNING.value and cmd.permitted


def test_start_held_at_power_up_does_not_start() -> None:
    gate = SafetyGate(SafetyConfig(use_obstacle_monitor=False))
    for k in range(5):
        cmd, ev = gate.step(_sensor(k * DT, k), human(start=True), _still(), k * DT)
        assert ev.state == GateState.READY.value and not cmd.permitted


def test_stalled_control_loop_halts_instead_of_jumping() -> None:
    gate, _ = _running_gate()
    cmd, ev = gate.step(_sensor(1.0, 2), OperatorInput(), ProposedCmd(qd=_joint(0, 1.0)), 1.0)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "LOOP_DEADLINE_MISSED" in ev.reasons
    assert np.allclose(cmd.q_des, Q_HOME)


@pytest.mark.parametrize(
    "sensor_kwargs, prop",
    [
        ({"person_dist": None}, ProposedCmd(qd=np.zeros(NUM_JOINTS))),
        ({"missed_heartbeats": math.nan}, ProposedCmd(qd=np.zeros(NUM_JOINTS))),
        ({}, ProposedCmd(qd="not a vector")),
    ],
)
def test_malformed_messages_latch_instead_of_raising(sensor_kwargs: dict, prop: ProposedCmd) -> None:
    gate, dt = _running_gate()
    cmd, ev = gate.step(_sensor(dt, 2, **sensor_kwargs), OperatorInput(), prop, dt)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert ev.reasons.startswith("INTERNAL_FAULT_")
    assert cmd.mode == "HOLD" and np.all(np.isfinite(cmd.ctrl))
    # A healthy next tick stays latched until a human resets it.
    _, ev = gate.step(_sensor(2 * dt, 3), OperatorInput(), _still(), 2 * dt)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value and ev.reset_ok
    _, ev = gate.step(_sensor(3 * dt, 4), human(ack=True), _still(), 3 * dt)
    assert ev.state == GateState.READY.value


def test_unauthenticated_operator_input_cannot_start_or_reset() -> None:
    gate, dt = _running_gate()
    gate.step(_sensor(dt, 2, person_dist=0.4), OperatorInput(), _still(), dt)
    _, ev = gate.step(_sensor(2 * dt, 3), OperatorInput(ack=True), _still(), 2 * dt)
    assert ev.reject_reason == "NON_HUMAN_OPERATOR"
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value


def test_floor_is_monitored() -> None:
    reaching_down = Q_HOME.copy()
    reaching_down[1], reaching_down[2] = -0.2, 0.6
    monitor = ObstacleMonitor(include_table=True)
    assert monitor.min_clearance(Q_HOME) > 0.08
    assert monitor.min_clearance(reaching_down) < 0.0


def test_floor_check_covers_the_upper_arm_through_the_elbow() -> None:
    # The upper arm is left out of the floor pairs. That is only safe if the elbow end
    # of the forearm is always at least as low whenever the upper arm nears the floor.
    # Both heights depend on shoulder_lift alone, so this sweep covers every pose.
    monitor = ObstacleMonitor()
    model, data = monitor._mj_model, monitor._mj_data
    floor = monitor._floor_geoms[0]
    upper_arm = [
        g for g in monitor._robot_geoms if model.body(model.geom_bodyid[g]).name == "upper_arm_link"
    ]
    assert upper_arm

    def lowest(geoms: list[int]) -> float:
        return min(mujoco.mj_geomDistance(model, data, g, floor, 10.0, None) for g in geoms)

    near_floor = 0
    for shoulder_lift in np.linspace(-np.pi, np.pi, 3601):
        data.qpos[:NUM_JOINTS] = Q_HOME
        data.qpos[1] = shoulder_lift
        mujoco.mj_kinematics(model, data)
        upper_clearance = lowest(upper_arm)
        if upper_clearance < SafetyConfig().warn_obstacle_clearance:
            near_floor += 1
            # Elbow-only reading: other forearm and wrist geoms can only lower it.
            elbow = [g for g in monitor._floor_robot_geoms
                     if model.body(model.geom_bodyid[g]).name == "forearm_link"]
            assert lowest(elbow[:1]) <= upper_clearance
    assert near_floor > 0


# ---------------------------------------------------------------------------
# Look-ahead, configuration & interface consistency
# ---------------------------------------------------------------------------


def test_unsafe_action_is_blocked_before_the_arm_moves() -> None:
    # Clear of every threshold now, but the proposed motion ends in an obstacle.
    gate, dt = _running_gate(use_obstacle_monitor=True)
    q = Q_HOME.copy()
    q[0] = -2.75
    slow, ev_slow = gate.step(_sensor(dt, 2, q=q), OperatorInput(), ProposedCmd(qd=_joint(0, 0.5)), dt)
    assert ev_slow.min_clearance > gate.config.min_obstacle_clearance
    assert slow.permitted
    cmd, ev = gate.step(
        _sensor(2 * dt, 3, q=q), OperatorInput(), ProposedCmd(qd=_joint(0, -3.0)), 2 * dt
    )
    assert "OBSTACLE_PREDICTED_BREACH" in ev.reasons
    assert "OBSTACLE_CLEARANCE_BREACH" not in ev.reasons
    assert not cmd.permitted and np.allclose(cmd.qd, 0.0)


def test_nan_clearance_counts_as_a_breach() -> None:
    class BrokenMonitor:
        backend_name = "broken"

        def min_clearance(self, q, include_table=None) -> float:
            return math.nan

    gate = SafetyGate(SafetyConfig(), obstacle_monitor=BrokenMonitor())
    _, ev = gate.step(_sensor(0.0, 1), OperatorInput(), _still(), 0.0)
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value
    assert "OBSTACLE_CLEARANCE_BREACH" in ev.reasons


def test_measured_overspeed_trips() -> None:
    gate, dt = _running_gate()
    qd = _joint(0, 1.2 * VELOCITY_LIMITS[0])
    _, ev = gate.step(_sensor(dt, 2, qd=qd), OperatorInput(), _still(), dt)
    assert "JOINT_OVERSPEED" in ev.reasons
    assert ev.state == GateState.HALTED_WAIT_HUMAN.value


@pytest.mark.parametrize(
    "bad_config",
    [
        {"max_sensor_age": 0.05},  # with max_loop_dt, older than T_detect allows
        {"t_stop": 0.0},
        {"t_stop": math.nan},
        {"warn_vel_scale": 1.5},
        {"model_kind": "hydraulic"},
        {"valid_operator_tokens": ("",)},
    ],
)
def test_unsafe_configuration_is_rejected(bad_config: dict) -> None:
    with pytest.raises(ValueError):
        SafetyConfig(**bad_config)


def test_robot_approach_speed_enlarges_protective_distance() -> None:
    base = SafetyConfig()
    moving = SafetyConfig(v_robot_approach=1.0)
    extra = compute_protective_distance(1.6, moving) - compute_protective_distance(1.6, base)
    assert extra == pytest.approx(base.t_detect + base.t_stop)


def test_cached_self_collision_distance_matches_b3_constraints() -> None:
    helper = safety_gate._PinocchioHelper()
    for q in np.random.default_rng(0).uniform(-np.pi, np.pi, size=(20, NUM_JOINTS)):
        assert helper.self_collision_distance(q) == pytest.approx(
            b3_constraints.self_collision_score(q), abs=1e-9
        )


def test_obstacle_name_clash_is_rejected() -> None:
    body = "shoulder_link" if resolve_ur5e_scene_path()[1] else "shoulder"
    clash = safety_gate.ObstacleSpec(body, (0.5, 0.0, 0.5), (0.1, 0.1, 0.1))
    with pytest.raises(ValueError, match=body):
        ObstacleMonitor(obstacle_specs=(clash,))


# ---------------------------------------------------------------------------
# Closed-loop replay, log audit & rendering inputs
# ---------------------------------------------------------------------------


@needs_menagerie
@pytest.mark.parametrize("scenario_name", list(replay_harness.SCENARIOS))
def test_replay_scenario_passes_and_emits_csv(scenario_name: str, tmp_path: Path) -> None:
    metrics = replay_harness.SCENARIOS[scenario_name](tmp_path)
    assert metrics.passed, f"{scenario_name} failed: {metrics.failures}"
    rows = replay_harness._read_csv_rows(tmp_path / f"{scenario_name}.csv")
    assert len(rows) == metrics.total_ticks > 1000


@needs_menagerie
def test_replay_is_byte_identical(tmp_path: Path) -> None:
    first = replay_harness.run_bypass_attempts(tmp_path / "a").csv_path.read_bytes()
    second = replay_harness.run_bypass_attempts(tmp_path / "b").csv_path.read_bytes()
    assert first == second


@needs_menagerie
def test_simulated_stops_fit_the_assumed_budget() -> None:
    for stop in replay_harness.measure_stopping_performance():
        assert stop.speed > 3.0, stop
        assert stop.standstill_ms <= SafetyConfig().t_stop * 1000.0, stop
        assert stop.travel_rad < stop.horizon_rad, stop


def test_log_audit_detects_tampering() -> None:
    rows = replay_harness._read_csv_rows(replay_harness.LOGS_DIR / "person_intrusion.csv")
    config = SafetyConfig()
    assert replay_harness.audit_rows(rows, config) == []
    halted = next(r for r in rows if r["state"] == GateState.HALTED_WAIT_HUMAN.value)
    halted["mode"] = "FULL"
    assert replay_harness.audit_rows(rows, config)


def test_keyframes_come_from_logged_rows() -> None:
    rows = replay_harness._read_csv_rows(render_frames.LOG_PATH)
    frames = render_frames.select_keyframes(rows)
    assert all(frame.row in rows for frame in frames)
    halted = frames[1].row
    assert float(halted["person_dist"]) == min(float(r["person_dist"]) for r in rows)
    pans = [float(frame.row["q0"]) for frame in frames]
    assert abs(pans[0] - pans[1]) > 0.4 and abs(pans[1] - pans[2]) > 0.4


@needs_menagerie
def test_drawn_obstacle_clearance_matches_the_log() -> None:
    rows = replay_harness._read_csv_rows(render_frames.LOG_PATH)
    for frame in render_frames.select_keyframes(rows):
        model, data = render_frames.build_visual_scene(frame.row, frame.color, None)
        logged = float(frame.row["min_clearance"])
        assert np.isclose(render_frames.drawn_clearance(model, data), logged, atol=1e-5)


def test_media_is_never_overwritten_without_a_person_mesh() -> None:
    if not resolve_ur5e_scene_path()[1]:
        pytest.skip("Menagerie UR5e not fetched")
    with pytest.raises(ValueError, match="person-mesh"):
        render_frames.render_all_frames(render_frames.MEDIA_DIR, None)


def test_person_mesh_is_scaled_grounded_and_placed_at_logged_distance(tmp_path: Path) -> None:
    # A y-up box in centimetres, off-centre, standing in for a scanned human.
    corners = [(x, y, z) for x in (10, 60) for y in (-20, 160) for z in (5, 35)]
    faces = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)]
    obj = tmp_path / "person.obj"
    obj.write_text(
        "".join(f"v {x} {y} {z}\n" for x, y, z in corners)
        + "".join(f"f {a} {b} {c} {d}\n" for a, b, c, d in faces)
    )
    person = render_frames.PersonMesh(path=obj, height_m=1.75, up_axis="y", yaw_deg=30.0)
    rows = replay_harness._read_csv_rows(render_frames.LOG_PATH)
    row = render_frames.select_keyframes(rows)[1].row
    model, data = render_frames.build_visual_scene(row, render_frames.RED, person)
    vertices = render_frames._person_vertices(model, data)

    assert np.ptp(vertices[:, 2]) == pytest.approx(1.75, abs=1e-4)
    assert vertices[:, 2].min() == pytest.approx(0.0, abs=1e-4)
    nearest = np.min(np.linalg.norm(vertices[:, :2], axis=1)) - replay_harness.TASK_ENVELOPE_R
    assert nearest == pytest.approx(float(row["person_dist"]), abs=1e-3)
    assert np.allclose(data.qpos[:NUM_JOINTS], [float(row[c]) for c in replay_harness.Q_COLUMNS])
