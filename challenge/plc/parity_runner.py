"""Parity runner: replay 8 MuJoCo logs, S1-S8 edge tests, and ST mutations.

Imports ``challenge.replay_harness`` and ``challenge.safety_gate`` read-only,
captures exact per-tick inputs by temporarily wrapping ``SafetyGate.step``,
verifies SHA-256 byte identity against ``challenge/logs/*.csv``, and runs the
actual ``.st`` files in ``challenge/plc/twincat/`` via ``st_interpreter.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge import replay_harness  # noqa: E402
from challenge.plc.ads_bridge import MODE_NAMES, STATE_NAMES  # noqa: E402
from challenge.plc.st_interpreter import PLCProgram  # noqa: E402
from challenge.safety_gate import (  # noqa: E402
    DEMO_OPERATOR_TOKEN,
    Event,
    OperatorInput,
    ProposedCmd,
    SafetyGate,
    SensorFrame,
)

TWINCAT_DIR = Path(__file__).resolve().parent / "twincat"
COMMITTED_LOGS_DIR = PROJECT_ROOT / "challenge" / "logs"

REJECT_NAMES: dict[int, str] = {
    0: "",
    1: "NON_HUMAN_OPERATOR",
    2: "INVALID_OPERATOR_TOKEN",
    3: "HAZARD_OR_FAULT_ACTIVE",
    4: "STUCK_ACK_IGNORED",
    5: "REPLAYED_OR_MISSING_SEQ",
    6: "AI_RESET_FORBIDDEN",
    7: "INTENT_MISMATCH",
}

KIN_HAZARD_REASONS = frozenset({
    "OBSTACLE_CLEARANCE_BREACH",
    "OBSTACLE_PREDICTED_BREACH",
    "SELF_COLLISION",
    "SELF_COLLISION_PREDICTED",
    "JOINT_LIMIT_ABORT",
})


@dataclass(frozen=True)
class CapturedTick:
    """Exact inputs and reference output for one SafetyGate tick."""

    q: list[float]
    qd: list[float]
    person_dist: float
    person_speed: float
    sensor_stamp: float
    packet_received: bool
    has_seq: bool
    seq: int
    missed_heartbeats: int
    bias_finite: bool
    prop_cmd_finite: bool
    kin_hazard: bool
    kin_warning: bool
    start: bool
    ack: bool
    op_is_human: bool
    op_token_valid: bool
    bypass: bool
    now_mono: float
    event: Event


@dataclass(frozen=True)
class ScenarioParityResult:
    """Parity outcome for one committed MuJoCo replay scenario."""

    name: str
    sha256_match: bool
    ticks_compared: int
    mismatches: int
    first_mismatch: str = ""


@dataclass(frozen=True)
class DedicatedResult:
    """Outcome for one S1-S8 or mutation check."""

    name: str
    passed: bool
    detail: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _all_finite(arr: Any) -> bool:
    if arr is None:
        return True
    a = np.asarray(arr, dtype=float).reshape(-1)
    return a.shape == (6,) and bool(np.all(np.isfinite(a)))


def capture_replay_inputs() -> tuple[dict[str, list[CapturedTick]], dict[str, bool]]:
    """Run all 8 scenarios into a temp dir, check SHA-256, and capture tick inputs."""
    captured: dict[str, list[CapturedTick]] = {}
    sha_matches: dict[str, bool] = {}

    orig_step = SafetyGate.step
    active_ticks: list[CapturedTick] = []

    def wrapped_step(
        self: SafetyGate,
        sensor: SensorFrame,
        operator: OperatorInput,
        proposed: ProposedCmd,
        now_mono: float,
    ) -> tuple[Any, Event]:
        q_list = [float(x) for x in np.asarray(sensor.q, dtype=float).reshape(-1)]
        qd_list = [float(x) for x in np.asarray(sensor.qd, dtype=float).reshape(-1)]
        bias_ok = _all_finite(sensor.qfrc_bias)

        prop_qd_ok = _all_finite(proposed.qd)
        prop_tau_ok = _all_finite(proposed.tau)
        prop_qt_ok = _all_finite(proposed.q_target)
        prop_ok = prop_qd_ok and prop_tau_ok and prop_qt_ok

        p_dist = float(sensor.person_dist)
        p_speed = float(sensor.person_speed)
        stamp = float(sensor.sensor_stamp)
        rx = bool(sensor.packet_received)
        has_seq = sensor.seq is not None
        seq_val = int(sensor.seq) if sensor.seq is not None else 0
        missed_hb = int(sensor.missed_heartbeats)

        op_start = bool(operator.start)
        op_ack = bool(operator.ack)
        op_human = operator.source == "human_operator"
        op_token = operator.token in self.config.valid_operator_tokens
        op_bypass = bool(operator.bypass)
        t_now = float(now_mono)

        cmd, event = orig_step(self, sensor, operator, proposed, now_mono)
        reason_set = set(event.reasons.split(";")) if event.reasons else set()
        kin_hazard = bool(reason_set & KIN_HAZARD_REASONS)
        kin_warning = "OBSTACLE_CLEARANCE_WARNING" in reason_set

        active_ticks.append(
            CapturedTick(
                q=q_list,
                qd=qd_list,
                person_dist=p_dist,
                person_speed=p_speed,
                sensor_stamp=stamp,
                packet_received=rx,
                has_seq=has_seq,
                seq=seq_val,
                missed_heartbeats=missed_hb,
                bias_finite=bias_ok,
                prop_cmd_finite=prop_ok,
                kin_hazard=kin_hazard,
                kin_warning=kin_warning,
                start=op_start,
                ack=op_ack,
                op_is_human=op_human,
                op_token_valid=op_token,
                bypass=op_bypass,
                now_mono=t_now,
                event=event,
            )
        )
        return cmd, event

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        SafetyGate.step = wrapped_step  # type: ignore[method-assign]
        try:
            for name, fn in replay_harness.SCENARIOS.items():
                active_ticks = []
                metrics = fn(tmp_dir)
                if not metrics.passed:
                    raise RuntimeError(f"Replay scenario {name} failed: {metrics.failures}")
                committed = COMMITTED_LOGS_DIR / f"{name}.csv"
                sha_ok = committed.exists() and _sha256(committed) == _sha256(metrics.csv_path)
                sha_matches[name] = sha_ok
                captured[name] = list(active_ticks)
        finally:
            SafetyGate.step = orig_step  # type: ignore[method-assign]

    return captured, sha_matches


def run_replay_parity(
    st_dir: Path = TWINCAT_DIR,
    captured: dict[str, list[CapturedTick]] | None = None,
    sha_matches: dict[str, bool] | None = None,
) -> list[ScenarioParityResult]:
    """Compare ST interpreter tick-by-tick against all 8 replay logs."""
    if captured is None or sha_matches is None:
        captured, sha_matches = capture_replay_inputs()

    results: list[ScenarioParityResult] = []
    for name, ticks in captured.items():
        sha_ok = sha_matches[name]
        plc = PLCProgram.from_directory(st_dir)
        prev_ack = True
        reset_seq = 0
        mismatches = 0
        first_msg = ""

        for idx, tk in enumerate(ticks, start=1):
            if tk.ack and not prev_ack:
                reset_seq += 1
            prev_ack = tk.ack

            g = plc.globals
            g["fNowMono"] = tk.now_mono
            g["bBornLatched"] = False
            g["fPersonDistA"] = tk.person_dist
            g["fPersonDistB"] = tk.person_dist
            g["fPersonSpeed"] = tk.person_speed
            g["fSensorStampA"] = tk.sensor_stamp
            g["fSensorStampB"] = tk.sensor_stamp
            g["bPacketReceived"] = tk.packet_received
            g["bHasSeq"] = tk.has_seq
            g["nSeq"] = tk.seq
            g["nMissedHeartbeats"] = tk.missed_heartbeats
            g["afJointPos"] = tk.q
            g["afJointVel"] = tk.qd
            g["bBiasFinite"] = tk.bias_finite
            g["bPropCmdFinite"] = tk.prop_cmd_finite
            g["bKinHazard"] = tk.kin_hazard
            g["bKinWarning"] = tk.kin_warning
            g["bStart"] = tk.start
            g["bAck"] = tk.ack
            g["bOperatorIsHuman"] = tk.op_is_human
            g["bOperatorTokenValid"] = tk.op_token_valid
            g["nResetSeq"] = reset_seq
            g["bBypassRequest"] = tk.bypass

            plc.scan()

            ev = tk.event
            st_state = STATE_NAMES.get(int(g["eState"]), "INVALID")
            st_mode = MODE_NAMES.get(int(g["nMode"]), "INVALID")
            st_latched = bool(g["bLatched"])
            ev_latched = ev.state == "HALTED_WAIT_HUMAN"
            st_perm = bool(g["bRunPermissive"])
            st_reset_ok = bool(g["bResetOk"])
            st_ack_edge = bool(g["bAckEdge"])
            st_rej = REJECT_NAMES.get(int(g["nRejectReason"]), "UNKNOWN")
            st_bypass = bool(g["bBypassBlocked"])
            st_s = float(g["fProtectiveDistS"])
            st_age = float(g["fSensorAge"])

            age_ok = True
            if math.isfinite(ev.sensor_age):
                age_ok = abs(st_age - ev.sensor_age) <= 1e-9
            else:
                age_ok = st_age >= 1.0e8

            ok = (
                st_state == ev.state
                and st_latched == ev_latched
                and st_mode == ev.mode
                and st_perm == ev.run_permissive
                and st_reset_ok == ev.reset_ok
                and st_ack_edge == ev.ack_edge
                and st_rej == ev.reject_reason
                and st_bypass == ev.bypass_blocked
                and abs(st_s - ev.S) <= 1e-9
                and age_ok
            )
            if not ok:
                mismatches += 1
                if not first_msg:
                    first_msg = (
                        f"tick={idx}: ST(state={st_state}, mode={st_mode}, latched={st_latched}, "
                        f"perm={st_perm}, reset_ok={st_reset_ok}, ack_edge={st_ack_edge}, "
                        f"rej={st_rej!r}, S={st_s:.4f}, age={st_age:.6f}) != "
                        f"PY(state={ev.state}, mode={ev.mode}, latched={ev_latched}, "
                        f"perm={ev.run_permissive}, reset_ok={ev.reset_ok}, ack_edge={ev.ack_edge}, "
                        f"rej={ev.reject_reason!r}, S={ev.S:.4f}, age={ev.sensor_age:.6f})"
                    )

        results.append(
            ScenarioParityResult(
                name=name,
                sha256_match=sha_ok,
                ticks_compared=len(ticks),
                mismatches=mismatches,
                first_mismatch=first_msg,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Dedicated S1-S8 Scenarios
# ---------------------------------------------------------------------------

def _drive_tick(
    plc: PLCProgram,
    t: float,
    seq: int,
    *,
    born_latched: bool = False,
    dist_a: float = 2.5,
    dist_b: float | None = None,
    speed: float = 1.6,
    stamp_a: float | None = None,
    stamp_b: float | None = None,
    rx: bool = True,
    missed_hb: int = 0,
    qd: list[float] | None = None,
    start: bool = False,
    ack: bool = False,
    human: bool = True,
    token_valid: bool = True,
    reset_seq: int = 0,
    bypass: bool = False,
) -> dict[str, Any]:
    g = plc.globals
    g["fNowMono"] = t
    g["bBornLatched"] = born_latched
    g["fPersonDistA"] = dist_a
    g["fPersonDistB"] = dist_a if dist_b is None else dist_b
    g["fPersonSpeed"] = speed
    g["fSensorStampA"] = t if stamp_a is None else stamp_a
    g["fSensorStampB"] = (t if stamp_a is None else stamp_a) if stamp_b is None else stamp_b
    g["bPacketReceived"] = rx
    g["bHasSeq"] = True
    g["nSeq"] = seq
    g["nMissedHeartbeats"] = missed_hb
    g["afJointPos"] = [0.0] * 6
    g["afJointVel"] = [0.0] * 6 if qd is None else qd
    g["bBiasFinite"] = True
    g["bPropCmdFinite"] = True
    g["bKinHazard"] = False
    g["bKinWarning"] = False
    g["bStart"] = start
    g["bAck"] = ack
    g["bOperatorIsHuman"] = human
    g["bOperatorTokenValid"] = token_valid
    g["nResetSeq"] = reset_seq
    g["bBypassRequest"] = bypass
    plc.scan()
    return g.to_dict()


def run_dedicated_s1_s8(st_dir: Path = TWINCAT_DIR) -> list[DedicatedResult]:
    """Run dedicated edge/safety scenarios S1-S8 directly against the ST files."""
    out: list[DedicatedResult] = []
    dt = 0.002

    # S1: Born-latched cold start
    plc = PLCProgram.from_directory(st_dir)
    s1_0 = _drive_tick(plc, 0.0, 1, born_latched=True, start=False, ack=False)
    s1_1 = _drive_tick(plc, dt, 2, born_latched=True, start=True, ack=False)
    s1_2 = _drive_tick(plc, 2 * dt, 3, born_latched=True, start=False, ack=True, reset_seq=1)
    s1_3 = _drive_tick(plc, 3 * dt, 4, born_latched=True, start=True, ack=False, reset_seq=1)
    s1_ok = (
        s1_0["bLatched"] is True
        and s1_0["eState"] == 3
        and s1_0["nMode"] == 0
        and not s1_0["bMotionEnable"]
        and s1_1["eState"] == 3
        and not s1_1["bMotionEnable"]
        and s1_2["eState"] == 0
        and not s1_2["bLatched"]
        and s1_3["eState"] == 1
        and s1_3["nMode"] == 2
        and s1_3["bMotionEnable"]
    )
    out.append(DedicatedResult("S1_born_latched_cold_start", s1_ok, "cold start latched -> Ack -> READY -> Start -> RUNNING"))

    # S2: Rising-edge reset
    plc = PLCProgram.from_directory(st_dir)
    _drive_tick(plc, 0.0, 1)
    _drive_tick(plc, dt, 2, start=True)
    trip = _drive_tick(plc, 2 * dt, 3, dist_a=0.50)
    clr = _drive_tick(plc, 3 * dt, 4, dist_a=2.50, ack=False)
    ack_on = _drive_tick(plc, 4 * dt, 5, dist_a=2.50, ack=True, reset_seq=1)
    run2 = _drive_tick(plc, 5 * dt, 6, dist_a=2.50, start=True, ack=False, reset_seq=1)
    s2_ok = (
        trip["eState"] == 3
        and clr["eState"] == 3
        and ack_on["bAckEdge"] is True
        and ack_on["bLatched"] is False
        and ack_on["eState"] == 0
        and ack_on["nMode"] == 0
        and run2["eState"] == 1
        and run2["nMode"] == 2
    )
    out.append(DedicatedResult("S2_rising_edge_reset", s2_ok, "trip -> clear -> Ack rising edge -> READY -> Start -> RUNNING"))

    # S3: Hazard latch persistence
    plc = PLCProgram.from_directory(st_dir)
    _drive_tick(plc, 0.0, 1)
    _drive_tick(plc, dt, 2, start=True)
    _drive_tick(plc, 2 * dt, 3, dist_a=0.40)
    persist_ok = True
    for k in range(50):
        st = _drive_tick(plc, (3 + k) * dt, 4 + k, dist_a=2.50, start=(k % 2 == 1), ack=False)
        if not (st["bResetOk"] and st["bLatched"] and not st["bRunPermissive"] and not st["bMotionEnable"] and st["eState"] == 3):
            persist_ok = False
            break
    out.append(DedicatedResult("S3_hazard_latch_persistence", persist_ok, "50 healthy ticks without Ack stay latched"))

    # S4: Dual-channel discrepancy
    plc = PLCProgram.from_directory(st_dir)
    _drive_tick(plc, 0.0, 1)
    _drive_tick(plc, dt, 2, start=True)
    disc_d = _drive_tick(plc, 2 * dt, 3, dist_a=2.50, dist_b=1.80)
    disc_clr = _drive_tick(plc, 3 * dt, 4, dist_a=2.50, dist_b=2.50)
    _drive_tick(plc, 4 * dt, 5, ack=True, reset_seq=1)
    _drive_tick(plc, 5 * dt, 6, start=True, reset_seq=1)
    disc_t = _drive_tick(plc, 6 * dt, 7, stamp_a=6 * dt, stamp_b=6 * dt - 0.05)
    s4_ok = (
        disc_d["bDualChannelFault"] is True
        and (disc_d["nFaultCode"] & 128) != 0
        and disc_d["eState"] == 3
        and not disc_d["bMotionEnable"]
        and disc_clr["bLatched"] is True
        and disc_t["bDualChannelFault"] is True
        and disc_t["eState"] == 3
    )
    out.append(DedicatedResult("S4_dual_channel_discrepancy", s4_ok, "distance (>0.15m) and stamp (>0.02s) discrepancies latch"))

    # S5: Frozen timestamp watchdog
    plc = PLCProgram.from_directory(st_dir)
    _drive_tick(plc, 0.0, 1)
    _drive_tick(plc, dt, 2, start=True)
    ride_ok = True
    trip_tick = None
    for k in range(1, 30):
        t_cur = (1 + k) * dt
        st = _drive_tick(plc, t_cur, 2, stamp_a=dt, stamp_b=dt, rx=True)
        age = t_cur - dt
        if age <= 0.04 and st["eState"] != 1:
            ride_ok = False
        if age > 0.04 and trip_tick is None:
            trip_tick = st
    s5_ok = (
        ride_ok
        and trip_tick is not None
        and trip_tick["eState"] == 3
        and (trip_tick["nFaultCode"] & 32) != 0
        and not trip_tick["bMotionEnable"]
    )
    out.append(DedicatedResult("S5_frozen_timestamp_watchdog", s5_ok, "rides through <=0.04 s, trips at >0.04 s"))

    # S6: Warning-zone 35% cap
    plc = PLCProgram.from_directory(st_dir)
    _drive_tick(plc, 0.0, 1)
    _drive_tick(plc, dt, 2, start=True)
    warn = _drive_tick(plc, 2 * dt, 3, dist_a=1.00)
    full = _drive_tick(plc, 3 * dt, 4, dist_a=2.50)
    s6_ok = (
        warn["eState"] == 2
        and warn["nMode"] == 1
        and abs(warn["fSpeedScale"] - 0.35) < 1e-12
        and not warn["bLatched"]
        and full["eState"] == 1
        and full["nMode"] == 2
        and abs(full["fSpeedScale"] - 1.0) < 1e-12
    )
    out.append(DedicatedResult("S6_warning_zone_35pct", s6_ok, "1.00 m -> WARNING_SLOWDOWN (0.35) -> 2.50 m -> FULL (1.0)"))

    # S7: Stuck Start and Stuck Ack
    plc = PLCProgram.from_directory(st_dir)
    s7_a = _drive_tick(plc, 0.0, 1, start=True, ack=True)
    s7_b = _drive_tick(plc, dt, 2, start=False, ack=False)
    _drive_tick(plc, 2 * dt, 3, start=True)
    _drive_tick(plc, 3 * dt, 4, dist_a=0.50, ack=True, reset_seq=1)
    s7_stuck_ack = _drive_tick(plc, 4 * dt, 5, dist_a=2.50, ack=True, reset_seq=1)
    _drive_tick(plc, 5 * dt, 6, dist_a=2.50, start=True, ack=False)
    s7_ack_with_start = _drive_tick(plc, 6 * dt, 7, dist_a=2.50, start=True, ack=True, reset_seq=2)
    s7_ok = (
        not s7_a["bStartEdge"]
        and not s7_a["bAckEdge"]
        and s7_a["eState"] == 0
        and s7_b["eState"] == 0
        and s7_stuck_ack["nRejectReason"] == 4
        and s7_stuck_ack["bLatched"] is True
        and s7_ack_with_start["eState"] == 0
        and s7_ack_with_start["nMode"] == 0
    )
    out.append(DedicatedResult("S7_stuck_start_and_ack", s7_ok, "cold-start stuck buttons + stuck ack ignored + held start safe"))

    # S8: Replayed / missing auth token
    plc = PLCProgram.from_directory(st_dir)
    _drive_tick(plc, 0.0, 1)
    _drive_tick(plc, dt, 2, start=True)
    _drive_tick(plc, 2 * dt, 3, dist_a=0.50)
    _drive_tick(plc, 3 * dt, 4, dist_a=2.50, ack=False)
    r_non_human = _drive_tick(plc, 4 * dt, 5, ack=True, human=False, token_valid=True, reset_seq=1)
    _drive_tick(plc, 5 * dt, 6, ack=False)
    r_bad_tok = _drive_tick(plc, 6 * dt, 7, ack=True, human=True, token_valid=False, reset_seq=1)
    _drive_tick(plc, 7 * dt, 8, ack=False)
    r_no_seq = _drive_tick(plc, 8 * dt, 9, ack=True, human=True, token_valid=True, reset_seq=0)
    _drive_tick(plc, 9 * dt, 10, ack=False)
    r_ok1 = _drive_tick(plc, 10 * dt, 11, ack=True, human=True, token_valid=True, reset_seq=1)
    _drive_tick(plc, 11 * dt, 12, start=True, ack=False, reset_seq=1)
    _drive_tick(plc, 12 * dt, 13, dist_a=0.50)
    _drive_tick(plc, 13 * dt, 14, dist_a=2.50, ack=False)
    r_replay = _drive_tick(plc, 14 * dt, 15, ack=True, human=True, token_valid=True, reset_seq=1)
    _drive_tick(plc, 15 * dt, 16, ack=False)
    r_ok2 = _drive_tick(plc, 16 * dt, 17, ack=True, human=True, token_valid=True, reset_seq=2)
    s8_ok = (
        r_non_human["nRejectReason"] == 1
        and r_non_human["bLatched"] is True
        and r_bad_tok["nRejectReason"] == 2
        and r_bad_tok["bLatched"] is True
        and r_no_seq["nRejectReason"] == 5
        and r_no_seq["bLatched"] is True
        and r_ok1["eState"] == 0
        and r_ok1["nLastAcceptedSeq"] == 1
        and r_replay["nRejectReason"] == 5
        and r_replay["bLatched"] is True
        and r_ok2["eState"] == 0
        and r_ok2["nLastAcceptedSeq"] == 2
    )
    out.append(DedicatedResult("S8_replayed_or_missing_auth_token", s8_ok, "rejects non-human, bad token, missing seq=0, replayed seq=1"))

    return out


# ---------------------------------------------------------------------------
# Mutation Tests
# ---------------------------------------------------------------------------

def run_mutation_tests(st_dir: Path = TWINCAT_DIR) -> list[DedicatedResult]:
    """Mutate FB_ESTOP1.st and MAIN.st in a temp dir and prove parity/S1-S8 fail."""
    results: list[DedicatedResult] = []

    # 1. Mutate FB_ESTOP1.st: drop rising-edge check on bAckEdge
    with tempfile.TemporaryDirectory() as tmp1:
        tdir1 = Path(tmp1)
        for p in st_dir.glob("*.st"):
            shutil.copy2(p, tdir1 / p.name)
        estop_path = tdir1 / "FB_ESTOP1.st"
        orig = estop_path.read_text(encoding="utf-8")
        mutated = orig.replace("bAckEdge := bAck AND (NOT bPrevAck);", "bAckEdge := bAck;")
        assert mutated != orig, "Expected target line in FB_ESTOP1.st"
        estop_path.write_text(mutated, encoding="utf-8")
        s_res = {r.name: r.passed for r in run_dedicated_s1_s8(tdir1)}
        caught = not s_res["S7_stuck_start_and_ack"]
        results.append(DedicatedResult("MUTATION_FB_ESTOP1_rising_edge", caught, "removing ack edge check breaks S7"))

    # 2. Mutate MAIN.st: bypass single-expression AND enable on bMotionEnable
    with tempfile.TemporaryDirectory() as tmp2:
        tdir2 = Path(tmp2)
        for p in st_dir.glob("*.st"):
            shutil.copy2(p, tdir2 / p.name)
        main_path = tdir2 / "MAIN.st"
        orig_m = main_path.read_text(encoding="utf-8")
        target_m = (
            "bMotionEnable := bRunPermissive AND\n"
            "                 ((eState = cStateRunning) OR (eState = cStateWarnSlow));"
        )
        mutated_m = orig_m.replace(target_m, "bMotionEnable := TRUE;")
        assert mutated_m != orig_m, "Expected target line in MAIN.st"
        main_path.write_text(mutated_m, encoding="utf-8")
        s_res2 = {r.name: r.passed for r in run_dedicated_s1_s8(tdir2)}
        caught2 = not s_res2["S3_hazard_latch_persistence"]
        results.append(DedicatedResult("MUTATION_MAIN_single_expr_enable", caught2, "bypassing bMotionEnable breaks S3"))

    return results


# ---------------------------------------------------------------------------
# CLI Output
# ---------------------------------------------------------------------------

def print_scope_table() -> None:
    print("\nScope Boundary Table (ST stand-in vs Python MuJoCo/Pinocchio):")
    print("| Check / Responsibility | Computed in ST | Kept in Python |")
    print("|---|---|---|")
    print("| Monotonic dt & loop deadline (>0.01 s) | Yes (FB_SpeedAndSensorMonitor) | Also in SafetyGate |")
    print("| NaN/Inf, range, backwards/frozen stamp+seq | Yes (FB_SpeedAndSensorMonitor) | Also in SafetyGate |")
    print("| Sensor staleness (>0.04 s) & missed HB (>=2) | Yes (FB_SpeedAndSensorMonitor) | Also in SafetyGate |")
    print("| Dual-channel A/B distance & stamp check | Yes (S4; A=B in 1-ch logs) | Single-channel logs only |")
    print("| Protective distance S (0.73 m) & 0.35 warn scale | Yes (derived inside FB) | Also in SafetyGate |")
    print("| Joint velocity overspeed (>1.10 * limit) | Yes (FB_SpeedAndSensorMonitor) | Also in SafetyGate |")
    print("| Latched E-stop FSM, cold-start buttons, Ack/Start | Yes (FB_ESTOP1 + MAIN) | Also in SafetyGate |")
    print("| Auth & monotonic reset sequence (nResetSeq) | Yes (FB_ESTOP1 + MAIN) | Source/token in SafetyGate; replay runner increments nResetSeq on ack edge (S8 only for replay/missing seq) |")
    print("| MuJoCo obstacle clearance & look-ahead | Input bKinHazard/bKinWarning (from gate reasons) | Yes (mj_geomDistance + per-tick reason strings) |")
    print("| Pinocchio self-collision & joint limit abort | Input bKinHazard (from gate reasons) | Yes (Pinocchio + b3 + per-tick reason strings) |")
    print("| ProposedCmd finiteness & servo/motor ctrl | Input bPropCmdFinite | Yes (SafetyGate + b3) |")
    print(
        "Note: OperatorInput in SafetyGate has no sequence counter, so replay parity increments nResetSeq "
        "on each ack rising edge (replayed/missing nResetSeq rejection is verified only in S8). "
        "bKinHazard/bKinWarning are taken from the Python gate's own per-tick reason strings."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ST replay parity, S1-S8, and mutation tests")
    parser.parse_args()

    replay_res = run_replay_parity()
    ded_res = run_dedicated_s1_s8()
    mut_res = run_mutation_tests()

    print("Replay Parity (8 committed MuJoCo scenarios):")
    print("| Scenario | SHA256 | Ticks | Mismatches | Status |")
    print("|---|---|---|---|---|")
    all_ok = True
    total_ticks = 0
    for r in replay_res:
        total_ticks += r.ticks_compared
        ok = r.sha256_match and r.mismatches == 0
        all_ok &= ok
        print(f"| {r.name} | {'MATCH' if r.sha256_match else 'DIFF'} | {r.ticks_compared} | {r.mismatches} | {'PASS' if ok else 'FAIL'} |")
        if r.first_mismatch:
            print(f"  detail: {r.first_mismatch}")
    print(f"Total replay ticks compared: {total_ticks}")

    print("\nDedicated S1-S8 & Mutation Tests:")
    for item in [*ded_res, *mut_res]:
        all_ok &= item.passed
        print(f"[{'PASS' if item.passed else 'FAIL'}] {item.name}: {item.detail}")

    print_scope_table()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
