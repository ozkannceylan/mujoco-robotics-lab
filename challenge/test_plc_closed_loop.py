"""Pytest suite for live closed-loop MuJoCo <-> PLC coupling (native & interpreter)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import zlib

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.closed_loop_sim import (  # noqa: E402
    BUILD_SCRIPT,
    NATIVE_BINARY,
    ClosedLoopSession,
    PLCProcessClient,
    SCENARIO_RUNNERS,
    encode_float_json,
    frame_payload_with_crc,
    run_cl09_crosscheck,
    strict_parse_json_object,
    strip_crc32_field,
)
from challenge.safety_gate import SafetyGate  # noqa: E402
from challenge.test_plc_parity import DENYLIST_PATTERNS  # noqa: E402


def _ensure_native_available() -> tuple[bool, str]:
    """Build native plc_runtime if needed, or return skip reason."""
    if NATIVE_BINARY.exists():
        return True, ""
    if not shutil.which("g++"):
        return False, "g++ compiler unavailable"
    res = subprocess.run(
        [str(BUILD_SCRIPT)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not NATIVE_BINARY.exists():
        return False, f"native PLC build unavailable: {res.stderr.strip() or res.stdout.strip()}"
    return True, ""


_NATIVE_OK, _NATIVE_SKIP_REASON = _ensure_native_available()


def _sample_protocol_payload(seq: int, *, born_latched: bool = False) -> dict[str, object]:
    """Build a legacy 26-field protocol payload (omitting Stage 3 optional fields)."""
    return {
        "seq": seq,
        "sim_time_s": (seq - 1) * 0.002,
        "fNowMono": (seq - 1) * 0.002,
        "bBornLatched": born_latched,
        "fPersonDistA": 2.5,
        "fPersonDistB": 2.5,
        "fPersonSpeed": 1.6,
        "fSensorStampA": (seq - 1) * 0.002,
        "fSensorStampB": (seq - 1) * 0.002,
        "bPacketReceived": True,
        "bHasSeq": True,
        "nSeq": seq,
        "nMissedHeartbeats": 0,
        "afJointPos": [0.0] * 6,
        "afJointVel": [0.0] * 6,
        "bBiasFinite": True,
        "bPropCmdFinite": True,
        "bKinHazard": False,
        "bKinWarning": False,
        "bStart": False,
        "bAck": False,
        "bOperatorIsHuman": True,
        "bOperatorTokenValid": True,
        "nResetSeq": 0,
        "bBypassRequest": False,
    }


def _sample_stage3_payload(seq: int, *, born_latched: bool = False) -> dict[str, object]:
    """Build a full Stage 3 protocol payload with all optional fields explicit."""
    p = _sample_protocol_payload(seq, born_latched=born_latched)
    p.update({
        "fStopTimeSec": 0.25,
        "fUpstreamDelaySec": 0.0,
        "fEnvelopeOverrunM": 0.0,
        "fRobotApproachSpeed": 0.0,
        "bModeAuto": True,
        "bModeManual": False,
        "bModeRemote": False,
        "nEnablingPos": 1,
        "fTcpSpeed": 0.0,
        "fPropTcpSpeed": 0.0,
        "bEstopChA": True,
        "bEstopChB": True,
        "bProtectiveStop": False,
        "bNormalStop": False,
        "bMonitorStandstill": False,
        "fStandstillDriftMaxRad": 0.05,
        "bEnableSafetyPlanes": False,
        "fTcpX": 0.0,
        "fTcpY": 0.0,
        "fTcpZ": 0.0,
        "fTcpVx": 0.0,
        "fTcpVy": 0.0,
        "fTcpVz": 0.0,
        "fPlaneNormalX": 0.0,
        "fPlaneNormalY": 0.0,
        "fPlaneNormalZ": 1.0,
        "fPlaneOffset": -10.0,
        "fPlaneMarginM": 0.0,
        "bFsoeConnOk": True,
        "nFsoeComErr": 0,
        "fFsoeWatchdogAge": 0.0,
        "fFsoeWatchdogMax": 0.1,
    })
    return p


def _start_server(backend: str, tmp_path: Path, *, born_latched: int = 0):
    sock_path = tmp_path / f"{backend}.sock"
    ready_file = tmp_path / f"{backend}.ready"
    if backend == "native":
        cmd = [
            str(NATIVE_BINARY),
            "--socket", str(sock_path),
            "--born-latched", str(born_latched),
            "--ready-file", str(ready_file),
        ]
    else:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "challenge" / "plc" / "closed_loop_sim.py"),
            "--serve-interpreter",
            "--socket", str(sock_path),
            "--born-latched", str(born_latched),
            "--ready-file", str(ready_file),
        ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5.0
    while not ready_file.exists():
        assert proc.poll() is None, f"{backend} exited early: {proc.stderr.read() if proc.stderr else ''}"
        assert time.monotonic() < deadline, f"Timed out waiting for {backend} server"
        time.sleep(0.005)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(2.0)
    sock.connect(str(sock_path))
    return proc, sock


def _recv_line(sock: socket.socket) -> dict[str, object]:
    buf = bytearray()
    while True:
        b = sock.recv(1)
        if not b:
            raise EOFError("EOF before newline")
        if b == b"\n":
            break
        buf.extend(b)
    line = buf.decode("utf-8")
    obj = strict_parse_json_object(line)
    canonical = strip_crc32_field(line)
    assert obj["crc32"] == (zlib.crc32(canonical) & 0xFFFFFFFF)
    return obj


# ---------------------------------------------------------------------------
# 1. Protocol Rejection & Fail-Safe Latch Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["interpreter", "native"])
@pytest.mark.parametrize(
    "fault_kind",
    ["bad_crc", "bad_seq", "malformed_json", "missing_field", "wrong_type", "line_too_long"],
)
def test_protocol_rejection_latches_failsafe(backend: str, fault_kind: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        # Frame 1: cold-start bPrevStart=TRUE requires bStart=False first -> READY
        p1 = _sample_protocol_payload(1, born_latched=False)
        p1["bStart"] = False
        sock.sendall(frame_payload_with_crc(p1))
        r1 = _recv_line(sock)
        assert r1["ok"] is True
        assert r1["eState"] == 0

        # Frame 2: valid rising edge Start -> RUNNING
        p2 = _sample_protocol_payload(2, born_latched=False)
        p2["bStart"] = True
        sock.sendall(frame_payload_with_crc(p2))
        r2 = _recv_line(sock)
        assert r2["ok"] is True
        assert r2["bMotionEnable"] is True
        assert r2["eState"] == 1

        # Frame 3: inject protocol fault
        if fault_kind == "bad_crc":
            p3 = _sample_protocol_payload(3, born_latched=False)
            raw = frame_payload_with_crc(p3).decode("utf-8").strip()
            obj = json.loads(raw)
            obj["crc32"] = int(obj["crc32"]) ^ 0xFF
            bad_line = (json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        elif fault_kind == "bad_seq":
            p3 = _sample_protocol_payload(7, born_latched=False)  # skipped seq 3..6
            bad_line = frame_payload_with_crc(p3)
        elif fault_kind == "malformed_json":
            bad_line = b'{"seq":3,"broken":\n'
        elif fault_kind == "missing_field":
            p3 = _sample_protocol_payload(3, born_latched=False)
            p3.pop("bStart")
            bad_line = frame_payload_with_crc(p3)
        elif fault_kind == "line_too_long":
            bad_line = (b'{"pad":"' + (b"x" * 17000) + b'"}\n')
        else:  # wrong_type
            p3 = _sample_protocol_payload(3, born_latched=False)
            p3["bStart"] = "yes"
            bad_line = frame_payload_with_crc(p3)

        sock.sendall(bad_line)
        r_err = _recv_line(sock)
        assert r_err["ok"] is False
        assert "error" in r_err and r_err["error"]
        assert r_err["bLatched"] is True
        assert r_err["bMotionEnable"] is False
        assert r_err["nMode"] == 0
        assert r_err["eState"] == 3
        assert r_err["fSpeedScale"] == 0.0

        # Frame 4: even a completely valid subsequent request stays latched fail-safe
        p4 = _sample_protocol_payload(3, born_latched=False)
        p4["bAck"] = True
        p4["nResetSeq"] = 1
        sock.sendall(frame_payload_with_crc(p4))
        r_after = _recv_line(sock)
        assert r_after["ok"] is False
        assert r_after["bLatched"] is True
        assert r_after["bMotionEnable"] is False
        assert r_after["nMode"] == 0
        assert r_after["eState"] == 3

        # Clean shutdown exits 0
        sock.sendall(b'{"cmd":"shutdown"}\n')
        sock.close()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)


@pytest.mark.parametrize("backend", ["interpreter", "native"])
def test_nonfinite_floats_passed_through_to_st(backend: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        p1 = _sample_protocol_payload(1, born_latched=False)
        p1["fPersonDistA"] = encode_float_json(float("nan"))
        sock.sendall(frame_payload_with_crc(p1))
        r1 = _recv_line(sock)
        assert r1["ok"] is True
        assert r1["eState"] == 3
        assert r1["bLatched"] is True
        assert (int(r1["nFaultCode"]) & 4) != 0
        assert r1["bMotionEnable"] is False

        sock.sendall(b'{"cmd":"shutdown"}\n')
        sock.close()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)


# ---------------------------------------------------------------------------
# 2. Closed-Loop Scenarios CL01-CL08 & CL10-CL17 (Native & Interpreter)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scenario_name", list(SCENARIO_RUNNERS.keys()))
@pytest.mark.parametrize("backend", ["native", "interpreter"])
def test_closed_loop_scenario(backend: str, scenario_name: str) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    res, _ = SCENARIO_RUNNERS[scenario_name](backend)
    assert res.passed, f"{scenario_name} ({backend}) failed checks: {res.failures}; notes={res.notes}"
    assert res.uncommanded_restarts == 0
    assert res.contacts == 0
    assert res.min_person_separation_m > 0.0


def test_closed_loop_never_calls_safety_gate_step(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    def forbidden_step(*args, **kwargs):
        raise AssertionError("SafetyGate.step must never be called by closed_loop_sim")

    monkeypatch.setattr(SafetyGate, "step", forbidden_step)
    res, _ = SCENARIO_RUNNERS["CL03_ssm_warning_35pct_and_protective_stop"]("native")
    assert res.passed


# ---------------------------------------------------------------------------
# 3. CL09 Dual-Backend Crosscheck (Native vs Interpreter)
# ---------------------------------------------------------------------------

def test_cl09_dual_backend_crosscheck() -> None:
    if not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    res = run_cl09_crosscheck()
    assert res.passed, f"CL09 failed: {res.failures}; notes={res.notes}"
    assert res.extra["mismatches"] == 0
    assert res.extra["max_q_diff_rad"] < 1e-6
    assert res.uncommanded_restarts == 0
    assert res.contacts == 0


def test_response_range_and_finiteness_guards() -> None:
    base = {
        "bDualChannelFault": False,
        "bLatched": False,
        "bMotionEnable": True,
        "bZoneBreach": False,
        "bZoneWarning": False,
        "eState": 1,
        "fProtectiveDistS": 0.73,
        "fSpeedScale": 1.0,
        "nFaultCode": 0,
        "nMode": 2,
        "nRejectReason": 0,
        "ok": True,
        "scan_hz": 500,
        "seq": 1,
    }
    for bad_field, bad_val in (
        ("fSpeedScale", "nan"),
        ("fSpeedScale", 1.5),
        ("fSpeedScale", -0.1),
        ("eState", 9),
        ("nMode", 3),
        ("fProtectiveDistS", "inf"),
    ):
        client = PLCProcessClient("interpreter", born_latched=True)
        try:
            payload = dict(base)
            payload[bad_field] = bad_val
            line = frame_payload_with_crc(payload).decode("utf-8").strip()
            resp = client._validate_response(1, line)
            assert resp.host_failsafe is True
            assert resp.bLatched is True
            assert resp.bMotionEnable is False
            assert resp.nMode == 0
            assert client.host_failsafe_latched is True
        finally:
            client.close()


@pytest.mark.parametrize("backend", ["interpreter", "native"])
def test_embedded_nul_and_invalid_port_rejected(backend: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        sock.sendall(b'{"seq":1\x00,"bad":1}\n')
        r_err = _recv_line(sock)
        assert r_err["ok"] is False
        assert r_err["error"] == "embedded_nul"
        assert r_err["bLatched"] is True
        assert r_err["bMotionEnable"] is False
        sock.sendall(b'{"cmd":"shutdown"}\n')
        sock.close()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)

    for bad_port in ("0", "65536", "abc", ""):
        if backend == "interpreter" and bad_port in ("abc", ""):
            continue
        cmd = (
            [str(NATIVE_BINARY), "--port", bad_port]
            if backend == "native"
            else [
                sys.executable,
                str(PROJECT_ROOT / "challenge" / "plc" / "closed_loop_sim.py"),
                "--serve-interpreter",
                "--port",
                bad_port,
            ]
        )
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
        assert res.returncode == 2


def test_native_strict_cli_args_born_latched_and_scan_hz() -> None:
    if not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    for bad_bl in ("", "2", "-1", "1abc", " 1", "true"):
        res = subprocess.run(
            [str(NATIVE_BINARY), "--born-latched", bad_bl],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, f"--born-latched={bad_bl!r} returned {res.returncode}"

    for bad_hz in ("", "0", "-5", "500hz", " 500", "999999999"):
        res = subprocess.run(
            [str(NATIVE_BINARY), "--scan-hz", bad_hz],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, f"--scan-hz={bad_hz!r} returned {res.returncode}"


@pytest.mark.parametrize("backend", ["interpreter", "native"])
def test_truncated_frame_eof_exits_cleanly_without_traceback(backend: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        sock.sendall(b'{"seq":1,"partial":')
        sock.close()
        rc = proc.wait(timeout=2.0)
        stderr_out = proc.stderr.read() if proc.stderr else ""
        assert rc == 0, f"{backend} rc={rc}, stderr={stderr_out!r}"
        assert "Traceback" not in stderr_out
        assert "BrokenPipeError" not in stderr_out
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)


@pytest.mark.parametrize("backend", ["interpreter", "native"])
def test_protocol_backwards_compat_and_dynamic_ssm_k_switch(backend: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        # 1. Omitted Stage 3 fields reproduce legacy defaults (0.73 / 1.23)
        p1 = _sample_protocol_payload(1, born_latched=False)
        sock.sendall(frame_payload_with_crc(p1))
        r1 = _recv_line(sock)
        assert r1["ok"] is True
        assert r1["eState"] == 0
        assert r1["fProtectiveDistS"] == pytest.approx(0.73, abs=1e-12)
        assert r1["fDynamicStopDistM"] == pytest.approx(0.73, abs=1e-12)
        assert r1["fDynamicWarnDistM"] == pytest.approx(1.23, abs=1e-12)
        assert r1["fManualScale"] == pytest.approx(1.0, abs=1e-12)

        # 2. Explicit Stage 3 fields with small t_stop=0.10 -> initial Sp=0.49 <= 0.500 triggers K=2.0 -> 0.55
        p2 = _sample_stage3_payload(2, born_latched=False)
        p2["fStopTimeSec"] = 0.10
        p2["fPersonSpeed"] = 1.6
        p2["bStart"] = True
        sock.sendall(frame_payload_with_crc(p2))
        r2 = _recv_line(sock)
        assert r2["ok"] is True
        assert r2["eState"] == 1
        assert r2["fDynamicStopDistM"] == pytest.approx(0.55, abs=1e-12)
        assert r2["fDynamicWarnDistM"] == pytest.approx(1.05, abs=1e-12)

        # 3. Negative Gap 1 inputs clamp >= 0 (t_stop=-0.5 -> 0.0 -> Sp=0.35 after K=2.0 switch)
        p3 = _sample_stage3_payload(3, born_latched=False)
        p3["fStopTimeSec"] = -0.5
        p3["fUpstreamDelaySec"] = -0.2
        p3["fEnvelopeOverrunM"] = -0.3
        p3["fRobotApproachSpeed"] = -2.0
        sock.sendall(frame_payload_with_crc(p3))
        r3 = _recv_line(sock)
        assert r3["ok"] is True
        assert r3["bLatched"] is False
        assert r3["fDynamicStopDistM"] == pytest.approx(0.35, abs=1e-12)

        # 4. Non-finite new parameter latches fault bit 1048576
        p4 = _sample_stage3_payload(4, born_latched=False)
        p4["fStopTimeSec"] = encode_float_json(float("nan"))
        sock.sendall(frame_payload_with_crc(p4))
        r4 = _recv_line(sock)
        assert r4["ok"] is True
        assert r4["bLatched"] is True
        assert r4["eState"] == 3
        assert (int(r4["nFaultCode"]) & 1048576) != 0

        sock.sendall(b'{"cmd":"shutdown"}\n')
        sock.close()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)


@pytest.mark.parametrize("backend", ["interpreter", "native"])
def test_stage3_validation_plane_normal_manual_scale_and_overspeed(backend: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    # A. Explicit fPropTcpSpeed in MANUAL + mode change stop + overspeed debounce
    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        p1 = _sample_protocol_payload(1, born_latched=False)
        sock.sendall(frame_payload_with_crc(p1))
        r1 = _recv_line(sock)
        assert r1["ok"] is True and r1["eState"] == 0 and r1["fManualScale"] == pytest.approx(1.0)

        p2 = _sample_stage3_payload(2, born_latched=False)
        p2["bStart"] = True
        sock.sendall(frame_payload_with_crc(p2))
        r2 = _recv_line(sock)
        assert r2["eState"] == 1 and r2["bMotionEnable"] is True

        # Switch AUTO -> MANUAL while RUNNING -> stops to READY without latch
        p3 = _sample_stage3_payload(3, born_latched=False)
        p3["bModeAuto"] = False
        p3["bModeManual"] = True
        p3["bStart"] = False
        sock.sendall(frame_payload_with_crc(p3))
        r3 = _recv_line(sock)
        assert r3["eState"] == 0 and r3["bMotionEnable"] is False and r3["bLatched"] is False

        # Start rising edge in MANUAL with fPropTcpSpeed = 0.50 -> fManualScale = 0.50
        p4 = _sample_stage3_payload(4, born_latched=False)
        p4["bModeAuto"] = False
        p4["bModeManual"] = True
        p4["bStart"] = True
        p4["fPropTcpSpeed"] = 0.50
        sock.sendall(frame_payload_with_crc(p4))
        r4 = _recv_line(sock)
        assert r4["eState"] == 1 and r4["bMotionEnable"] is True
        assert r4["fManualScale"] == pytest.approx(0.50, abs=1e-12)
        assert r4["fSpeedScale"] == pytest.approx(0.50, abs=1e-12)

        # Measured fTcpSpeed = 0.30 (>0.26) rides 25 ticks, latches bit 2097152 on tick 26
        seq = 5
        for tick_idx in range(26):
            pt = _sample_stage3_payload(seq, born_latched=False)
            pt["fNowMono"] = (seq - 1) * 0.002
            pt["fSensorStampA"] = pt["fNowMono"]
            pt["fSensorStampB"] = pt["fNowMono"]
            pt["nSeq"] = seq
            pt["bModeAuto"] = False
            pt["bModeManual"] = True
            pt["fPropTcpSpeed"] = 0.50
            pt["fTcpSpeed"] = 0.30
            sock.sendall(frame_payload_with_crc(pt))
            rt = _recv_line(sock)
            if tick_idx < 25:
                assert rt["bLatched"] is False
                assert (int(rt["nFaultCode"]) & 2097152) == 0
            else:
                assert rt["bLatched"] is True
                assert rt["eState"] == 3
                assert (int(rt["nFaultCode"]) & 2097152) != 0
            seq += 1

        sock.sendall(b'{"cmd":"shutdown"}\n')
        sock.close()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)

    # B. Invalid parameter checks: non-unit plane normal, negative margin, negative TCP speeds
    cases = [
        {"bEnableSafetyPlanes": True, "fPlaneNormalX": 2.0, "fPlaneNormalY": 0.0, "fPlaneNormalZ": 0.0},
        {"bEnableSafetyPlanes": True, "fPlaneNormalX": 0.0, "fPlaneNormalY": 0.0, "fPlaneNormalZ": 0.0},
        {"bEnableSafetyPlanes": True, "fPlaneMarginM": -0.1},
        {"fTcpSpeed": -0.01},
        {"fPropTcpSpeed": -0.01},
        {"fPropTcpSpeed": encode_float_json(float("nan"))},
    ]
    for idx, overrides in enumerate(cases):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir(parents=True, exist_ok=True)
        proc, sock = _start_server(backend, case_dir, born_latched=0)
        try:
            payload = _sample_stage3_payload(1, born_latched=False)
            payload.update(overrides)
            sock.sendall(frame_payload_with_crc(payload))
            resp = _recv_line(sock)
            assert resp["ok"] is True
            assert resp["bLatched"] is True
            assert resp["eState"] == 3
            assert (int(resp["nFaultCode"]) & 1048576) != 0, f"failed for {overrides}"
            sock.sendall(b'{"cmd":"shutdown"}\n')
            sock.close()
            assert proc.wait(timeout=2.0) == 0
        finally:
            if sock.fileno() >= 0:
                sock.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=1.0)


def test_stage2_files_typography_and_hygiene() -> None:
    targets = [
        PROJECT_ROOT / "challenge" / "plc" / "native" / ".gitignore",
        PROJECT_ROOT / "challenge" / "plc" / "native" / "build_plc.sh",
        PROJECT_ROOT / "challenge" / "plc" / "native" / "plc_server.cpp",
        PROJECT_ROOT / "challenge" / "plc" / "closed_loop_sim.py",
        PROJECT_ROOT / "challenge" / "plc" / "safety" / "SAFETY-APP.md",
        PROJECT_ROOT / "challenge" / "plc" / "safety" / "STANDARDS-COMPLIANCE.md",
        PROJECT_ROOT / "challenge" / "plc" / "README.md",
        PROJECT_ROOT / "challenge" / "README.md",
        Path(__file__).resolve(),
    ]
    extra_b64 = ("XGJoeWRyb2dlblxi", "XGJuZW9uXGI=", "XGJvcHVzXGI=", "ZGVlcCByZXNlYXJjaA==")
    denylist = DENYLIST_PATTERNS + tuple(
        base64.b64decode(item).decode("utf-8") for item in extra_b64
    )
    local_prefixes = (
        base64.b64decode("L3dvcmtzcGFjZS8=").decode("utf-8"),
        base64.b64decode("L2hvbWUv").decode("utf-8"),
    )
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash U+2014 in {path}"
        assert "\u2013" not in text, f"En dash U+2013 in {path}"
        for pat in denylist:
            m = re.search(pat, text, re.I)
            assert m is None, f"Denylisted {pat!r} matched {m.group(0)!r} in {path}"
        if path.suffix in {".md", ".sh", ".cpp", ".py"}:
            for prefix in local_prefixes:
                assert prefix not in text, f"Machine-local path {prefix!r} in {path}"


@pytest.mark.parametrize("backend", ["interpreter", "native"])
def test_nonfinite_float_string_casing_parity(backend: str, tmp_path: Path) -> None:
    if backend == "native" and not _NATIVE_OK:
        pytest.skip(_NATIVE_SKIP_REASON)

    proc, sock = _start_server(backend, tmp_path, born_latched=0)
    try:
        for seq_i, (fld, tok) in enumerate(
            [
                ("fPersonDistA", "NAN"),
                ("fPersonDistB", "INF"),
                ("fStopTimeSec", "-infinity"),
            ],
            start=1,
        ):
            p = _sample_stage3_payload(seq_i, born_latched=False)
            p["fNowMono"] = seq_i * 0.002
            p["fSensorStampA"] = seq_i * 0.002
            p["fSensorStampB"] = seq_i * 0.002
            p["nSeq"] = seq_i
            p[fld] = tok
            sock.sendall(frame_payload_with_crc(p))
            r = _recv_line(sock)
            assert r["ok"] is True
            assert r["bLatched"] is True
            assert r["bMotionEnable"] is False
            assert (int(r["nFaultCode"]) & (4 if fld.startswith("fPerson") else 1048576)) != 0

        sock.sendall(b'{"cmd":"shutdown"}\n')
        sock.close()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if sock.fileno() >= 0:
            sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)


def test_host_uncommanded_restart_audit_checks_intent_and_ai_reset() -> None:
    """Verify ClosedLoopSession.uncommanded_restarts rejects bad intent or ai_reset_request."""
    with ClosedLoopSession("interpreter", born_latched=True) as s:
        s.reset_seq += 1
        s.step(
            "bad_intent_ack",
            ack=True,
            reset_seq=s.reset_seq,
            require_intent_bind=True,
            pending_intent_id=10,
            ack_intent_id=9,
        )
        assert s.saw_valid_ack is False
        s.step("rel", ack=False)
        s.reset_seq += 1
        s.step(
            "ai_reset_ack",
            ack=True,
            ai_reset_request=True,
            reset_seq=s.reset_seq,
            require_intent_bind=True,
            pending_intent_id=10,
            ack_intent_id=10,
        )
        assert s.saw_valid_ack is False
        assert s.last_accepted_intent_id == 0
