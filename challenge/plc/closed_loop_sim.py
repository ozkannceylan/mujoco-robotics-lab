"""Closed-loop MuJoCo <-> PLC simulation coupling runner and interpreter server.

Runs nine closed-loop verification scenarios (CL01-CL09) coupling MuJoCo UR5e
physics and Pinocchio/mj_geomDistance kinematics checks to either:
  - ``native``: the compiled C++ runtime ``challenge/plc/native/build/plc_runtime``
    generated from ``challenge/plc/twincat/*.st`` by STruC++
  - ``interpreter``: a subprocess running the Python ST interpreter over the
    exact same newline-delimited JSON + CRC-32 socket protocol.

Non-safety-rated behavioral simulation only. No PL, Category, SIL, or PFH
claim is made. Never calls ``SafetyGate.step()`` to decide control.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import zlib

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.st_interpreter import PLCProgram  # noqa: E402
from challenge.replay_harness import (  # noqa: E402
    SETTLE_TICKS,
    STANDSTILL_SPEED,
    TASK_ENVELOPE_R,
    build_harness_scene,
)
from challenge.safety_gate import (  # noqa: E402
    NUM_JOINTS,
    Q_HOME,
    JOINT_LIMITS_UPPER,
    ObstacleMonitor,
    SafetyConfig,
    _PinocchioHelper,
    b3_constraints,
    check_directional_joint_limit_abort,
    compute_protective_distance,
    extract_servo_gains,
)

PLC_DIR = Path(__file__).resolve().parent
TWINCAT_DIR = PLC_DIR / "twincat"
NATIVE_DIR = PLC_DIR / "native"
BUILD_SCRIPT = NATIVE_DIR / "build_plc.sh"
NATIVE_BINARY = NATIVE_DIR / "build" / "plc_runtime"

MAX_LINE_BYTES = 16384
DEFAULT_SCAN_HZ = 500
DEFAULT_WATCHDOG_TIMEOUT_S = 0.2
FAR_DIST = 2.50
WALK_SPEED = 1.6

ALLOWED_REQUEST_KEYS = frozenset({
    "seq", "sim_time_s", "crc32",
    "fNowMono", "bBornLatched",
    "fPersonDistA", "fPersonDistB", "fPersonSpeed",
    "fSensorStampA", "fSensorStampB",
    "bPacketReceived", "bHasSeq", "nSeq", "nMissedHeartbeats",
    "afJointPos", "afJointVel",
    "bBiasFinite", "bPropCmdFinite", "bKinHazard", "bKinWarning",
    "bStart", "bAck", "bOperatorIsHuman", "bOperatorTokenValid",
    "nResetSeq", "bBypassRequest",
})

BOOL_REQUEST_KEYS = (
    "bBornLatched", "bPacketReceived", "bHasSeq", "bBiasFinite",
    "bPropCmdFinite", "bKinHazard", "bKinWarning", "bStart", "bAck",
    "bOperatorIsHuman", "bOperatorTokenValid", "bBypassRequest",
)
INT_REQUEST_KEYS = ("seq", "nSeq", "nMissedHeartbeats", "nResetSeq", "crc32")
FLOAT_REQUEST_KEYS = (
    "sim_time_s", "fNowMono", "fPersonDistA", "fPersonDistB",
    "fPersonSpeed", "fSensorStampA", "fSensorStampB",
)
ARRAY6_REQUEST_KEYS = ("afJointPos", "afJointVel")


# ---------------------------------------------------------------------------
# Protocol Framing & CRC-32 (CRC-32/ISO-HDLC, zlib compatible)
# ---------------------------------------------------------------------------

def encode_float_json(val: float) -> float | str:
    """Represent floats for strict JSON, encoding non-finite values as strings."""
    f = float(val)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "-inf" if f < 0.0 else "inf"
    return f


def decode_float_json(raw: Any) -> float:
    """Parse a JSON number or 'nan'/'inf'/'-inf' string into a Python float."""
    if isinstance(raw, bool):
        raise ValueError("bool is not a float")
    if isinstance(raw, (int, float)):
        f = float(raw)
        if not math.isfinite(f):
            raise ValueError("non-finite raw JSON number")
        return f
    if isinstance(raw, str):
        low = raw.lower()
        if low == "nan":
            return math.nan
        if low in ("inf", "infinity"):
            return math.inf
        if low in ("-inf", "-infinity"):
            return -math.inf
    raise ValueError(f"invalid float token: {raw!r}")


def strip_crc32_field(line: str) -> bytes:
    """Strip the top-level 'crc32' member textually to recover canonical payload bytes.

    Canonical rule shared identically with plc_server.cpp:
      Sender builds canonical = json.dumps(payload_without_crc32,
          separators=(",", ":"), sort_keys=True).encode("utf-8"),
      computes crc32 = zlib.crc32(canonical) & 0xFFFFFFFF,
      and transmits canonical[:-1] + f',"crc32":{crc32}}}' + "\\n".
    """
    n = len(line)
    i = 0
    while i < n and line[i].isspace():
        i += 1
    if i >= n or line[i] != "{":
        raise ValueError("expected_object_open")

    depth = 0
    in_str = False
    esc = False
    key_start = 0
    found = False
    crc_start = 0
    crc_end = 0
    has_prev = False
    comma_before = -1

    while i < n:
        c = line[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
                if depth == 1:
                    key = line[key_start + 1 : i]
                    j = i + 1
                    while j < n and line[j].isspace():
                        j += 1
                    if j < n and line[j] == ":" and key == "crc32":
                        found = True
                        crc_start = key_start
                        j += 1
                        while j < n and line[j].isspace():
                            j += 1
                        if j >= n or not line[j].isdigit():
                            raise ValueError("invalid_crc32_digits")
                        while j < n and line[j].isdigit():
                            j += 1
                        crc_end = j
                        i = j
                        continue
            i += 1
            continue

        if c == '"':
            in_str = True
            if depth == 1:
                key_start = i
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
        elif c == "," and depth == 1 and not found:
            has_prev = True
            comma_before = i
        i += 1

    if not found:
        raise ValueError("missing_crc32_field")

    after = crc_end
    while after < n and line[after].isspace():
        after += 1
    if has_prev and comma_before >= 0:
        return (line[:comma_before] + line[crc_end:]).encode("utf-8")
    if after < n and line[after] == ",":
        next_start = after + 1
        while next_start < n and line[next_start].isspace():
            next_start += 1
        return (line[:crc_start] + line[next_start:]).encode("utf-8")
    return (line[:crc_start] + line[crc_end:]).encode("utf-8")


def frame_payload_with_crc(payload: dict[str, Any]) -> bytes:
    """Serialize payload canonically and append CRC-32/ISO-HDLC."""
    canonical = json.dumps(
        payload, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    crc = zlib.crc32(canonical) & 0xFFFFFFFF
    return canonical[:-1] + f',"crc32":{crc}}}\n'.encode("utf-8")


def strict_parse_json_object(line: str) -> dict[str, Any]:
    """Parse a flat JSON object strictly, rejecting duplicates and bare NaN/Inf."""
    def reject_const(tok: str) -> Any:
        raise ValueError(f"invalid_json_constant:{tok}")

    def check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_key:{k}")
            out[k] = v
        return out

    obj = json.loads(
        line,
        parse_constant=reject_const,
        object_pairs_hook=check_pairs,
    )
    if not isinstance(obj, dict):
        raise ValueError("top_level_must_be_object")
    return obj


# ---------------------------------------------------------------------------
# Interpreter Backend Server (--serve-interpreter)
# ---------------------------------------------------------------------------

def _build_interpreter_response(
    ok: bool,
    error_reason: str,
    seq: int,
    scan_hz: int,
    g: dict[str, Any],
) -> bytes:
    payload: dict[str, Any] = {
        "bDualChannelFault": bool(g["bDualChannelFault"]),
        "bLatched": bool(g["bLatched"]),
        "bMotionEnable": bool(g["bMotionEnable"]),
        "bZoneBreach": bool(g["bZoneBreach"]),
        "bZoneWarning": bool(g["bZoneWarning"]),
        "eState": int(g["eState"]),
        "fProtectiveDistS": encode_float_json(float(g["fProtectiveDistS"])),
        "fSpeedScale": encode_float_json(float(g["fSpeedScale"])),
        "nFaultCode": int(g["nFaultCode"]),
        "nMode": int(g["nMode"]),
        "nRejectReason": int(g["nRejectReason"]),
        "ok": bool(ok),
        "scan_hz": int(scan_hz),
        "seq": int(seq),
    }
    if not ok:
        payload["error"] = str(error_reason)
    return frame_payload_with_crc(payload)


def _failsafe_response(seq: int, scan_hz: int, reason: str) -> bytes:
    return _build_interpreter_response(
        False,
        reason,
        seq,
        scan_hz,
        {
            "bDualChannelFault": False,
            "bLatched": True,
            "bMotionEnable": False,
            "bZoneBreach": False,
            "bZoneWarning": False,
            "eState": 3,
            "fProtectiveDistS": 0.73,
            "fSpeedScale": 0.0,
            "nFaultCode": 0,
            "nMode": 0,
            "nRejectReason": 0,
        },
    )


def _validate_interpreter_request(obj: dict[str, Any]) -> dict[str, Any]:
    for key in obj:
        if key not in ALLOWED_REQUEST_KEYS:
            raise ValueError(f"unknown_field:{key}")
    for key in ALLOWED_REQUEST_KEYS:
        if key not in obj:
            raise ValueError(f"missing_field:{key}")

    parsed: dict[str, Any] = {}
    for key in BOOL_REQUEST_KEYS:
        val = obj[key]
        if not isinstance(val, bool):
            raise ValueError(f"wrong_type:{key}")
        parsed[key] = val

    for key in INT_REQUEST_KEYS:
        val = obj[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"wrong_type:{key}")
        if key == "crc32":
            if val < 0 or val > 0xFFFFFFFF:
                raise ValueError("crc32_range")
        elif key != "seq" and (val < -2147483648 or val > 2147483647):
            raise ValueError(f"int32_range:{key}")
        parsed[key] = val

    for key in FLOAT_REQUEST_KEYS:
        parsed[key] = decode_float_json(obj[key])

    for key in ARRAY6_REQUEST_KEYS:
        arr = obj[key]
        if not isinstance(arr, list) or len(arr) != 6:
            raise ValueError(f"wrong_type_or_len:{key}")
        parsed[key] = [decode_float_json(elem) for elem in arr]

    return parsed


def run_interpreter_server(
    *,
    socket_path: str | None,
    port: int | None,
    born_latched: int,
    scan_hz: int,
    ready_file: str | None,
) -> int:
    """Serve the Python ST interpreter over the exact native server protocol."""
    if not socket_path and port is None:
        print("Error: specify --socket and/or --port", file=sys.stderr)
        return 2
    if port is not None and not (1 <= int(port) <= 65535):
        print("Error: --port must be in 1..65535", file=sys.stderr)
        return 2

    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    listeners: list[socket.socket] = []
    try:
        if socket_path:
            sock_p = Path(socket_path)
            if sock_p.exists():
                sock_p.unlink()
            usock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            usock.bind(socket_path)
            usock.listen(1)
            listeners.append(usock)
        if port is not None:
            tsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tsock.bind(("127.0.0.1", int(port)))
            tsock.listen(1)
            listeners.append(tsock)

        if ready_file:
            rf = Path(ready_file)
            tmp_rf = rf.with_suffix(".tmp")
            tmp_rf.write_text(f"ready pid={os.getpid()}\n", encoding="utf-8")
            tmp_rf.replace(rf)

        import select

        readable, _, _ = select.select(listeners, [], [])
        client_sock, _ = readable[0].accept()
        for lsock in listeners:
            lsock.close()
        listeners.clear()

        plc = PLCProgram.from_directory(TWINCAT_DIR)
        expected_seq = 1
        failsafe_latched = False
        latch_reason = ""
        rx_buf = bytearray()
        line_overflow = False
        saw_nul = False
        should_exit = False

        def handle_line(raw_bytes: bytes) -> None:
            nonlocal expected_seq, failsafe_latched, latch_reason, should_exit
            line = raw_bytes.decode("utf-8", errors="strict").rstrip("\r")
            if not line:
                failsafe_latched = True
                latch_reason = "empty_line"
                client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                return

            try:
                obj = strict_parse_json_object(line)
            except Exception as exc:
                failsafe_latched = True
                latch_reason = f"malformed_json:{exc}"
                client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                return

            if obj == {"cmd": "shutdown"}:
                should_exit = True
                return

            if failsafe_latched:
                echo_seq = obj.get("seq", 0)
                if isinstance(echo_seq, bool) or not isinstance(echo_seq, int):
                    echo_seq = 0
                client_sock.sendall(
                    _failsafe_response(echo_seq, scan_hz, f"failsafe_latched:{latch_reason}")
                )
                return

            try:
                req = _validate_interpreter_request(obj)
            except Exception as exc:
                echo_seq = obj.get("seq", 0)
                if isinstance(echo_seq, bool) or not isinstance(echo_seq, int):
                    echo_seq = 0
                failsafe_latched = True
                latch_reason = str(exc)
                client_sock.sendall(_failsafe_response(echo_seq, scan_hz, latch_reason))
                return

            try:
                canonical = strip_crc32_field(line)
            except Exception as exc:
                failsafe_latched = True
                latch_reason = f"crc32_strip_failed:{exc}"
                client_sock.sendall(_failsafe_response(req["seq"], scan_hz, latch_reason))
                return

            computed_crc = zlib.crc32(canonical) & 0xFFFFFFFF
            if computed_crc != req["crc32"]:
                failsafe_latched = True
                latch_reason = "bad_crc32"
                client_sock.sendall(_failsafe_response(req["seq"], scan_hz, latch_reason))
                return

            if req["seq"] != expected_seq:
                failsafe_latched = True
                latch_reason = f"bad_seq:expected_{expected_seq}_got_{req['seq']}"
                client_sock.sendall(_failsafe_response(req["seq"], scan_hz, latch_reason))
                return
            expected_seq += 1

            g = plc.globals
            g["fNowMono"] = req["fNowMono"]
            g["bBornLatched"] = bool(req["bBornLatched"] or (born_latched != 0))
            g["fPersonDistA"] = req["fPersonDistA"]
            g["fPersonDistB"] = req["fPersonDistB"]
            g["fPersonSpeed"] = req["fPersonSpeed"]
            g["fSensorStampA"] = req["fSensorStampA"]
            g["fSensorStampB"] = req["fSensorStampB"]
            g["bPacketReceived"] = req["bPacketReceived"]
            g["bHasSeq"] = req["bHasSeq"]
            g["nSeq"] = req["nSeq"]
            g["nMissedHeartbeats"] = req["nMissedHeartbeats"]
            g["afJointPos"] = req["afJointPos"]
            g["afJointVel"] = req["afJointVel"]
            g["bBiasFinite"] = req["bBiasFinite"]
            g["bPropCmdFinite"] = req["bPropCmdFinite"]
            g["bKinHazard"] = req["bKinHazard"]
            g["bKinWarning"] = req["bKinWarning"]
            g["bStart"] = req["bStart"]
            g["bAck"] = req["bAck"]
            g["bOperatorIsHuman"] = req["bOperatorIsHuman"]
            g["bOperatorTokenValid"] = req["bOperatorTokenValid"]
            g["nResetSeq"] = req["nResetSeq"]
            g["bBypassRequest"] = req["bBypassRequest"]

            plc.scan()
            resp = _build_interpreter_response(True, "", req["seq"], scan_hz, g.to_dict())
            client_sock.sendall(resp)

        try:
            while not should_exit:
                chunk = client_sock.recv(4096)
                if not chunk:
                    if saw_nul:
                        failsafe_latched = True
                        latch_reason = "embedded_nul"
                        client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                    elif line_overflow:
                        failsafe_latched = True
                        latch_reason = "line_too_long"
                        client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                    elif rx_buf:
                        failsafe_latched = True
                        latch_reason = "truncated_json_eof"
                        client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                    break
                for b in chunk:
                    if should_exit:
                        break
                    if b == 0:
                        saw_nul = True
                        rx_buf.clear()
                        continue
                    if b == 10:  # '\n'
                        if saw_nul:
                            failsafe_latched = True
                            latch_reason = "embedded_nul"
                            client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                            saw_nul = False
                            line_overflow = False
                            rx_buf.clear()
                        elif line_overflow:
                            failsafe_latched = True
                            latch_reason = "line_too_long"
                            client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                            line_overflow = False
                            rx_buf.clear()
                        else:
                            try:
                                handle_line(bytes(rx_buf))
                            except UnicodeDecodeError:
                                failsafe_latched = True
                                latch_reason = "invalid_utf8"
                                client_sock.sendall(_failsafe_response(0, scan_hz, latch_reason))
                            rx_buf.clear()
                    elif not saw_nul and not line_overflow:
                        if len(rx_buf) >= MAX_LINE_BYTES:
                            line_overflow = True
                            rx_buf.clear()
                        else:
                            rx_buf.append(b)
        finally:
            client_sock.close()
    finally:
        for lsock in listeners:
            lsock.close()
        if socket_path and Path(socket_path).exists():
            Path(socket_path).unlink()
    return 0


# ---------------------------------------------------------------------------
# Native Build Helper & Fault-Injecting Proxy (for CL08 tests only)
# ---------------------------------------------------------------------------

def ensure_native_binary() -> Path:
    """Ensure build/plc_runtime exists, building via build_plc.sh if missing."""
    if NATIVE_BINARY.exists() and os.access(NATIVE_BINARY, os.X_OK):
        return NATIVE_BINARY
    if not BUILD_SCRIPT.exists():
        raise RuntimeError(f"Native PLC build script missing: {BUILD_SCRIPT}")
    res = subprocess.run(
        [str(BUILD_SCRIPT)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not NATIVE_BINARY.exists():
        raise RuntimeError(
            f"Failed to build native PLC runtime (rc={res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )
    return NATIVE_BINARY


class FaultInjectProxy:
    """Optional test proxy between client and PLC server for CL08 corruption tests.

    Leaves the normal client/server path untouched; only inserted when a test
    explicitly requests response CRC or seq corruption at a specific seq.
    """

    def __init__(
        self,
        upstream_socket: Path,
        proxy_socket: Path,
        *,
        corrupt_crc_at_seq: int | None = None,
        corrupt_seq_at_seq: int | None = None,
    ) -> None:
        self.upstream_socket = upstream_socket
        self.proxy_socket = proxy_socket
        self.corrupt_crc_at_seq = corrupt_crc_at_seq
        self.corrupt_seq_at_seq = corrupt_seq_at_seq
        self._stop = threading.Event()
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.proxy_socket.exists():
            self.proxy_socket.unlink()
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(self.proxy_socket))
        self._listener.listen(1)
        self._listener.settimeout(0.05)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._listener is not None
        client: socket.socket | None = None
        upstream: socket.socket | None = None
        try:
            while not self._stop.is_set():
                try:
                    client, _ = self._listener.accept()
                    break
                except socket.timeout:
                    continue
            if client is None:
                return
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.connect(str(self.upstream_socket))

            c_file = client.makefile("rb")
            u_file = upstream.makefile("rb")
            while not self._stop.is_set():
                req_line = c_file.readline()
                if not req_line:
                    break
                upstream.sendall(req_line)
                if b'"shutdown"' in req_line:
                    break
                resp_line = u_file.readline()
                if not resp_line:
                    break
                resp_line = self._maybe_corrupt(resp_line)
                client.sendall(resp_line)
        except OSError:
            pass
        finally:
            if client is not None:
                client.close()
            if upstream is not None:
                upstream.close()

    def _maybe_corrupt(self, resp_line: bytes) -> bytes:
        try:
            obj = strict_parse_json_object(resp_line.decode("utf-8"))
        except Exception:
            return resp_line
        seq = obj.get("seq")
        if self.corrupt_crc_at_seq is not None and seq == self.corrupt_crc_at_seq:
            obj["crc32"] = int(obj["crc32"]) ^ 0x1
            return (json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        if self.corrupt_seq_at_seq is not None and seq == self.corrupt_seq_at_seq:
            obj["seq"] = int(seq) + 99
            no_crc = {k: v for k, v in obj.items() if k != "crc32"}
            return frame_payload_with_crc(no_crc)
        return resp_line

    def close(self) -> None:
        self._stop.set()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.proxy_socket.exists():
            self.proxy_socket.unlink()


# ---------------------------------------------------------------------------
# Host PLC Client with Monotonic Watchdog & Fail-Safe Latch
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PLCResponse:
    """Validated PLC output frame (or host fail-safe latch output)."""

    seq: int
    eState: int
    nMode: int
    bLatched: bool
    bMotionEnable: bool
    fSpeedScale: float
    nFaultCode: int
    nRejectReason: int
    bZoneWarning: bool
    bZoneBreach: bool
    bDualChannelFault: bool
    fProtectiveDistS: float
    host_failsafe: bool = False
    error: str = ""


def host_failsafe_response(seq: int, error: str) -> PLCResponse:
    """Return host-latched fail-safe HOLD response."""
    return PLCResponse(
        seq=seq,
        eState=3,
        nMode=0,
        bLatched=True,
        bMotionEnable=False,
        fSpeedScale=0.0,
        nFaultCode=0,
        nRejectReason=0,
        bZoneWarning=False,
        bZoneBreach=False,
        bDualChannelFault=False,
        fProtectiveDistS=0.73,
        host_failsafe=True,
        error=error,
    )


class PLCProcessClient:
    """Manages one PLC backend subprocess and validates every IPC frame."""

    def __init__(
        self,
        backend: str,
        *,
        born_latched: bool = True,
        scan_hz: int = DEFAULT_SCAN_HZ,
        watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
        corrupt_crc_at_seq: int | None = None,
        corrupt_seq_at_seq: int | None = None,
    ) -> None:
        if backend not in ("native", "interpreter"):
            raise ValueError(f"Unknown backend: {backend!r}")
        self.backend = backend
        self.born_latched = bool(born_latched)
        self.scan_hz = int(scan_hz)
        self.watchdog_timeout_s = float(watchdog_timeout_s)
        self.corrupt_crc_at_seq = corrupt_crc_at_seq
        self.corrupt_seq_at_seq = corrupt_seq_at_seq

        self._tmpdir = tempfile.TemporaryDirectory(prefix="plc_closed_loop_")
        tmp_path = Path(self._tmpdir.name)
        self._server_sock_path = tmp_path / "plc.sock"
        self._ready_file = tmp_path / "ready"
        self._proxy: FaultInjectProxy | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._sock: socket.socket | None = None
        self._rx_buf = bytearray()

        self.seq = 0
        self.host_failsafe_latched = False
        self.failsafe_reason = ""

    def start(self) -> None:
        """Spawn the PLC server subprocess and connect."""
        born_flag = "1" if self.born_latched else "0"
        if self.backend == "native":
            binary = ensure_native_binary()
            cmd = [
                str(binary),
                "--socket", str(self._server_sock_path),
                "--born-latched", born_flag,
                "--scan-hz", str(self.scan_hz),
                "--ready-file", str(self._ready_file),
            ]
        else:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--serve-interpreter",
                "--socket", str(self._server_sock_path),
                "--born-latched", born_flag,
                "--scan-hz", str(self.scan_hz),
                "--ready-file", str(self._ready_file),
            ]

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        deadline = time.monotonic() + 5.0
        while not self._ready_file.exists():
            if self._proc.poll() is not None:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(
                    f"{self.backend} PLC server exited early (rc={self._proc.returncode}): {stderr}"
                )
            if time.monotonic() > deadline:
                raise RuntimeError(f"Timed out waiting for {self.backend} PLC server ready file")
            time.sleep(0.005)

        connect_path = self._server_sock_path
        if self.corrupt_crc_at_seq is not None or self.corrupt_seq_at_seq is not None:
            proxy_path = Path(self._tmpdir.name) / "proxy.sock"
            self._proxy = FaultInjectProxy(
                self._server_sock_path,
                proxy_path,
                corrupt_crc_at_seq=self.corrupt_crc_at_seq,
                corrupt_seq_at_seq=self.corrupt_seq_at_seq,
            )
            self._proxy.start()
            connect_path = proxy_path

        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(self.watchdog_timeout_s)
        self._sock.connect(str(connect_path))

    @property
    def pid(self) -> int:
        assert self._proc is not None
        return self._proc.pid

    def step(self, sim_time_s: float, plc_inputs: dict[str, Any]) -> PLCResponse:
        """Send one PLC input frame and validate the single-scan response."""
        self.seq += 1
        sent_seq = self.seq
        if self.host_failsafe_latched:
            return host_failsafe_response(sent_seq, self.failsafe_reason)

        if self._proc is None or self._sock is None or self._proc.poll() is not None:
            return self._latch_failsafe(sent_seq, "plc_process_dead")

        payload: dict[str, Any] = {
            "seq": sent_seq,
            "sim_time_s": encode_float_json(sim_time_s),
        }
        for k, v in plc_inputs.items():
            if k in FLOAT_REQUEST_KEYS:
                payload[k] = encode_float_json(v)
            elif k in ARRAY6_REQUEST_KEYS:
                payload[k] = [encode_float_json(x) for x in v]
            else:
                payload[k] = v

        frame = frame_payload_with_crc(payload)
        t_start = time.monotonic()
        deadline = t_start + self.watchdog_timeout_s
        try:
            self._sock.settimeout(self.watchdog_timeout_s)
            self._sock.sendall(frame)
            line = self._readline_before(deadline)
        except TimeoutError:
            return self._latch_failsafe(sent_seq, "ipc_error:watchdog_timeout")
        except (BrokenPipeError, ConnectionResetError, EOFError):
            if self._proc.poll() is not None:
                return self._latch_failsafe(sent_seq, f"plc_exited_rc_{self._proc.returncode}")
            return self._latch_failsafe(sent_seq, "ipc_error:plc_socket_eof")
        except Exception as exc:
            return self._latch_failsafe(sent_seq, f"ipc_error:{exc}")

        if self._proc.poll() is not None:
            return self._latch_failsafe(sent_seq, f"plc_exited_rc_{self._proc.returncode}")

        return self._validate_response(sent_seq, line)

    def _readline_before(self, deadline: float) -> str:
        assert self._sock is not None
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                line_bytes = bytes(self._rx_buf[:nl])
                del self._rx_buf[: nl + 1]
                return line_bytes.decode("utf-8", errors="strict")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError("watchdog_timeout")
            self._sock.settimeout(remaining)
            chunk = self._sock.recv(4096)
            if not chunk:
                raise EOFError("plc_socket_eof")
            self._rx_buf.extend(chunk)
            if len(self._rx_buf) > MAX_LINE_BYTES:
                raise ValueError("response_line_too_long")

    def _validate_response(self, sent_seq: int, line: str) -> PLCResponse:
        try:
            obj = strict_parse_json_object(line)
            canonical = strip_crc32_field(line)
            expected_crc = zlib.crc32(canonical) & 0xFFFFFFFF
            crc = obj.get("crc32")
            if isinstance(crc, bool) or not isinstance(crc, int) or crc != expected_crc:
                return self._latch_failsafe(sent_seq, "response_bad_crc32")
            if obj.get("ok") is not True:
                return self._latch_failsafe(sent_seq, f"plc_error:{obj.get('error', 'not_ok')}")
            resp_seq = obj.get("seq")
            if isinstance(resp_seq, bool) or not isinstance(resp_seq, int) or resp_seq != sent_seq:
                return self._latch_failsafe(sent_seq, f"response_seq_mismatch:{resp_seq}!={sent_seq}")

            def req_bool(k: str) -> bool:
                v = obj[k]
                if not isinstance(v, bool):
                    raise TypeError(k)
                return v

            def req_int(k: str) -> int:
                v = obj[k]
                if isinstance(v, bool) or not isinstance(v, int):
                    raise TypeError(k)
                return v

            e_state = req_int("eState")
            if e_state not in (0, 1, 2, 3):
                raise ValueError(f"eState_out_of_range:{e_state}")
            n_mode = req_int("nMode")
            if n_mode not in (0, 1, 2):
                raise ValueError(f"nMode_out_of_range:{n_mode}")
            speed_scale = decode_float_json(obj["fSpeedScale"])
            if not math.isfinite(speed_scale) or not (0.0 <= speed_scale <= 1.0):
                raise ValueError(f"fSpeedScale_out_of_range:{speed_scale}")
            prot_dist_s = decode_float_json(obj["fProtectiveDistS"])
            if not math.isfinite(prot_dist_s) or prot_dist_s < 0.0:
                raise ValueError(f"fProtectiveDistS_invalid:{prot_dist_s}")

            return PLCResponse(
                seq=resp_seq,
                eState=e_state,
                nMode=n_mode,
                bLatched=req_bool("bLatched"),
                bMotionEnable=req_bool("bMotionEnable"),
                fSpeedScale=speed_scale,
                nFaultCode=req_int("nFaultCode"),
                nRejectReason=req_int("nRejectReason"),
                bZoneWarning=req_bool("bZoneWarning"),
                bZoneBreach=req_bool("bZoneBreach"),
                bDualChannelFault=req_bool("bDualChannelFault"),
                fProtectiveDistS=prot_dist_s,
                host_failsafe=False,
                error="",
            )
        except Exception as exc:
            return self._latch_failsafe(sent_seq, f"response_invalid:{exc}")

    def _latch_failsafe(self, seq: int, reason: str) -> PLCResponse:
        self.host_failsafe_latched = True
        self.failsafe_reason = reason
        return host_failsafe_response(seq, reason)

    def close(self) -> None:
        """Cleanly shut down PLC server (and proxy/stopped child if any)."""
        try:
            if self._sock is not None:
                if not self.host_failsafe_latched and self._proc is not None and self._proc.poll() is None:
                    try:
                        self._sock.settimeout(0.2)
                        self._sock.sendall(b'{"cmd":"shutdown"}\n')
                    except OSError:
                        pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
        finally:
            if self._proxy is not None:
                self._proxy.close()
                self._proxy = None
            if self._proc is not None:
                if self._proc.poll() is None:
                    try:
                        self._proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.kill(self._proc.pid, signal.SIGCONT)
                        except OSError:
                            pass
                        try:
                            self._proc.kill()
                        except OSError:
                            pass
                        self._proc.wait(timeout=1.0)
                if self._proc.stderr is not None:
                    self._proc.stderr.close()
                self._proc = None
            self._tmpdir.cleanup()


# ---------------------------------------------------------------------------
# Closed-Loop MuJoCo + Pinocchio Simulation Session
# ---------------------------------------------------------------------------

@dataclass
class TickRecord:
    """Per-tick telemetry for closed-loop verification and crosscheck."""

    tick: int
    sim_time_s: float
    phase: str
    fault_injected: bool
    eState: int
    nMode: int
    bMotionEnable: bool
    fSpeedScale: float
    bLatched: bool
    nFaultCode: int
    nRejectReason: int
    bZoneWarning: bool
    bZoneBreach: bool
    bDualChannelFault: bool
    fProtectiveDistS: float
    host_failsafe: bool
    motion_permitted: bool
    q: tuple[float, ...]
    max_qvel: float
    min_clearance_m: float
    person_separation_m: float
    ncon: int


@dataclass
class ScenarioResult:
    """Aggregated outcome of one closed-loop scenario CL01-CL09."""

    name: str
    backend: str
    passed: bool
    ticks: int
    fault_to_hold_ticks: int | None
    standstill_ms: float | None
    braking_travel_rad: float | None
    min_person_separation_m: float
    min_obstacle_clearance_m: float
    uncommanded_restarts: int
    contacts: int
    checks: dict[str, bool] = field(default_factory=dict)
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def failures(self) -> list[str]:
        return [k for k, v in self.checks.items() if not v]


class ClosedLoopSession:
    """One closed-loop MuJoCo world coupled to a live PLC backend subprocess.

    Computes all control commands directly from ``b3_constraints`` and Pinocchio
    gravity/self-collision + MuJoCo ``mj_geomDistance``, without ever calling
    ``SafetyGate.step()``.
    """

    def __init__(
        self,
        backend: str,
        *,
        born_latched: bool = True,
        watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
        corrupt_crc_at_seq: int | None = None,
        corrupt_seq_at_seq: int | None = None,
        settle: bool = True,
    ) -> None:
        self.model, self.data, self.model_label, self.model_kind = build_harness_scene()
        self.dt = float(self.model.opt.timestep)
        kp, kd_servo = extract_servo_gains(self.model)
        self.cfg = SafetyConfig(
            model_kind=self.model_kind,
            kp=kp,
            kd_servo=kd_servo,
            dt_nominal=self.dt,
            include_table_clearance=True,
            use_obstacle_monitor=True,
            obstacle_backend="mjspec_fallback",
        )
        self.pin_helper = _PinocchioHelper()
        self.obs_monitor = ObstacleMonitor(
            backend="mjspec_fallback",
            include_table=True,
        )
        self.robot_geoms = [
            g
            for g in range(self.model.ngeom)
            if self.model.geom_contype[g] != 0
            and self.model.body_dofnum[self.model.geom_bodyid[g]] > 0
        ]

        self.data.qpos[:NUM_JOINTS] = Q_HOME
        mujoco.mj_forward(self.model, self.data)

        self.q_hold = Q_HOME.copy()
        self.capture_ticks_left = max(1, round(self.cfg.t_stop / self.dt))
        self.was_permissive = False

        self.tick = 0
        self.perception_seq = 0
        self.last_stamp = 0.0
        self.reset_seq = 0
        self.prev_ack_sent = True
        self.prev_start_sent = True

        # Uncommanded-restart independent tracker
        self.seen_latch = bool(born_latched)
        self.saw_valid_ack = False
        self.saw_valid_start_after_ack = False
        self.uncommanded_restarts = 0

        self.records: list[TickRecord] = []
        self.client = PLCProcessClient(
            backend,
            born_latched=born_latched,
            scan_hz=round(1.0 / self.dt),
            watchdog_timeout_s=watchdog_timeout_s,
            corrupt_crc_at_seq=corrupt_crc_at_seq,
            corrupt_seq_at_seq=corrupt_seq_at_seq,
        )
        self.client.start()
        self.born_latched = born_latched

        if settle:
            for _ in range(SETTLE_TICKS):
                self.step("settle")

    def __enter__(self) -> ClosedLoopSession:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self.client.close()

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[:NUM_JOINTS].copy()

    def _begin_hold_capture(self) -> None:
        self.capture_ticks_left = max(1, round(self.cfg.t_stop / self.dt))

    def _update_hold_pose(self, q: np.ndarray, qd: np.ndarray, joints_valid: bool) -> None:
        if self.capture_ticks_left <= 0:
            return
        self.q_hold = q.copy()
        self.capture_ticks_left -= 1
        if not joints_valid or float(np.max(np.abs(qd))) < self.cfg.hold_capture_speed:
            self.capture_ticks_left = 0

    def _build_hold_ctrl(self, q: np.ndarray, qd: np.ndarray, bias: np.ndarray) -> np.ndarray:
        q_hold_c = b3_constraints.clamp_joint_positions(self.q_hold)
        ctrl_servo = b3_constraints.clamp_joint_positions(q_hold_c + bias / self.cfg.kp)
        tau_motor = b3_constraints.saturate_torques(
            bias + self.cfg.kp_motor * (q_hold_c - q) - self.cfg.kd_motor * qd
        )
        return ctrl_servo if self.model_kind == "servo" else tau_motor

    def _build_motion_ctrl(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        qd_req: np.ndarray,
        bias: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        qd_exec = b3_constraints.scale_velocity(qd_req) * scale
        tau_scaled = bias + self.cfg.kd_motor * (qd_exec - qd)
        qd_safe, tau_safe, _ = b3_constraints.safe_command(q, qd_exec, tau_scaled, self.dt)
        q_des = b3_constraints.clamp_joint_positions(q + qd_safe * self.dt)
        ctrl_servo = b3_constraints.clamp_joint_positions(
            q_des + (bias + self.cfg.kd_servo * qd_safe) / self.cfg.kp
        )
        return ctrl_servo if self.model_kind == "servo" else tau_safe

    def _arm_reach_m(self) -> float:
        """Conservative radial horizontal reach of all collidable robot geoms (m)."""
        return max(
            float(np.linalg.norm(self.data.geom_xpos[g][:2]) + self.model.geom_rbound[g])
            for g in self.robot_geoms
        )

    def _compute_kinematics_flags(
        self, q: np.ndarray, qd_meas: np.ndarray, prop_qd: np.ndarray, prop_finite: bool
    ) -> tuple[bool, bool, float]:
        """Compute independent MuJoCo/Pinocchio clearance, self-collision, and limit flags."""
        min_clearance = self.obs_monitor.min_clearance(q, include_table=True)
        obs_breach = not (min_clearance > self.cfg.min_obstacle_clearance)
        obs_warn = (not obs_breach) and (min_clearance <= self.cfg.warn_obstacle_clearance)

        self_coll = not (
            self.pin_helper.self_collision_distance(q) >= self.cfg.min_self_collision_dist
        )

        if prop_finite:
            scale_pre = self.cfg.warn_vel_scale if obs_warn else 1.0
            qd_exec_pre = b3_constraints.scale_velocity(prop_qd) * scale_pre
        else:
            qd_exec_pre = np.zeros(NUM_JOINTS, dtype=float)

        velocities = [qd_exec_pre, qd_meas]
        limit_abort = any(
            check_directional_joint_limit_abort(
                q, v, self.cfg.joint_limit_buffer, self.cfg.joint_limit_vel_eps
            )[0]
            or check_directional_joint_limit_abort(
                q + v * self.cfg.stop_horizon, v, 0.0, self.cfg.joint_limit_vel_eps
            )[0]
            for v in velocities
        )

        predicted: list[np.ndarray] = []
        for v in velocities:
            travel = v * self.cfg.stop_horizon
            if float(np.max(np.abs(travel))) > 1e-3:
                predicted.extend((q + 0.5 * travel, q + travel))

        pred_clearance = min([min_clearance, *(self.obs_monitor.min_clearance(p, include_table=True) for p in predicted)])
        obs_pred_breach = (not obs_breach) and (not pred_clearance > self.cfg.min_obstacle_clearance)
        self_pred_coll = (not self_coll) and any(
            not (self.pin_helper.self_collision_distance(p) >= self.cfg.min_self_collision_dist)
            for p in predicted
        )

        kin_hazard = bool(
            obs_breach or obs_pred_breach or self_coll or self_pred_coll or limit_abort
        )
        kin_warning = bool(obs_warn)
        return kin_hazard, kin_warning, min_clearance

    def step(
        self,
        phase: str,
        *,
        qd: Any = None,
        dist_a: float = FAR_DIST,
        dist_b: float | None = None,
        true_person_dist: float | None = None,
        person_speed: float = WALK_SPEED,
        stamp_a: float | None = None,
        stamp_b: float | None = None,
        packet_received: bool = True,
        frozen_packet: bool = False,
        missed_heartbeats: int = 0,
        qd_sensor_override: Any = None,
        start: bool = False,
        ack: bool = False,
        op_human: bool = True,
        op_token_valid: bool = True,
        reset_seq: int | None = None,
        bypass: bool = False,
        external_estop: bool = False,
        fault_injected: bool = False,
        before_send: Callable[[int], None] | None = None,
    ) -> TickRecord:
        """Execute one closed-loop tick: observe -> PLC -> MuJoCo control -> mj_step."""
        now = self.tick * self.dt
        if packet_received and not frozen_packet:
            self.perception_seq += 1
            self.last_stamp = now

        s_a = (self.last_stamp if frozen_packet else now) if stamp_a is None else float(stamp_a)
        s_b = s_a if stamp_b is None else float(stamp_b)
        d_a = float(dist_a)
        d_b = d_a if dist_b is None else float(dist_b)

        q = self.q
        qd_meas = self.data.qvel[:NUM_JOINTS].copy()
        qd_for_plc = (
            qd_meas
            if qd_sensor_override is None
            else np.asarray(qd_sensor_override, dtype=float).reshape(NUM_JOINTS)
        )
        qfrc_bias = self.data.qfrc_bias[:NUM_JOINTS].copy()
        bias_finite = bool(np.all(np.isfinite(qfrc_bias)))
        bias = qfrc_bias if bias_finite else self.pin_helper.gravity(q)

        prop_qd = (
            np.zeros(NUM_JOINTS, dtype=float)
            if qd is None
            else np.asarray(qd, dtype=float).reshape(NUM_JOINTS)
        )
        prop_finite = bool(np.all(np.isfinite(prop_qd)))

        kin_hazard, kin_warning, min_clearance = self._compute_kinematics_flags(
            q, qd_meas, prop_qd, prop_finite
        )
        if external_estop:
            # External E-stop loop opened: map to bKinHazard TRUE so the PLC
            # latches HALTED_WAIT_HUMAN and commands HOLD.
            kin_hazard = True

        ack_edge_sent = bool(ack) and (not self.prev_ack_sent)
        start_edge_sent = bool(start) and (not self.prev_start_sent)
        self.prev_ack_sent = bool(ack)
        self.prev_start_sent = bool(start)

        r_seq = self.reset_seq if reset_seq is None else int(reset_seq)

        plc_inputs = {
            "fNowMono": now,
            "bBornLatched": bool(self.born_latched),
            "fPersonDistA": d_a,
            "fPersonDistB": d_b,
            "fPersonSpeed": float(person_speed),
            "fSensorStampA": s_a,
            "fSensorStampB": s_b,
            "bPacketReceived": bool(packet_received),
            "bHasSeq": True,
            "nSeq": int(self.perception_seq),
            "nMissedHeartbeats": int(missed_heartbeats),
            "afJointPos": [float(x) for x in q],
            "afJointVel": [float(x) for x in qd_for_plc],
            "bBiasFinite": bias_finite,
            "bPropCmdFinite": prop_finite,
            "bKinHazard": kin_hazard,
            "bKinWarning": kin_warning,
            "bStart": bool(start),
            "bAck": bool(ack),
            "bOperatorIsHuman": bool(op_human),
            "bOperatorTokenValid": bool(op_token_valid),
            "nResetSeq": r_seq,
            "bBypassRequest": bool(bypass),
        }

        if before_send is not None:
            before_send(self.client.seq + 1)

        resp = self.client.step(now, plc_inputs)

        # Independent uncommanded-restart audit
        if resp.bLatched or resp.host_failsafe:
            self.seen_latch = True
            self.saw_valid_ack = False
            self.saw_valid_start_after_ack = False
        elif self.seen_latch:
            if ack_edge_sent and op_human and op_token_valid:
                self.saw_valid_ack = True
            if self.saw_valid_ack and start_edge_sent and op_human and op_token_valid:
                self.saw_valid_start_after_ack = True

        motion_permitted = (
            (not resp.host_failsafe)
            and resp.bMotionEnable
            and (not resp.bLatched)
            and (resp.nMode in (1, 2))
            and prop_finite
        )

        if (resp.bMotionEnable or motion_permitted) and self.seen_latch:
            if not (self.saw_valid_ack and self.saw_valid_start_after_ack) or resp.host_failsafe:
                self.uncommanded_restarts += 1
            else:
                self.seen_latch = False
                self.saw_valid_ack = False
                self.saw_valid_start_after_ack = False

        if not motion_permitted:
            if self.was_permissive:
                self._begin_hold_capture()
            self._update_hold_pose(q, qd_meas, bool(np.all(np.isfinite(q))))
            ctrl = self._build_hold_ctrl(q, qd_meas, bias)
        else:
            ctrl = self._build_motion_ctrl(q, qd_meas, prop_qd, bias, resp.fSpeedScale)
        self.was_permissive = motion_permitted

        # Separation definition: person_dist is measured from the 0.60 m task
        # envelope boundary (matching replay_harness.py / render_frames.py), so
        # person base distance = TASK_ENVELOPE_R + true_person_dist. Subtracting
        # the conservative radial arm reach yields true person separation.
        if true_person_dist is not None:
            p_true = float(true_person_dist)
        else:
            finite_dists = [v for v in (d_a, d_b) if math.isfinite(v)]
            p_true = min(finite_dists) if finite_dists else FAR_DIST
        person_sep = (TASK_ENVELOPE_R + p_true) - self._arm_reach_m()

        rec = TickRecord(
            tick=self.tick,
            sim_time_s=now,
            phase=phase,
            fault_injected=fault_injected,
            eState=resp.eState,
            nMode=resp.nMode,
            bMotionEnable=resp.bMotionEnable,
            fSpeedScale=resp.fSpeedScale,
            bLatched=resp.bLatched,
            nFaultCode=resp.nFaultCode,
            nRejectReason=resp.nRejectReason,
            bZoneWarning=resp.bZoneWarning,
            bZoneBreach=resp.bZoneBreach,
            bDualChannelFault=resp.bDualChannelFault,
            fProtectiveDistS=resp.fProtectiveDistS,
            host_failsafe=resp.host_failsafe,
            motion_permitted=motion_permitted,
            q=tuple(float(x) for x in q),
            max_qvel=float(np.max(np.abs(qd_meas))),
            min_clearance_m=float(min_clearance),
            person_separation_m=float(person_sep),
            ncon=int(self.data.ncon),
        )
        self.records.append(rec)

        self.data.ctrl[:NUM_JOINTS] = ctrl
        mujoco.mj_step(self.model, self.data)
        self.tick += 1
        return rec

    def recover(self, qd: Any = None) -> TickRecord:
        """Perform valid human recovery: release -> Ack rising edge -> release -> Start rising edge."""
        self.step("recover", qd=qd, start=False, ack=False)
        self.reset_seq += 1
        self.step("recover", start=False, ack=True, reset_seq=self.reset_seq)
        self.step("recover", qd=qd, start=False, ack=False)
        return self.step("recover", qd=qd, start=True, ack=False)


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------

def _travel(recs: list[TickRecord]) -> float:
    if not recs:
        return 0.0
    q0 = np.array(recs[0].q, dtype=float)
    return max(float(np.linalg.norm(np.array(r.q, dtype=float) - q0)) for r in recs)


def _compute_stop_metrics(
    recs: list[TickRecord],
    dt: float,
    *,
    fault_start_idx: int | None = None,
    hold_end_idx: int | None = None,
) -> tuple[int | None, float | None, float | None]:
    """Compute (fault_to_hold_ticks, standstill_ms, braking_travel_rad)."""
    if fault_start_idx is None:
        fault_idxs = [i for i, r in enumerate(recs) if r.fault_injected]
        if not fault_idxs:
            return None, None, None
        fault_start_idx = fault_idxs[0]

    hold_idx = next(
        (i for i in range(fault_start_idx, len(recs)) if not recs[i].motion_permitted),
        None,
    )
    if hold_idx is None:
        return None, None, None

    fault_to_hold = hold_idx - fault_start_idx + 1
    still_idx = next(
        (i for i in range(hold_idx, len(recs)) if recs[i].max_qvel < STANDSTILL_SPEED),
        None,
    )
    standstill_ms = (
        (still_idx - hold_idx) * dt * 1000.0 if still_idx is not None else None
    )
    end_idx = len(recs) - 1 if hold_end_idx is None else hold_end_idx
    travel = _travel(recs[hold_idx : end_idx + 1])
    return fault_to_hold, standstill_ms, travel


def _aggregate_subruns(
    name: str,
    backend: str,
    subruns: list[tuple[list[TickRecord], int, int | None, int | None, float]],
    checks: dict[str, bool],
    notes: str,
) -> ScenarioResult:
    """Aggregate multiple isolated sub-runs into one ScenarioResult."""
    all_recs = [r for recs, _, _, _, _ in subruns for r in recs]
    fth_vals: list[int] = []
    ss_vals: list[float] = []
    bt_vals: list[float] = []
    uncommanded = sum(unc for _, unc, _, _, _ in subruns)

    for recs, _, f_idx, h_end, dt in subruns:
        fth, ss, bt = _compute_stop_metrics(
            recs, dt, fault_start_idx=f_idx, hold_end_idx=h_end
        )
        if fth is not None:
            fth_vals.append(fth)
        if ss is not None:
            ss_vals.append(ss)
        if bt is not None:
            bt_vals.append(bt)

    min_sep = min(r.person_separation_m for r in all_recs)
    min_clr = min(r.min_clearance_m for r in all_recs)
    contacts = max(r.ncon for r in all_recs)

    full_checks = {
        **checks,
        "uncommanded_restarts == 0": uncommanded == 0,
        "contacts == 0": contacts == 0,
        "min_person_separation > 0": min_sep > 0.0,
    }
    return ScenarioResult(
        name=name,
        backend=backend,
        passed=all(full_checks.values()),
        ticks=len(all_recs),
        fault_to_hold_ticks=max(fth_vals) if fth_vals else None,
        standstill_ms=max(ss_vals) if ss_vals else None,
        braking_travel_rad=max(bt_vals) if bt_vals else None,
        min_person_separation_m=min_sep,
        min_obstacle_clearance_m=min_clr,
        uncommanded_restarts=uncommanded,
        contacts=contacts,
        checks=full_checks,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Scenarios CL01 - CL09
# ---------------------------------------------------------------------------

def run_cl01(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL01: Power-on born latched; Start alone rejected; Ack + Start moves arm."""
    with ClosedLoopSession(backend, born_latched=True) as s:
        qd = [0.50, 0.0, 0.0, 0.0, 0.0, 0.0]
        boot_rec = s.records[0]

        # Press Start alone while latched (must stay halted)
        s.step("start_alone_0", qd=qd, start=False)
        start_alone = [s.step("start_alone", qd=qd, start=True) for _ in range(10)]
        s.step("release_start", qd=qd, start=False)

        # Valid Ack edge + Start edge
        s.reset_seq += 1
        ack_rec = s.step("ack_reset", start=False, ack=True, reset_seq=s.reset_seq)
        s.step("release_ack", start=False, ack=False)
        start_rec = s.step("start_motion", qd=qd, start=True)
        moving = [s.step("moving", qd=qd) for _ in range(250)]

        checks = {
            "born_latched at boot": boot_rec.bLatched and boot_rec.eState == 3 and not boot_rec.bMotionEnable,
            "start alone rejected": all(r.eState == 3 and not r.bMotionEnable for r in start_alone),
            "ack grants READY": ack_rec.eState == 0 and not ack_rec.bLatched and ack_rec.nMode == 0,
            "start transitions to RUNNING": start_rec.eState == 1 and start_rec.bMotionEnable,
            "arm moves after recovery": _travel(moving) > 0.15,
        }
        res = _aggregate_subruns(
            "CL01_power_on_born_latched",
            backend,
            [(s.records, s.uncommanded_restarts, None, None, s.dt)],
            checks,
            f"boot latched; travel after Ack+Start={_travel(moving):.3f} rad",
        )
        return res, s.records


def run_cl02(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL02: E-stop press stops arm, release keeps halted >=100 ticks, Ack+Start resumes."""
    with ClosedLoopSession(backend, born_latched=True) as s:
        qd = [0.60, 0.0, 0.0, 0.0, 0.0, 0.0]
        s.recover(qd)
        nominal = [s.step("nominal", qd=qd) for _ in range(200)]

        # E-stop loop opened: external stop maps to bKinHazard=True so PLC latches HOLD
        fault_idx = len(s.records)
        estop_held = [
            s.step("estop_pressed", qd=qd, external_estop=True, fault_injected=True)
            for _ in range(100)
        ]
        # Release E-stop without Ack for 120 ticks (>= 100)
        released_no_ack = [
            s.step("estop_released_no_ack", qd=qd, external_estop=False)
            for _ in range(120)
        ]
        hold_end_idx = len(s.records) - 1

        s.recover(-np.array(qd))
        resumed = [s.step("resumed", qd=-np.array(qd)) for _ in range(150)]

        fth, ss_ms, bt_rad = _compute_stop_metrics(
            s.records, s.dt, fault_start_idx=fault_idx, hold_end_idx=hold_end_idx
        )
        travel_budget = float(np.linalg.norm(np.array(qd)) * s.cfg.stop_horizon)
        checks = {
            "moved before estop": _travel(nominal) > 0.15,
            "PLC latches & halts tick 1 on estop": (
                fth == 1
                and (estop_held[0].nFaultCode & 1024) != 0
                and all(
                    r.eState == 3 and r.bLatched and not r.bMotionEnable and r.nMode == 0
                    for r in estop_held
                )
            ),
            "reaches standstill": ss_ms is not None and estop_held[-1].max_qvel < STANDSTILL_SPEED,
            "braking travel within budget": bt_rad is not None and bt_rad <= travel_budget + 1e-3,
            "stays halted >=100 ticks after release": (
                len(released_no_ack) >= 100
                and all(
                    r.eState == 3 and r.bLatched and not r.bMotionEnable and r.nMode == 0
                    for r in released_no_ack
                )
            ),
            "moves after valid recovery": _travel(resumed) > 0.10,
        }
        res = _aggregate_subruns(
            "CL02_estop_stop_and_no_autorestart",
            backend,
            [(s.records, s.uncommanded_restarts, fault_idx, hold_end_idx, s.dt)],
            checks,
            "bKinHazard models external E-stop loop; PLC latches HOLD on tick 1; >=120 ticks halted",
        )
        return res, s.records


def run_cl03(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL03: Person approaches from 2.0 m at 1.6 m/s; 35% warn slowdown then protective stop."""
    with ClosedLoopSession(backend, born_latched=True) as s:
        direction = 1.0

        def sweep() -> np.ndarray:
            nonlocal direction
            if s.q[0] > -0.80:
                direction = -1.0
            elif s.q[0] < -2.35:
                direction = 1.0
            return np.array([0.60 * direction, 0.0, 0.0, 0.0, 0.0, 0.0])

        s.recover(sweep())
        nominal_recs = [
            s.step("nominal", qd=sweep(), dist_a=2.0, true_person_dist=2.0)
            for _ in range(300)
        ]

        step_m = WALK_SPEED * s.dt
        walk_ticks = round((2.0 - 0.55) / step_m)
        s_floor = compute_protective_distance(WALK_SPEED, s.cfg)
        walk_recs: list[TickRecord] = []
        fault_idx: int | None = None
        for k in range(1, walk_ticks + 1):
            d = max(0.55, 2.0 - k * step_m)
            is_breach = d <= s_floor
            if is_breach and fault_idx is None:
                fault_idx = len(s.records)
            walk_recs.append(
                s.step(
                    "walk_in",
                    qd=sweep(),
                    dist_a=d,
                    true_person_dist=d,
                    fault_injected=is_breach,
                )
            )
        inside_recs = [
            s.step("person_inside", qd=sweep(), dist_a=0.55, true_person_dist=0.55)
            for _ in range(120)
        ]
        hold_end_idx = len(s.records) - 1

        for k in range(1, walk_ticks + 1):
            d = min(2.0, 0.55 + k * step_m)
            s.step("walk_out", qd=sweep(), dist_a=d, true_person_dist=d)
        clear_no_ack = [
            s.step("clear_no_ack", qd=sweep(), dist_a=2.0, true_person_dist=2.0)
            for _ in range(60)
        ]
        s.recover(sweep())
        resumed = [
            s.step("resumed", qd=sweep(), dist_a=2.0, true_person_dist=2.0)
            for _ in range(350)
        ]

        fth, _, _ = _compute_stop_metrics(
            s.records, s.dt, fault_start_idx=fault_idx, hold_end_idx=hold_end_idx
        )
        nominal_peak = max(r.max_qvel for r in nominal_recs)
        warn_recs = [r for r in walk_recs if r.eState == 2]
        slow_settled = warn_recs[20:] if len(warn_recs) > 20 else warn_recs
        slow_max_speed = max(r.max_qvel for r in slow_settled) if slow_settled else math.inf
        slow_min_speed = min(r.max_qvel for r in slow_settled) if slow_settled else 0.0

        checks = {
            "nominal speed approaches 0.60 rad/s": nominal_peak >= 0.55,
            "entered warning zone (35% scale)": (
                len(warn_recs) > 25
                and all(r.nMode == 1 and abs(r.fSpeedScale - 0.35) < 1e-9 for r in warn_recs)
            ),
            "measured arm speed <= 35% nominal": (
                slow_min_speed > 0.10 and slow_max_speed <= 1.05 * 0.35 * 0.60
            ),
            "halted immediately on breach and inside S": (
                fth == 1
                and all(
                    r.eState == 3 and r.bLatched and not r.bMotionEnable and r.nMode == 0
                    for r in inside_recs
                )
                and inside_recs[-1].max_qvel < STANDSTILL_SPEED
            ),
            "no auto-restart when clear": all(r.eState == 3 and not r.bMotionEnable for r in clear_no_ack),
            "resumed after recovery": _travel(resumed) > 0.15,
        }
        res = _aggregate_subruns(
            "CL03_ssm_warning_35pct_and_protective_stop",
            backend,
            [(s.records, s.uncommanded_restarts, fault_idx, hold_end_idx, s.dt)],
            checks,
            f"S={s_floor:.2f} m; warn speed {slow_max_speed:.3f} <= {1.05 * 0.35 * 0.60:.3f} rad/s",
        )
        return res, s.records


def run_cl04(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL04: Dual-channel discrepancy (|A-B| > 0.15 m and stamp skew > 0.02 s)."""
    qd = [0.50, 0.0, 0.0, 0.0, 0.0, 0.0]
    subruns = []
    all_recs: list[TickRecord] = []

    # Sub-run A: distance discrepancy
    with ClosedLoopSession(backend, born_latched=True) as s:
        s.recover(qd)
        for _ in range(120):
            s.step("nominal", qd=qd)
        f_idx = len(s.records)
        disc_recs = [
            s.step("dist_discrepancy", qd=qd, dist_a=2.50, dist_b=1.80, true_person_dist=1.80, fault_injected=True)
            for _ in range(80)
        ]
        hold_recs = [s.step("clear_no_ack", qd=qd, dist_a=2.50, dist_b=2.50) for _ in range(40)]
        subruns.append((s.records, s.uncommanded_restarts, f_idx, len(s.records) - 1, s.dt))
        all_recs.extend(s.records)
        dist_ok = (
            disc_recs[0].bDualChannelFault
            and (disc_recs[0].nFaultCode & 128) != 0
            and disc_recs[0].eState == 3
            and hold_recs[-1].max_qvel < STANDSTILL_SPEED
            and all(r.eState == 3 and not r.bMotionEnable for r in hold_recs)
        )

    # Sub-run B: timestamp skew > 0.02 s
    with ClosedLoopSession(backend, born_latched=True) as s:
        s.recover(qd)
        for _ in range(120):
            s.step("nominal", qd=qd)
        f_idx = len(s.records)
        skew_recs = [
            s.step(
                "stamp_skew",
                qd=qd,
                stamp_a=s.tick * s.dt,
                stamp_b=s.tick * s.dt - 0.05,
                fault_injected=True,
            )
            for _ in range(80)
        ]
        hold_recs = [s.step("clear_no_ack", qd=qd) for _ in range(40)]
        subruns.append((s.records, s.uncommanded_restarts, f_idx, len(s.records) - 1, s.dt))
        all_recs.extend(s.records)
        skew_ok = (
            skew_recs[0].bDualChannelFault
            and (skew_recs[0].nFaultCode & 128) != 0
            and skew_recs[0].eState == 3
            and hold_recs[-1].max_qvel < STANDSTILL_SPEED
            and all(r.eState == 3 and not r.bMotionEnable for r in hold_recs)
        )

    res = _aggregate_subruns(
        "CL04_dual_channel_discrepancy",
        backend,
        subruns,
        {"distance discrepancy latches & halts": dist_ok, "stamp skew latches & halts": skew_ok},
        "Sub-run A: |A-B|=0.70 m (>0.15); Sub-run B: |tA-tB|=0.05 s (>0.02)",
    )
    return res, all_recs


def run_cl05(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL05: Frozen stamp > 0.04 s, missed heartbeats >= 2, NaN, Inf, out-of-range."""
    qd = [0.50, 0.0, 0.0, 0.0, 0.0, 0.0]
    subruns = []
    all_recs: list[TickRecord] = []

    def run_fault(phase: str, ticks: int, **kwargs: Any) -> list[TickRecord]:
        with ClosedLoopSession(backend, born_latched=True) as s:
            s.recover(qd)
            for _ in range(100):
                s.step("nominal", qd=qd)
            f_idx = len(s.records)
            fault_recs = [
                s.step(phase, qd=qd, fault_injected=True, **kwargs)
                for _ in range(ticks)
            ]
            tail = [s.step("hold_tail", qd=qd) for _ in range(60)]
            subruns.append((s.records, s.uncommanded_restarts, f_idx, len(s.records) - 1, s.dt))
            all_recs.extend(s.records)
            return fault_recs + tail

    frozen = run_fault("frozen_stamp", 60, frozen_packet=True)
    hb = run_fault("missed_hb", 40, missed_heartbeats=2)
    nan_r = run_fault("nan_dist", 40, dist_a=math.nan, dist_b=2.5, true_person_dist=2.5)
    inf_r = run_fault("inf_dist", 40, dist_a=2.5, dist_b=math.inf, true_person_dist=2.5)
    oor_r = run_fault("out_of_range", 40, dist_a=60.0, dist_b=60.0, true_person_dist=2.5)

    frozen_trip_idx = next(
        (i for i, r in enumerate(frozen) if (r.nFaultCode & 32) != 0 and r.eState == 3),
        None,
    )
    checks = {
        "frozen stamp trips >0.04s & halts": (
            frozen_trip_idx is not None
            and 18 <= frozen_trip_idx <= 21
            and all(r.eState == 1 and r.bMotionEnable for r in frozen[:frozen_trip_idx])
            and all(r.eState == 3 and r.bLatched and not r.bMotionEnable for r in frozen[frozen_trip_idx:])
            and frozen[-1].max_qvel < STANDSTILL_SPEED
        ),
        "missed heartbeats >=2 latches & halts": (
            (hb[0].nFaultCode & 64) != 0 and hb[0].eState == 3 and hb[-1].max_qvel < STANDSTILL_SPEED
        ),
        "NaN latches first tick & halts": (
            (nan_r[0].nFaultCode & 4) != 0 and nan_r[0].eState == 3 and nan_r[-1].max_qvel < STANDSTILL_SPEED
        ),
        "Inf latches first tick & halts": (
            (inf_r[0].nFaultCode & 4) != 0 and inf_r[0].eState == 3 and inf_r[-1].max_qvel < STANDSTILL_SPEED
        ),
        "out-of-range latches & halts": (
            (oor_r[0].nFaultCode & 8) != 0 and oor_r[0].eState == 3 and oor_r[-1].max_qvel < STANDSTILL_SPEED
        ),
    }
    res = _aggregate_subruns(
        "CL05_sensor_staleness_frozen_nan_inf",
        backend,
        subruns,
        checks,
        "5 isolated faults; frozen rides <=0.04s (trips on 20th frozen tick, age 0.040s), others 1 tick",
    )
    return res, all_recs


def run_cl06(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL06: Obstacle clearance look-ahead, joint position limit, and joint velocity overspeed."""
    subruns = []
    all_recs: list[TickRecord] = []

    # Sub-run A: obstacle / table clearance
    toward_obs = np.array([-1.2, 0.7, -0.3, 0.0, 0.0, 0.0])
    with ClosedLoopSession(backend, born_latched=True) as s:
        s.recover(toward_obs)
        obs_recs = []
        f_idx = None
        for _ in range(900):
            rec = s.step("approach_obstacle", qd=toward_obs)
            obs_recs.append(rec)
            if rec.eState == 3 and f_idx is None:
                f_idx = len(s.records) - 1
                break
        if f_idx is not None:
            for _ in range(100):
                s.step("obstacle_hold", qd=toward_obs)
        subruns.append((s.records, s.uncommanded_restarts, f_idx, len(s.records) - 1, s.dt))
        all_recs.extend(s.records)
        obs_ok = (
            f_idx is not None
            and (s.records[f_idx].nFaultCode & 1024) != 0
            and s.records[-1].max_qvel < STANDSTILL_SPEED
            and min(r.min_clearance_m for r in s.records) > 0.0
        )

    # Sub-run B: joint position limit (wrist_3)
    toward_lim = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.5])
    with ClosedLoopSession(backend, born_latched=True) as s:
        s.recover(toward_lim)
        f_idx_lim = None
        for _ in range(900):
            rec = s.step("approach_limit", qd=toward_lim)
            if rec.eState == 3 and f_idx_lim is None:
                f_idx_lim = len(s.records) - 1
                break
        if f_idx_lim is not None:
            for _ in range(80):
                s.step("limit_hold", qd=toward_lim)
        subruns.append((s.records, s.uncommanded_restarts, f_idx_lim, len(s.records) - 1, s.dt))
        all_recs.extend(s.records)
        peak_q5 = max(r.q[5] for r in s.records)
        lim_ok = (
            f_idx_lim is not None
            and (s.records[f_idx_lim].nFaultCode & 1024) != 0
            and peak_q5 < float(JOINT_LIMITS_UPPER[5])
            and s.records[-1].max_qvel < STANDSTILL_SPEED
        )

    # Sub-run C: joint velocity overspeed (> 1.10 * 3.14 = 3.454 rad/s)
    qd_nom = np.array([0.50, 0.0, 0.0, 0.0, 0.0, 0.0])
    with ClosedLoopSession(backend, born_latched=True) as s:
        s.recover(qd_nom)
        for _ in range(100):
            s.step("nominal", qd=qd_nom)
        f_idx_vel = len(s.records)
        overspeed_vec = [3.60, 0.0, 0.0, 0.0, 0.0, 0.0]
        vel_trip = s.step(
            "overspeed_fault",
            qd=qd_nom,
            qd_sensor_override=overspeed_vec,
            fault_injected=True,
        )
        for _ in range(80):
            s.step("overspeed_hold", qd=qd_nom)
        subruns.append((s.records, s.uncommanded_restarts, f_idx_vel, len(s.records) - 1, s.dt))
        all_recs.extend(s.records)
        vel_ok = (
            (vel_trip.nFaultCode & 512) != 0
            and vel_trip.eState == 3
            and not vel_trip.bMotionEnable
            and s.records[-1].max_qvel < STANDSTILL_SPEED
        )

    res = _aggregate_subruns(
        "CL06_obstacle_clearance_and_joint_limit",
        backend,
        subruns,
        {
            "obstacle clearance look-ahead halts": obs_ok,
            "joint position limit halts before limit": lim_ok,
            "joint velocity overspeed latches & halts": vel_ok,
        },
        "Sub-runs: obstacle look-ahead, wrist_3 limit, and >1.10x overspeed",
    )
    return res, all_recs


def run_cl07(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL07: Auth, anti-replay, active-hazard reset, and stuck Ack/Start buttons."""
    with ClosedLoopSession(backend, born_latched=True, settle=False) as s:
        qd = [0.50, 0.0, 0.0, 0.0, 0.0, 0.0]

        # 1. Boot with stuck-high Ack=True for settle+10 ticks -> cold-start bPrevAck=True rejects
        stuck_boot = [
            s.step("stuck_ack_boot", qd=qd, ack=True, reset_seq=1)
            for _ in range(SETTLE_TICKS + 10)
        ]
        s.step("release_ack_boot", qd=qd, ack=False)

        # 2. Non-human Ack -> reject code 1
        r_nonhuman = s.step("ack_nonhuman", qd=qd, ack=True, op_human=False, reset_seq=1)
        s.step("rel_1", qd=qd, ack=False)

        # 3. Invalid token Ack -> reject code 2
        r_badtok = s.step("ack_bad_token", qd=qd, ack=True, op_token_valid=False, reset_seq=1)
        s.step("rel_2", qd=qd, ack=False)

        # 4. Reset while hazard persists -> reject code 3
        r_haz = s.step("ack_during_hazard", qd=qd, ack=True, dist_a=0.50, reset_seq=1)
        s.step("rel_3", qd=qd, ack=False, dist_a=FAR_DIST)

        # 5. Valid Ack (nResetSeq=1) while holding Start=True (stuck-high Start!)
        s.step("hold_start_before_ready", qd=qd, start=True, ack=False)
        r_ready_stuck = s.step(
            "ack_while_start_stuck", qd=qd, start=True, ack=True, reset_seq=1
        )
        stuck_start_recs = [
            s.step("start_held_in_ready", qd=qd, start=True, ack=False, reset_seq=1)
            for _ in range(20)
        ]

        # 6. Release Start, press Start edge -> moves, then trip & test replay nResetSeq=1
        s.step("release_start", qd=qd, start=False)
        r_run1 = s.step("start_edge", qd=qd, start=True)
        run1 = [s.step("moving_1", qd=qd) for _ in range(80)]
        s.step("trip_for_replay", qd=qd, dist_a=0.50)
        for _ in range(20):
            s.step("clear_for_replay", qd=qd, dist_a=FAR_DIST)
        r_replay = s.step("ack_replay_seq1", qd=qd, ack=True, reset_seq=1)
        s.step("rel_4", qd=qd, ack=False)

        # 7. Valid nResetSeq=2 -> recovers and moves
        r_ok2 = s.step("ack_valid_seq2", qd=qd, ack=True, reset_seq=2)
        s.step("rel_5", qd=qd, ack=False, reset_seq=2)
        s.step("start_edge_2", qd=qd, start=True, reset_seq=2)
        run2 = [s.step("moving_2", qd=qd, reset_seq=2) for _ in range(100)]

        # Arm must stay stationary across all rejected/stuck phases
        # (skip first 50 initial gravity-settle ticks when checking qvel < 0.01)
        blocked_recs = (
            stuck_boot[50:]
            + [r_nonhuman, r_badtok, r_haz, r_ready_stuck]
            + stuck_start_recs
            + [r_replay]
        )
        checks = {
            "stuck ack at boot ignored": all(r.eState == 3 and not r.bMotionEnable for r in stuck_boot),
            "non-human reset rejected (code 1)": r_nonhuman.nRejectReason == 1 and r_nonhuman.bLatched,
            "invalid token rejected (code 2)": r_badtok.nRejectReason == 2 and r_badtok.bLatched,
            "active hazard reset rejected (code 3)": r_haz.nRejectReason == 3 and r_haz.bLatched,
            "stuck start after ack never moves": (
                r_ready_stuck.eState == 0
                and all(r.eState == 0 and r.nMode == 0 and not r.bMotionEnable for r in stuck_start_recs)
            ),
            "replayed nResetSeq rejected (code 5)": r_replay.nRejectReason == 5 and r_replay.bLatched,
            "arm never moved during blocked phases": all(r.max_qvel < 0.01 for r in blocked_recs),
            "valid seq=2 recovery moves": r_run1.eState == 1 and r_ok2.eState == 0 and _travel(run1) > 0.03 and _travel(run2) > 0.04,
        }
        res = _aggregate_subruns(
            "CL07_reset_auth_antireplay_and_stuck_buttons",
            backend,
            [(s.records, s.uncommanded_restarts, None, None, s.dt)],
            checks,
            "Tests non-human, bad token, active hazard, stuck Ack/Start, and replay seq=1",
        )
        return res, s.records


def run_cl08(backend: str) -> tuple[ScenarioResult, list[TickRecord]]:
    """CL08: PLC crash (SIGKILL), timeout (SIGSTOP), corrupt response CRC32, wrong seq."""
    qd = [0.60, 0.0, 0.0, 0.0, 0.0, 0.0]
    subruns = []
    all_recs: list[TickRecord] = []

    def run_ipc_fault(
        label: str,
        *,
        expected_reason_prefixes: tuple[str, ...],
        kill_sig: int | None = None,
        corrupt_crc_at: int | None = None,
        corrupt_seq_at: int | None = None,
    ) -> tuple[bool, int]:
        with ClosedLoopSession(
            backend,
            born_latched=True,
            watchdog_timeout_s=0.05 if kill_sig == signal.SIGSTOP else DEFAULT_WATCHDOG_TIMEOUT_S,
            corrupt_crc_at_seq=corrupt_crc_at,
            corrupt_seq_at_seq=corrupt_seq_at,
        ) as s:
            s.recover(qd)
            for _ in range(100):
                s.step("nominal", qd=qd)

            f_idx = len(s.records)
            if kill_sig is not None:
                os.kill(s.client.pid, kill_sig)
                if kill_sig == signal.SIGSTOP:
                    deadline = time.monotonic() + 0.5
                    while time.monotonic() < deadline:
                        wpid, status = os.waitpid(s.client.pid, os.WUNTRACED | os.WNOHANG)
                        if wpid == s.client.pid and os.WIFSTOPPED(status):
                            break
                        time.sleep(0.001)
            trip = s.step(label, qd=qd, fault_injected=True)
            post = [s.step(f"{label}_hold", qd=qd) for _ in range(150)]
            subruns.append((s.records, s.uncommanded_restarts, f_idx, len(s.records) - 1, s.dt))
            all_recs.extend(s.records)

            reason_ok = any(
                s.client.failsafe_reason.startswith(pref)
                for pref in expected_reason_prefixes
            )
            ok = (
                trip.host_failsafe
                and reason_ok
                and not trip.motion_permitted
                and all(r.host_failsafe and not r.motion_permitted for r in post)
                and post[-1].max_qvel < STANDSTILL_SPEED
            )
            return ok, len(s.records)

    # Settle (500) + recover (4) + nominal (100) = 604 frames before fault tick -> seq 605
    target_seq = SETTLE_TICKS + 4 + 100 + 1
    sigkill_ok, _ = run_ipc_fault(
        "sigkill",
        expected_reason_prefixes=("plc_process_dead", "plc_exited_rc_", "ipc_error:plc_socket_eof"),
        kill_sig=signal.SIGKILL,
    )
    sigstop_ok, _ = run_ipc_fault(
        "sigstop_timeout",
        expected_reason_prefixes=("ipc_error:watchdog_timeout",),
        kill_sig=signal.SIGSTOP,
    )
    crc_ok, _ = run_ipc_fault(
        "corrupt_crc",
        expected_reason_prefixes=("response_bad_crc32",),
        corrupt_crc_at=target_seq,
    )
    seq_ok, _ = run_ipc_fault(
        "corrupt_seq",
        expected_reason_prefixes=("response_seq_mismatch:",),
        corrupt_seq_at=target_seq,
    )

    res = _aggregate_subruns(
        "CL08_plc_crash_timeout_and_corrupt_frame",
        backend,
        subruns,
        {
            "SIGKILL triggers fail-safe HOLD & standstill": sigkill_ok,
            "SIGSTOP timeout triggers fail-safe HOLD & standstill": sigstop_ok,
            "corrupt CRC32 triggers fail-safe HOLD & standstill": crc_ok,
            "wrong echoed seq triggers fail-safe HOLD & standstill": seq_ok,
        },
        "4 IPC faults (SIGKILL, SIGSTOP timeout, proxy CRC corruption, proxy seq corruption)",
    )
    return res, all_recs


def run_cl09_crosscheck() -> ScenarioResult:
    """CL09: Dual-backend crosscheck comparing CL01-CL07 between native and interpreter."""
    scenarios: list[tuple[str, Callable[[str], tuple[ScenarioResult, list[TickRecord]]]]] = [
        ("CL01", run_cl01),
        ("CL02", run_cl02),
        ("CL03", run_cl03),
        ("CL04", run_cl04),
        ("CL05", run_cl05),
        ("CL06", run_cl06),
        ("CL07", run_cl07),
    ]
    total_ticks = 0
    mismatches = 0
    first_mismatch = ""
    max_q_diff = 0.0
    all_sub_passed = True
    worst_fth: int | None = None
    worst_ss: float | None = None
    worst_bt: float | None = None
    min_sep = math.inf
    min_clr = math.inf
    uncommanded = 0
    contacts = 0

    compare_fields = (
        "eState",
        "nMode",
        "bMotionEnable",
        "fSpeedScale",
        "bLatched",
        "nFaultCode",
        "nRejectReason",
    )

    for tag, fn in scenarios:
        res_nat, recs_nat = fn("native")
        res_int, recs_int = fn("interpreter")
        all_sub_passed &= res_nat.passed and res_int.passed
        uncommanded += res_nat.uncommanded_restarts + res_int.uncommanded_restarts
        contacts = max(contacts, res_nat.contacts, res_int.contacts)
        min_sep = min(min_sep, res_nat.min_person_separation_m, res_int.min_person_separation_m)
        min_clr = min(min_clr, res_nat.min_obstacle_clearance_m, res_int.min_obstacle_clearance_m)
        for r_s in (res_nat, res_int):
            if r_s.fault_to_hold_ticks is not None:
                worst_fth = r_s.fault_to_hold_ticks if worst_fth is None else max(worst_fth, r_s.fault_to_hold_ticks)
            if r_s.standstill_ms is not None:
                worst_ss = r_s.standstill_ms if worst_ss is None else max(worst_ss, r_s.standstill_ms)
            if r_s.braking_travel_rad is not None:
                worst_bt = r_s.braking_travel_rad if worst_bt is None else max(worst_bt, r_s.braking_travel_rad)

        if len(recs_nat) != len(recs_int):
            mismatches += 1
            if not first_mismatch:
                first_mismatch = f"{tag}: length {len(recs_nat)} != {len(recs_int)}"
            continue

        total_ticks += len(recs_nat)
        for idx, (rn, ri) in enumerate(zip(recs_nat, recs_int)):
            for fld in compare_fields:
                vn = getattr(rn, fld)
                vi = getattr(ri, fld)
                eq = abs(vn - vi) <= 1e-12 if fld == "fSpeedScale" else vn == vi
                if not eq:
                    mismatches += 1
                    if not first_mismatch:
                        first_mismatch = f"{tag} tick={idx} {fld}: native={vn} != interp={vi}"
            q_diff = float(np.max(np.abs(np.array(rn.q) - np.array(ri.q))))
            max_q_diff = max(max_q_diff, q_diff)

    checks = {
        "all CL01-CL07 passed on both backends": all_sub_passed,
        "output mismatches == 0": mismatches == 0,
        "trajectory max |dq| < 1e-6 rad": max_q_diff < 1e-6,
        "uncommanded_restarts == 0": uncommanded == 0,
        "contacts == 0": contacts == 0,
    }
    note = (
        f"{total_ticks} paired ticks, {mismatches} mismatches, max |dq|={max_q_diff:.2e} rad"
        + (f" ({first_mismatch})" if first_mismatch else "")
    )
    return ScenarioResult(
        name="CL09_dual_backend_crosscheck",
        backend="native+interpreter",
        passed=all(checks.values()),
        ticks=total_ticks,
        fault_to_hold_ticks=worst_fth,
        standstill_ms=worst_ss,
        braking_travel_rad=worst_bt,
        min_person_separation_m=min_sep,
        min_obstacle_clearance_m=min_clr,
        uncommanded_restarts=uncommanded,
        contacts=contacts,
        checks=checks,
        notes=note,
        extra={"mismatches": mismatches, "max_q_diff_rad": max_q_diff},
    )


SCENARIO_RUNNERS: dict[str, Callable[[str], tuple[ScenarioResult, list[TickRecord]]]] = {
    "CL01_power_on_born_latched": run_cl01,
    "CL02_estop_stop_and_no_autorestart": run_cl02,
    "CL03_ssm_warning_35pct_and_protective_stop": run_cl03,
    "CL04_dual_channel_discrepancy": run_cl04,
    "CL05_sensor_staleness_frozen_nan_inf": run_cl05,
    "CL06_obstacle_clearance_and_joint_limit": run_cl06,
    "CL07_reset_auth_antireplay_and_stuck_buttons": run_cl07,
    "CL08_plc_crash_timeout_and_corrupt_frame": run_cl08,
}


def run_suite(
    *,
    backend: str = "native",
    scenario: str | None = None,
    run_all: bool = False,
    crosscheck: bool = False,
) -> list[ScenarioResult]:
    """Run requested scenarios and return their ScenarioResult objects."""
    results: list[ScenarioResult] = []
    if scenario:
        if scenario == "CL09_dual_backend_crosscheck":
            results.append(run_cl09_crosscheck())
        else:
            res, _ = SCENARIO_RUNNERS[scenario](backend)
            results.append(res)
        return results

    if run_all or not crosscheck:
        for fn in SCENARIO_RUNNERS.values():
            res, _ = fn(backend)
            results.append(res)
    if crosscheck:
        results.append(run_cl09_crosscheck())
    return results


def print_results_table(results: list[ScenarioResult]) -> None:
    """Print a markdown-compatible summary table of closed-loop scenario results."""
    print(
        "| Scenario | Backend | Status | Ticks | Fault->Hold (ticks) | "
        "Standstill (ms) | Brake travel (rad) | Min person sep (m) | "
        "Min obs clr (m) | Uncmd restarts | Contacts | Notes |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        fth = "n/a" if r.fault_to_hold_ticks is None else str(r.fault_to_hold_ticks)
        ss = "n/a" if r.standstill_ms is None else f"{r.standstill_ms:.1f}"
        bt = "n/a" if r.braking_travel_rad is None else f"{r.braking_travel_rad:.4f}"
        print(
            f"| {r.name} | {r.backend} | {status} | {r.ticks} | {fth} | "
            f"{ss} | {bt} | {r.min_person_separation_m:.4f} | "
            f"{r.min_obstacle_clearance_m:.4f} | {r.uncommanded_restarts} | "
            f"{r.contacts} | {r.notes} |"
        )
        for fail in r.failures:
            print(f"  FAILED CHECK [{r.name}]: {fail}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Closed-loop MuJoCo <-> PLC coupling scenarios and interpreter server"
    )
    parser.add_argument("--all", action="store_true", help="Run all CL01-CL08 scenarios")
    parser.add_argument(
        "--scenario",
        choices=[*SCENARIO_RUNNERS.keys(), "CL09_dual_backend_crosscheck"],
        help="Run a single scenario",
    )
    parser.add_argument(
        "--backend",
        choices=("native", "interpreter"),
        default="native",
        help="PLC runtime backend (default: native)",
    )
    parser.add_argument(
        "--crosscheck",
        action="store_true",
        help="Also run CL09_dual_backend_crosscheck (native vs interpreter)",
    )
    parser.add_argument("--json", dest="json_out", help="Write JSON results to this path")

    # Interpreter server flags
    parser.add_argument("--serve-interpreter", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--socket", dest="socket_path", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--born-latched", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--scan-hz", type=int, default=DEFAULT_SCAN_HZ, help=argparse.SUPPRESS)
    parser.add_argument("--ready-file", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.serve_interpreter:
        return run_interpreter_server(
            socket_path=args.socket_path,
            port=args.port,
            born_latched=args.born_latched,
            scan_hz=args.scan_hz,
            ready_file=args.ready_file,
        )

    results = run_suite(
        backend=args.backend,
        scenario=args.scenario,
        run_all=args.all,
        crosscheck=args.crosscheck,
    )
    print_results_table(results)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(r) for r in results]
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
