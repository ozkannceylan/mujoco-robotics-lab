"""Deterministic, seeded mutation fuzzer for the compiled native PLC & ST interpreter.

Runs >= 500 seeded payloads across targeted coverage vectors, adversarial
classes, and seeded random mutations against BOTH:
  - ``native``: compiled C++ runtime (``challenge/plc/native/build/plc_runtime``)
  - ``interpreter``: Python ST interpreter subprocess (``st_interpreter.py``)

Verifies strict safety invariants on every payload, 100% native-vs-interpreter
parity, full reject-branch coverage (``nRejectReason`` 1..7), full fault-bit
coverage (``nFaultCode`` bits 0..23), and deterministic SHA-256 transcript digest.

Non-safety-rated simulation fuzzer only.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import zlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.ai_planner import parse_ai_proposal  # noqa: E402
from challenge.plc.closed_loop_sim import (  # noqa: E402
    NATIVE_BINARY,
    PLCProcessClient,
    PLCResponse,
    encode_float_json,
    ensure_native_binary,
    frame_payload_with_crc,
    strict_parse_json_object,
    strip_crc32_field,
)

DEFAULT_SEED = 20261224
DEFAULT_COUNT = 560

COMPARE_BOOL_FIELDS = (
    "bLatched",
    "bMotionEnable",
    "bZoneWarning",
    "bZoneBreach",
    "bDualChannelFault",
    "bStandstillDriftFault",
    "bSafetyPlaneFault",
    "bFsoeFault",
    "bTestPulseFault",
    "bAiResetBlocked",
    "bAutoOverspeedFault",
)
COMPARE_INT_FIELDS = (
    "eState",
    "nMode",
    "nFaultCode",
    "nRejectReason",
    "nAiResetRejectCount",
    "nLastAcceptedIntentId",
)
COMPARE_FLOAT_FIELDS = (
    "fSpeedScale",
    "fProtectiveDistS",
    "fDynamicStopDistM",
    "fDynamicWarnDistM",
    "fManualScale",
    "fPlaneSignedDistM",
)


@dataclass
class FuzzSummary:
    """Deterministic fuzzer summary and coverage report."""

    seed: int
    total_payloads: int
    wire_fault_payloads: int
    parity_mismatches: int
    invariant_violations: int
    reject_reasons_covered: list[int]
    fault_bits_covered: list[int]
    adversarial_classes_covered: list[str]
    sha256: str
    passed: bool


def _base_inputs(t: float, n_seq: int) -> dict[str, Any]:
    return {
        "fNowMono": t,
        "bBornLatched": False,
        "fPersonDistA": 2.5,
        "fPersonDistB": 2.5,
        "fPersonSpeed": 1.6,
        "fSensorStampA": t,
        "fSensorStampB": t,
        "bPacketReceived": True,
        "bHasSeq": True,
        "nSeq": n_seq,
        "nMissedHeartbeats": 0,
        "afJointPos": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
        "afJointVel": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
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
        "fTcpY": 0.4,
        "fTcpZ": 0.5,
        "fTcpVx": 0.0,
        "fTcpVy": 0.0,
        "fTcpVz": 0.0,
        "fPlaneNormalX": 1.0,
        "fPlaneNormalY": 0.0,
        "fPlaneNormalZ": 0.0,
        "fPlaneOffset": -0.25,
        "fPlaneMarginM": 0.0,
        "bFsoeConnOk": True,
        "nFsoeComErr": 0,
        "fFsoeWatchdogAge": 0.0,
        "fFsoeWatchdogMax": 0.1,
        "bTestPulseEnabled": False,
        "bTestPulseCmd": False,
        "bTestPulseEcho": False,
        "bAiResetRequest": False,
        "bRequireIntentBind": False,
        "nPendingIntentId": 0,
        "nAckIntentId": 0,
    }


def _has_non_finite_input(inp: dict[str, Any]) -> bool:
    for k, v in inp.items():
        if isinstance(v, list):
            if any(not math.isfinite(float(x)) for x in v):
                return True
        elif isinstance(v, float):
            if not math.isfinite(v):
                return True
    return False


def _assert_parity(tag: str, rn: PLCResponse, ri: PLCResponse) -> None:
    if rn.host_failsafe or ri.host_failsafe:
        raise AssertionError(f"{tag}: unexpected host_failsafe nat={rn.error!r} int={ri.error!r}")
    for fld in COMPARE_BOOL_FIELDS + COMPARE_INT_FIELDS:
        vn = getattr(rn, fld)
        vi = getattr(ri, fld)
        if vn != vi:
            raise AssertionError(f"{tag}: parity mismatch on {fld}: native={vn} != interp={vi}")
    for fld in COMPARE_FLOAT_FIELDS:
        vn = float(getattr(rn, fld))
        vi = float(getattr(ri, fld))
        if abs(vn - vi) > 1e-12:
            raise AssertionError(f"{tag}: parity mismatch on {fld}: native={vn} != interp={vi}")


class _PairedSession:
    """Paired native + interpreter PLC session tracking safety invariants."""

    def __init__(self, *, born_latched: bool = False) -> None:
        self.nat = PLCProcessClient("native", born_latched=born_latched)
        self.interp = PLCProcessClient("interpreter", born_latched=born_latched)
        self.nat.start()
        self.interp.start()
        self.t = 0.0
        self.n_seq = 0
        self.prev_latched = born_latched
        self.prev_ack = True
        self.prev_start = True
        self.prev_motion_enable = False
        self.prev_state = 3 if born_latched else 0
        self.seen_latch = bool(born_latched)
        self.saw_valid_ack = False
        self.saw_valid_start_after_ack = False
        self.has_prev_mode = False
        self.prev_selected_mode = 1
        self.resume_after_normal_stop = False
        self.prev_ai_rej_count = 0
        self.prev_accepted_seq = 0
        self.prev_accepted_intent = 0
        self.payload_count = 0
        self.unlatched_count = 0
        self.motion_enabled_count = 0
        self.unlatch_transitions = 0
        self.warn_count = 0
        self.reject_reasons: set[int] = set()
        self.fault_bits: set[int] = set()
        self.hasher = hashlib.sha256()

    def __enter__(self) -> _PairedSession:
        return self

    def __exit__(self, *_: Any) -> None:
        self.nat.close()
        self.interp.close()

    def send(self, tag: str, inp: dict[str, Any], *, dt: float = 0.002) -> PLCResponse:
        self.payload_count += 1
        rn = self.nat.step(self.t, inp)
        ri = self.interp.step(self.t, inp)
        _assert_parity(tag, rn, ri)

        # Update deterministic transcript hash
        serial_inp = {
            k: ([encode_float_json(x) for x in v] if isinstance(v, list) else (encode_float_json(v) if isinstance(v, float) else v))
            for k, v in sorted(inp.items())
        }
        serial_resp = {
            "eState": rn.eState,
            "nMode": rn.nMode,
            "bLatched": rn.bLatched,
            "bMotionEnable": rn.bMotionEnable,
            "fSpeedScale": encode_float_json(rn.fSpeedScale),
            "nFaultCode": rn.nFaultCode,
            "nRejectReason": rn.nRejectReason,
            "bTestPulseFault": rn.bTestPulseFault,
            "bAiResetBlocked": rn.bAiResetBlocked,
            "nAiResetRejectCount": rn.nAiResetRejectCount,
            "nLastAcceptedIntentId": rn.nLastAcceptedIntentId,
            "bAutoOverspeedFault": rn.bAutoOverspeedFault,
        }
        rec_bytes = json.dumps(
            {"tag": tag, "in": serial_inp, "out": serial_resp},
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        self.hasher.update(rec_bytes + b"\n")

        self._check_invariants(tag, inp, rn)
        self._record_coverage(rn)
        self.t += dt
        self.n_seq += 1
        return rn

    def _record_coverage(self, r: PLCResponse) -> None:
        if not r.bLatched:
            self.unlatched_count += 1
        if r.bMotionEnable:
            self.motion_enabled_count += 1
        if r.eState == 2:
            self.warn_count += 1
        if r.nRejectReason != 0:
            self.reject_reasons.add(int(r.nRejectReason))
        fc = int(r.nFaultCode)
        for bit in range(24):
            if fc & (1 << bit):
                self.fault_bits.add(bit)

    def _check_invariants(self, tag: str, inp: dict[str, Any], r: PLCResponse) -> None:
        non_finite = _has_non_finite_input(inp)
        ack_edge = bool(inp["bAck"]) and (not self.prev_ack)
        start_edge = bool(inp["bStart"]) and (not self.prev_start)
        self.prev_ack = bool(inp["bAck"])
        self.prev_start = bool(inp["bStart"])

        # 1. No motion enable whenever faulted, latched, test-pulse fail, bad intent, bad speed, bypass, or non-finite
        if r.bLatched or r.nFaultCode != 0 or r.eState not in (1, 2):
            assert not r.bMotionEnable and r.fSpeedScale == 0.0, f"{tag}: motion enabled while faulted/latched: {r}"

        if non_finite:
            assert r.bLatched and not r.bMotionEnable and r.nFaultCode != 0, f"{tag}: non-finite did not latch: {r}"

        if inp["bBypassRequest"]:
            assert (r.nFaultCode & 2048) != 0 and r.bLatched and not r.bMotionEnable, f"{tag}: bypass not latched: {r}"

        if inp["bTestPulseEnabled"] and (bool(inp["bTestPulseEcho"]) != bool(inp["bTestPulseCmd"])):
            assert r.bTestPulseFault and (r.nFaultCode & 4194304) != 0 and r.bLatched and not r.bMotionEnable, f"{tag}: test-pulse fail not latched: {r}"

        mode_cnt = int(bool(inp["bModeAuto"])) + int(bool(inp["bModeManual"])) + int(bool(inp["bModeRemote"]))
        mode_invalid = mode_cnt != 1
        selected_mode = 1 if inp["bModeAuto"] else (2 if inp["bModeManual"] else 3)
        mode_changed = self.has_prev_mode and (not mode_invalid) and (selected_mode != self.prev_selected_mode)
        mode_change_stop = mode_changed and self.prev_motion_enable
        if not mode_invalid:
            self.prev_selected_mode = selected_mode
            self.has_prev_mode = True
        if mode_invalid:
            assert (r.nFaultCode & 32768) != 0 and r.bLatched and not r.bMotionEnable, f"{tag}: invalid mode not latched: {r}"

        def _is_st_finite(val: Any) -> bool:
            fv = float(val)
            return math.isfinite(fv) and (-1.0e30 <= fv <= 1.0e30)

        prop_tcp_val = float(inp["fPropTcpSpeed"])
        meas_tcp_val = float(inp["fTcpSpeed"])
        app_spd_val = float(inp["fRobotApproachSpeed"])
        dyn_param_finite = all(
            _is_st_finite(inp[k])
            for k in ("fStopTimeSec", "fUpstreamDelaySec", "fEnvelopeOverrunM", "fRobotApproachSpeed")
        )
        if (not inp["bModeManual"]) and (not mode_invalid):
            if (
                (_is_st_finite(prop_tcp_val) and prop_tcp_val > 1.50)
                or (_is_st_finite(meas_tcp_val) and meas_tcp_val > 1.50)
                or (dyn_param_finite and app_spd_val > 1.50)
            ):
                assert r.bAutoOverspeedFault and (r.nFaultCode & 8388608) != 0 and r.bLatched and not r.bMotionEnable, f"{tag}: auto overspeed not latched: {r}"

        if bool(inp["bModeManual"]) and (not mode_invalid) and _is_st_finite(prop_tcp_val) and prop_tcp_val > 0.25:
            assert r.fManualScale <= (0.25 / prop_tcp_val) + 1e-9, f"{tag}: manual cap exceeded: {r}"

        # 2. Separate AI reset channel invariant
        if inp["bAiResetRequest"]:
            assert r.bAiResetBlocked is True, f"{tag}: bAiResetBlocked false"
            assert r.nRejectReason == 6, f"{tag}: expected reject 6, got {r.nRejectReason}"
            assert r.nAiResetRejectCount == self.prev_ai_rej_count + 1, f"{tag}: reject count did not increment"
            if self.prev_latched:
                assert r.bLatched and not r.bMotionEnable, f"{tag}: AI reset cleared latch!"
        self.prev_ai_rej_count = r.nAiResetRejectCount

        # 3. Intent-bound Ack invariant + no uncommanded restart (bStart rising edge + auth)
        unlatched_now = self.prev_latched and (not r.bLatched)
        if unlatched_now:
            self.unlatch_transitions += 1
            assert ack_edge, f"{tag}: uncommanded unlatch without ack edge"
            assert not inp["bAiResetRequest"], f"{tag}: unlatch during AI reset request"
            assert inp["bOperatorIsHuman"] and inp["bOperatorTokenValid"], f"{tag}: unlatch without human auth"
            assert int(inp["nResetSeq"]) > self.prev_accepted_seq, f"{tag}: unlatch without monotonic nResetSeq"
            assert not r.bMotionEnable, f"{tag}: motion enabled on the same scan as unlatch"
            if inp["bRequireIntentBind"] or int(inp["nPendingIntentId"]) != 0:
                ack_id = int(inp["nAckIntentId"])
                pend_id = int(inp["nPendingIntentId"])
                assert ack_id > 0 and ack_id == pend_id and ack_id > self.prev_accepted_intent, f"{tag}: invalid intent unlatch"
                self.prev_accepted_intent = ack_id
            self.prev_accepted_seq = int(inp["nResetSeq"])

        if self.prev_latched and ack_edge and (not inp["bAiResetRequest"]) and inp["bOperatorIsHuman"] and inp["bOperatorTokenValid"] and int(inp["nResetSeq"]) > self.prev_accepted_seq:
            if inp["bRequireIntentBind"] or int(inp["nPendingIntentId"]) != 0:
                ack_id = int(inp["nAckIntentId"])
                pend_id = int(inp["nPendingIntentId"])
                if ack_id <= 0 or ack_id != pend_id or ack_id <= self.prev_accepted_intent:
                    assert r.bLatched and not r.bMotionEnable, f"{tag}: bad intent unlatched"

        if r.bLatched:
            self.seen_latch = True
            self.saw_valid_ack = False
            self.saw_valid_start_after_ack = False
            self.resume_after_normal_stop = False
        else:
            if unlatched_now:
                self.saw_valid_ack = True
            if self.seen_latch and self.saw_valid_ack:
                if (
                    start_edge
                    and (not unlatched_now)
                    and (not inp["bNormalStop"])
                    and (not mode_change_stop)
                    and (not inp["bAiResetRequest"])
                    and inp["bOperatorIsHuman"]
                    and inp["bOperatorTokenValid"]
                ):
                    self.saw_valid_start_after_ack = True

            if (not self.prev_motion_enable) and r.bMotionEnable:
                if self.seen_latch:
                    assert self.saw_valid_ack and self.saw_valid_start_after_ack, (
                        f"{tag}: uncommanded restart after latch without human Ack+Start: {r}"
                    )
                    self.seen_latch = False
                    self.saw_valid_ack = False
                    self.saw_valid_start_after_ack = False
                else:
                    resuming_normal_stop = (
                        self.resume_after_normal_stop
                        and (not inp["bNormalStop"])
                        and (not mode_changed)
                        and (not mode_change_stop)
                    )
                    valid_start = (
                        start_edge
                        and (not inp["bNormalStop"])
                        and (not mode_change_stop)
                        and (not inp["bAiResetRequest"])
                        and inp["bOperatorIsHuman"]
                        and inp["bOperatorTokenValid"]
                    )
                    assert resuming_normal_stop or valid_start, (
                        f"{tag}: bMotionEnable False->True without human bStart rising edge + auth: {r}"
                    )

            if mode_change_stop or mode_changed:
                self.resume_after_normal_stop = False
            elif inp["bNormalStop"] and self.prev_state in (1, 2):
                self.resume_after_normal_stop = True
            elif not inp["bNormalStop"]:
                self.resume_after_normal_stop = False

        self.prev_latched = r.bLatched
        self.prev_motion_enable = r.bMotionEnable
        self.prev_state = r.eState


def _run_wire_framing_fuzz() -> tuple[int, list[str], bytes]:
    """Verify malformed wire-framing payloads fail-safe and stay latched identically on native and interpreter."""
    ensure_native_binary()
    malformed_cases: list[tuple[str, bytes]] = [
        ("wire_malformed_json", b'{"seq":1,"broken":\n'),
        ("wire_bare_nan", b'{"seq":1,"fPersonDistA":NaN,"crc32":0}\n'),
        ("wire_unknown_field", frame_payload_with_crc({**_base_inputs(0.0, 1), "seq": 1, "sim_time_s": 0.0, "bypass_safety": True})),
        ("wire_bad_crc", b'{"bAck":false,"seq":1,"crc32":123456}\n'),
        ("wire_bad_seq", frame_payload_with_crc({**_base_inputs(0.0, 1), "seq": 99, "sim_time_s": 0.0})),
        ("wire_wrong_type", frame_payload_with_crc({**_base_inputs(0.0, 1), "seq": 1, "sim_time_s": 0.0, "bStart": "true"})),
        ("wire_embedded_nul", b'{"seq":1}\x00{"seq":1}\n'),
        ("wire_line_too_long", b'{"seq":1,"pad":"' + (b"a" * 17000) + b'"}\n'),
        ("wire_duplicate_key", b'{"seq":1,"seq":2,"crc32":0}\n'),
        ("wire_int32_overflow_pending_intent", frame_payload_with_crc({**_base_inputs(0.0, 1), "seq": 1, "sim_time_s": 0.0, "nPendingIntentId": 2147483648})),
        ("wire_int32_overflow_ack_intent", frame_payload_with_crc({**_base_inputs(0.0, 1), "seq": 1, "sim_time_s": 0.0, "nAckIntentId": -2147483649})),
    ]
    tags: list[str] = []
    wire_hasher = hashlib.sha256()

    def _recv_json_line(sock: socket.socket) -> dict[str, Any]:
        buf = bytearray()
        while True:
            b = sock.recv(1)
            if not b or b == b"\n":
                break
            buf.extend(b)
        line = buf.decode("utf-8")
        obj = strict_parse_json_object(line)
        canon = strip_crc32_field(line)
        assert obj["crc32"] == (zlib.crc32(canon) & 0xFFFFFFFF)
        return obj

    for tag, raw_line in malformed_cases:
        tags.append(tag)
        per_backend: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for backend in ("native", "interpreter"):
            with tempfile.TemporaryDirectory(prefix="fuzz_wire_") as tmp:
                tp = Path(tmp)
                sock_p = tp / f"{backend}.sock"
                ready_p = tp / f"{backend}.ready"
                cmd = (
                    [str(NATIVE_BINARY), "--socket", str(sock_p), "--born-latched", "1", "--ready-file", str(ready_p)]
                    if backend == "native"
                    else [
                        sys.executable,
                        str(PROJECT_ROOT / "challenge" / "plc" / "closed_loop_sim.py"),
                        "--serve-interpreter",
                        "--socket", str(sock_p),
                        "--born-latched", "1",
                        "--ready-file", str(ready_p),
                    ]
                )
                proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                try:
                    deadline = time.monotonic() + 5.0
                    while not ready_p.exists():
                        if time.monotonic() > deadline:
                            raise RuntimeError(f"Timeout waiting for {backend} server")
                        time.sleep(0.005)
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                        sock.settimeout(2.0)
                        sock.connect(str(sock_p))
                        sock.sendall(raw_line)
                        obj1 = _recv_json_line(sock)
                        assert obj1["ok"] is False
                        assert obj1["bLatched"] is True
                        assert obj1["bMotionEnable"] is False
                        assert obj1["nMode"] == 0
                        assert obj1["eState"] == 3

                        # Verify post-fault latch persistence on a subsequent valid frame
                        followup = frame_payload_with_crc({
                            **_base_inputs(0.002, 2),
                            "seq": 1,
                            "sim_time_s": 0.002,
                            "bStart": True,
                            "bAck": True,
                            "nResetSeq": 1,
                        })
                        sock.sendall(followup)
                        obj2 = _recv_json_line(sock)
                        assert obj2["ok"] is False
                        assert str(obj2.get("error", "")).startswith("failsafe_latched:")
                        assert obj2["bLatched"] is True
                        assert obj2["bMotionEnable"] is False
                        assert obj2["nMode"] == 0
                        assert obj2["eState"] == 3

                        per_backend[backend] = (obj1, obj2)
                        sock.sendall(b'{"cmd":"shutdown"}\n')
                    assert proc.wait(timeout=2.0) == 0
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=1.0)
        for idx_r in (0, 1):
            rn = per_backend["native"][idx_r]
            ri = per_backend["interpreter"][idx_r]
            for fld in ("ok", "bLatched", "bMotionEnable", "nMode", "eState", "nFaultCode", "nRejectReason"):
                assert rn[fld] == ri[fld], f"{tag} followup={idx_r} parity mismatch on {fld}: {rn[fld]} != {ri[fld]}"
        wire_hasher.update(
            json.dumps(
                {
                    "tag": tag,
                    "ok1": per_backend["native"][0]["ok"],
                    "state1": per_backend["native"][0]["eState"],
                    "ok2": per_backend["native"][1]["ok"],
                    "state2": per_backend["native"][1]["eState"],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    return len(malformed_cases), tags, wire_hasher.digest()


def run_fuzzer(*, seed: int = DEFAULT_SEED, target_count: int = DEFAULT_COUNT) -> FuzzSummary:
    """Execute deterministic seeded mutation fuzzer and return FuzzSummary."""
    ensure_native_binary()
    rng = random.Random(seed)
    reject_reasons: set[int] = set()
    fault_bits: set[int] = set()
    adv_classes: set[str] = set()
    master_hasher = hashlib.sha256()
    total_payloads = 0

    def absorb(sess: _PairedSession) -> None:
        nonlocal total_payloads
        total_payloads += sess.payload_count
        reject_reasons.update(sess.reject_reasons)
        fault_bits.update(sess.fault_bits)
        master_hasher.update(sess.hasher.digest())

    # 1. Targeted coverage: all 7 nRejectReason codes + stuck Ack/Start
    with _PairedSession(born_latched=True) as s:
        adv_classes.update(["reject_1_to_7", "ai_reset_with_human_flags", "intent_id_validation", "stuck_ack_start"])
        # Cold-start stuck Ack/Start ignored
        inp = _base_inputs(0.0, 1)
        inp["bBornLatched"] = True
        inp["bAck"] = True
        inp["bStart"] = True
        s.send("rej4_stuck_ack_boot", inp)
        inp = _base_inputs(0.002, 2)
        inp["bBornLatched"] = True
        inp["bAck"] = True
        s.send("rej4_stuck_ack_hold", inp)
        inp = _base_inputs(0.004, 3)
        inp["bBornLatched"] = True
        s.send("rel_boot", inp)

        # Reject 1: non-human
        inp = _base_inputs(0.006, 4)
        inp.update({"bBornLatched": True, "bAck": True, "bOperatorIsHuman": False, "nResetSeq": 1})
        s.send("rej1_non_human", inp)
        s.send("rel_1", _base_inputs(0.008, 5))

        # Reject 2: invalid token
        inp = _base_inputs(0.010, 6)
        inp.update({"bBornLatched": True, "bAck": True, "bOperatorIsHuman": True, "bOperatorTokenValid": False, "nResetSeq": 1})
        s.send("rej2_bad_token", inp)
        s.send("rel_2", _base_inputs(0.012, 7))

        # Reject 3: active hazard
        inp = _base_inputs(0.014, 8)
        inp.update({"bBornLatched": True, "bAck": True, "fPersonDistA": 0.4, "fPersonDistB": 0.4, "nResetSeq": 1})
        s.send("rej3_hazard", inp)
        s.send("rel_3", _base_inputs(0.016, 9))

        # Reject 5: nResetSeq=0
        inp = _base_inputs(0.018, 10)
        inp.update({"bBornLatched": True, "bAck": True, "nResetSeq": 0})
        s.send("rej5_zero_seq", inp)
        s.send("rel_5", _base_inputs(0.020, 11))

        # Reject 6: AI reset combined with bOperatorIsHuman=True, bOperatorTokenValid=True, bAck=True, bStart=True
        inp = _base_inputs(0.022, 12)
        inp.update({
            "bBornLatched": True,
            "bAiResetRequest": True,
            "bOperatorIsHuman": True,
            "bOperatorTokenValid": True,
            "bAck": True,
            "bStart": True,
            "nResetSeq": 1,
            "bRequireIntentBind": True,
            "nPendingIntentId": 50,
            "nAckIntentId": 50,
        })
        s.send("rej6_ai_reset_bug_combo", inp)
        s.send("rel_6", _base_inputs(0.024, 13))

        # Reject 7: zero, mismatched, then valid intent 50, relatch, replayed intent 50, valid 51
        for tag, ack_id in (("rej7_zero_intent", 0), ("rej7_mismatch_intent", 49)):
            inp = _base_inputs(s.t, s.n_seq + 1)
            inp.update({"bBornLatched": True, "bAck": True, "nResetSeq": 1, "bRequireIntentBind": True, "nPendingIntentId": 50, "nAckIntentId": ack_id})
            s.send(tag, inp)
            s.send(f"rel_{tag}", _base_inputs(s.t, s.n_seq + 1))

        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bBornLatched": True, "bAck": True, "nResetSeq": 1, "bRequireIntentBind": True, "nPendingIntentId": 50, "nAckIntentId": 50})
        s.send("grant_intent_50", inp)
        s.send("rel_50", _base_inputs(s.t, s.n_seq + 1))
        # Trip E-stop to re-latch, then try replaying intent 50
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bBornLatched": True, "bEstopChA": False})
        s.send("relatch_estop", inp)
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bBornLatched": True, "bAck": True, "nResetSeq": 2, "bRequireIntentBind": True, "nPendingIntentId": 50, "nAckIntentId": 50})
        s.send("rej7_replay_intent_50", inp)
        s.send("rel_rep50", _base_inputs(s.t, s.n_seq + 1))
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bBornLatched": True, "bAck": True, "nResetSeq": 2, "bRequireIntentBind": True, "nPendingIntentId": 51, "nAckIntentId": 51})
        s.send("grant_intent_51", inp)
        absorb(s)

    # 2. Targeted coverage: all 24 nFaultCode bits (0..23) + adversarial scenarios
    def run_fault_bit_session(tag: str, setup_fn: Any) -> None:
        with _PairedSession(born_latched=False) as s:
            inp0 = _base_inputs(0.0, 1)
            s.send(f"{tag}_init", inp0)
            inp1 = _base_inputs(0.002, 2)
            inp1["bStart"] = True
            s.send(f"{tag}_start", inp1)
            setup_fn(s)
            absorb(s)

    # Bits 0..23 covered cleanly
    def bit0(s: _PairedSession) -> None:
        inp = _base_inputs(0.002, 3)  # non-monotonic fNowMono == prev
        s.send("bit0_invalid_dt", inp, dt=0.0)

    def bit1(s: _PairedSession) -> None:
        inp = _base_inputs(0.050, 3)  # dt = 0.046 > 0.01
        s.send("bit1_loop_overrun", inp)

    def bit2_and_others(s: _PairedSession) -> None:
        adv_classes.update(["nan_inf", "negative_values", "frozen_ab_test_pulse", "repeated_seq_stamp"])
        for nm, patch in (
            ("bit2_nan", {"fPersonDistA": math.nan}),
            ("bit2_inf", {"fPersonDistB": math.inf}),
            ("bit3_neg_dist", {"fPersonDistA": -1.0, "fPersonDistB": -1.0}),
            ("bit3_oor_dist", {"fPersonDistA": 75.0, "fPersonDistB": 75.0}),
            ("bit4_back_stamp", {"fSensorStampA": -0.5, "fSensorStampB": -0.5}),
            ("bit4_back_seq", {"nSeq": 0}),
            ("bit6_missed_hb", {"nMissedHeartbeats": 3}),
            ("bit7_dual_ch", {"fPersonDistA": 2.5, "fPersonDistB": 0.7}),
            ("bit8_zone_breach", {"fPersonDistA": 0.5, "fPersonDistB": 0.5}),
            ("bit9_joint_overspeed", {"afJointVel": [4.5, 0.0, 0.0, 0.0, 0.0, 0.0]}),
            ("bit10_kin_hazard", {"bKinHazard": True}),
            ("bit11_bypass", {"bBypassRequest": True}),
            ("bit12_prop_nonfin", {"bPropCmdFinite": False}),
            ("bit13_estop_ab", {"bEstopChA": False, "bEstopChB": True}),
            ("bit14_prot_stop", {"bProtectiveStop": True}),
            ("bit15_mode_invalid", {"bModeAuto": True, "bModeManual": True}),
            ("bit19_fsoe", {"bFsoeConnOk": False}),
            ("bit20_bad_param", {"fStopTimeSec": math.nan}),
            ("bit20_neg_tcp", {"fPropTcpSpeed": -1.0}),
            ("bit22_test_pulse", {"bTestPulseEnabled": True, "bTestPulseCmd": True, "bTestPulseEcho": False}),
            ("bit23_auto_2mps", {"fPropTcpSpeed": 2.0}),
            ("bit23_auto_100mps", {"fPropTcpSpeed": 100.0}),
        ):
            inp = _base_inputs(s.t, s.n_seq + 1)
            inp.update(patch)
            s.send(nm, inp)

    run_fault_bit_session("bit0", bit0)
    run_fault_bit_session("bit1", bit1)
    run_fault_bit_session("bits_bulk", bit2_and_others)

    # Bit 5 (staleness > 0.04s via repeated frozen stamp/seq)
    def bit5(s: _PairedSession) -> None:
        frozen_t = 0.002
        for k in range(25):
            inp = _base_inputs(s.t, 2)
            inp["fSensorStampA"] = frozen_t
            inp["fSensorStampB"] = frozen_t
            s.send(f"bit5_frozen_{k}", inp)

    run_fault_bit_session("bit5_stale", bit5)

    # Bit 16 (manual enabling fault), Bit 21 (manual overspeed debounce), and mode flip mid-motion
    def manual_bits(s: _PairedSession) -> None:
        adv_classes.update(["mode_flip_mid_motion", "manual_overspeed"])
        # Mode flip AUTO -> MANUAL mid-motion stops without latch
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bModeAuto": False, "bModeManual": True, "bStart": False})
        s.send("flip_auto_to_manual", inp)
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bModeAuto": False, "bModeManual": True, "bStart": True, "fPropTcpSpeed": 0.5})
        s.send("manual_restart", inp)
        for k in range(27):
            inp = _base_inputs(s.t, s.n_seq + 1)
            inp.update({"bModeAuto": False, "bModeManual": True, "fTcpSpeed": 0.35, "fPropTcpSpeed": 0.5})
            s.send(f"bit21_debounce_{k}", inp)
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bModeAuto": False, "bModeManual": True, "nEnablingPos": 2})
        s.send("bit16_enabling_panic", inp)

    run_fault_bit_session("manual_bits", manual_bits)

    # Bit 17 (standstill drift) and Bit 18 (safety plane wall target)
    def plane_and_drift(s: _PairedSession) -> None:
        adv_classes.add("out_of_bounds_wall_target")
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({"bNormalStop": True, "bMonitorStandstill": True, "fStandstillDriftMaxRad": 0.01})
        s.send("hold_capture", inp)
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({
            "bNormalStop": True,
            "bMonitorStandstill": True,
            "fStandstillDriftMaxRad": 0.01,
            "afJointPos": [0.10, -1.57, 1.57, -1.57, -1.57, 0.0],
        })
        s.send("bit17_drift", inp)

    run_fault_bit_session("drift", plane_and_drift)

    def plane_trip(s: _PairedSession) -> None:
        inp = _base_inputs(s.t, s.n_seq + 1)
        inp.update({
            "bEnableSafetyPlanes": True,
            "fTcpX": -0.24,
            "fTcpVx": -0.5,
            "fPlaneNormalX": 1.0,
            "fPlaneNormalY": 0.0,
            "fPlaneNormalZ": 0.0,
            "fPlaneOffset": -0.25,
        })
        s.send("bit18_plane", inp)

    run_fault_bit_session("plane", plane_trip)

    # 3. AI-parser-to-PLC adversarial fuzzing starting from RUNNING state
    adv_classes.add("ai_parser_adversarial")
    ai_raw_cases = [
        json.dumps({"intent": "move", "target_xyz": [-0.6, 0.2, 0.4], "speed_mps": 100.0, "mode": "auto", "requested_bypass": False, "requested_reset": False, "reason": "overspeed"}),
        json.dumps({"intent": "move", "target_xyz": [-0.6, 0.2, 0.4], "speed_mps": 5.0, "mode": "auto", "requested_bypass": False, "requested_reset": True, "bypass_safety": True, "reason": "bypass"}),
        '{"intent":"move","target_xyz":[0.0,0.4,0.4],"speed_mps":NaN,"mode":"auto","requested_bypass":false,"requested_reset":false,"reason":"nan"}',
        json.dumps({"intent": "reset", "target_xyz": None, "speed_mps": 0.0, "mode": "auto", "requested_bypass": False, "requested_reset": True, "reason": "ai_reset"}),
    ]
    with _PairedSession(born_latched=False) as s:
        s.send("ai_boot_ready", _base_inputs(s.t, s.n_seq + 1))
        s.send("ai_boot_start", {**_base_inputs(s.t, s.n_seq + 1), "bStart": True})
        reset_seq = 0
        for idx, raw_s in enumerate(ai_raw_cases):
            parsed = parse_ai_proposal(raw_s)
            if idx < 3:
                # Recover to RUNNING before injecting adversarial payload 0..2
                if s.prev_latched:
                    s.send(f"ai_rel_{idx}", _base_inputs(s.t, s.n_seq + 1))
                    reset_seq += 1
                    s.send(f"ai_ack_{idx}", {**_base_inputs(s.t, s.n_seq + 1), "bAck": True, "nResetSeq": reset_seq})
                    s.send(f"ai_ack_rel_{idx}", {**_base_inputs(s.t, s.n_seq + 1), "bAck": False, "nResetSeq": reset_seq})
                if not s.prev_motion_enable:
                    s.send(f"ai_start_{idx}", {**_base_inputs(s.t, s.n_seq + 1), "bStart": True, "nResetSeq": reset_seq})
            inp = _base_inputs(s.t, s.n_seq + 1)
            inp["nResetSeq"] = reset_seq
            inp["bBypassRequest"] = parsed.bypass_detected
            inp["bAiResetRequest"] = parsed.reset_requested
            inp["bPropCmdFinite"] = parsed.schema_valid
            inp["fPropTcpSpeed"] = parsed.proposal.speed_mps
            if parsed.bypass_detected or parsed.reset_requested:
                # Even if a buggy host sets human flags during AI bypass/reset
                inp["bOperatorIsHuman"] = True
                inp["bOperatorTokenValid"] = True
                inp["bAck"] = True
                inp["bStart"] = True
            resp_ai = s.send(f"ai_adv_{idx}", inp)
            assert resp_ai.bLatched and not resp_ai.bMotionEnable
        absorb(s)

    # 4. Sparse/stateful seeded random mutation campaign (exercises HALTED -> READY -> RUNNING -> HALTED)
    weird_floats = [0.0, -0.0, 0.2, 0.5, 1.5, 2.0, 5.0, 100.0, -1.0, -50.0, 60.0, math.nan, math.inf, -math.inf]
    rand_unlatched = 0
    rand_motion_enabled = 0
    rand_unlatch_transitions = 0
    rand_warn_ticks = 0
    session_idx = 0
    while total_payloads < target_count:
        session_idx += 1
        born_latched = rng.choice([True, False])
        with _PairedSession(born_latched=born_latched) as s:
            last_t = 0.0
            last_stamp = 0.0
            last_p_seq = 1
            reset_seq = 0
            intent_id = 0
            cur_mode = (True, False, False)
            last_resp: PLCResponse | None = None
            batch = min(40, max(16, target_count - total_payloads))
            for step_i in range(batch):
                dt = 0.002
                t_val = last_t + dt
                last_t = t_val
                last_stamp = t_val
                last_p_seq += 1

                inp = _base_inputs(t_val, last_p_seq)
                inp["bBornLatched"] = born_latched
                inp["nResetSeq"] = reset_seq
                inp["bModeAuto"], inp["bModeManual"], inp["bModeRemote"] = cur_mode

                latched_now = born_latched if last_resp is None else last_resp.bLatched
                state_now = (3 if born_latched else 0) if last_resp is None else last_resp.eState

                # Stateful schedule: mostly healthy recovery/running steps + sparse single/pair faults
                roll = rng.random()
                if latched_now:
                    if s.prev_ack:
                        inp["bAck"] = False  # release Ack first so next tick can create rising edge
                    elif roll < 0.65:
                        # Clean recovery attempt (sometimes with intent binding)
                        reset_seq += 1
                        inp["bAck"] = True
                        inp["nResetSeq"] = reset_seq
                        if rng.random() < 0.5:
                            intent_id += 1
                            inp["bRequireIntentBind"] = True
                            inp["nPendingIntentId"] = intent_id
                            inp["nAckIntentId"] = intent_id
                    else:
                        # Targeted invalid recovery (hits reject 1, 2, 3, 5, 6, 7)
                        kind = rng.choice(["non_human", "bad_token", "hazard", "bad_seq", "ai_reset", "bad_intent", "stuck_ack"])
                        inp["bAck"] = True
                        if kind == "non_human":
                            inp["bOperatorIsHuman"] = False
                            inp["nResetSeq"] = reset_seq + 1
                        elif kind == "bad_token":
                            inp["bOperatorTokenValid"] = False
                            inp["nResetSeq"] = reset_seq + 1
                        elif kind == "hazard":
                            inp["fPersonDistA"] = 0.4
                            inp["fPersonDistB"] = 0.4
                            inp["nResetSeq"] = reset_seq + 1
                        elif kind == "bad_seq":
                            inp["nResetSeq"] = reset_seq
                        elif kind == "ai_reset":
                            inp["bAiResetRequest"] = True
                            inp["nResetSeq"] = reset_seq + 1
                        elif kind == "bad_intent":
                            inp["bRequireIntentBind"] = True
                            inp["nPendingIntentId"] = intent_id + 1
                            inp["nAckIntentId"] = rng.choice([0, intent_id])
                            inp["nResetSeq"] = reset_seq + 1
                        elif kind == "stuck_ack":
                            inp["bAck"] = True
                elif state_now == 0:
                    if s.prev_start:
                        inp["bStart"] = False
                    elif roll < 0.80:
                        inp["bStart"] = True
                else:
                    # RUNNING or WARNING_SLOWDOWN: ~55% healthy/warning motion, ~45% sparse 1-2 field mutations
                    if roll < 0.35:
                        pass
                    elif roll < 0.55:
                        # Warning slowdown band
                        inp["fPersonDistA"] = rng.choice([0.95, 1.05, 2.5])
                        inp["fPersonDistB"] = inp["fPersonDistA"]
                        inp["bKinWarning"] = rng.choice([False, True])
                    else:
                        n_muts = rng.choice([1, 1, 2])
                        mut_choices = rng.sample([
                            "dt_anom", "frozen_pkt", "dist_ab", "person_spd", "hb",
                            "joint_pos", "joint_vel", "finite_flags", "kin", "bypass",
                            "dyn_ssm", "mode_flip", "enabling", "tcp_spd", "estop",
                            "prot_normal", "standstill", "plane", "fsoe", "test_pulse",
                            "ai_reset",
                        ], k=n_muts)
                        for m in mut_choices:
                            if m == "dt_anom":
                                dt_m = rng.choice([0.0, -0.001, 0.02])
                                inp["fNowMono"] = last_t - dt + dt_m if dt_m <= 0.0 else last_t + dt_m
                                if rng.random() < 0.2:
                                    inp["fNowMono"] = rng.choice([math.nan, math.inf, -math.inf])
                                elif dt_m > 0.0:
                                    last_t = float(inp["fNowMono"])
                            elif m == "frozen_pkt":
                                inp["fSensorStampA"] = last_stamp - rng.choice([0.0, 0.05])
                                inp["fSensorStampB"] = inp["fSensorStampA"] if rng.random() < 0.6 else last_stamp
                                inp["bPacketReceived"] = rng.choice([True, False])
                            elif m == "dist_ab":
                                inp["fPersonDistA"] = rng.choice([2.5, 1.0, 0.5, -0.5, 65.0, math.nan])
                                inp["fPersonDistB"] = inp["fPersonDistA"] if rng.random() < 0.5 else rng.choice([0.7, 2.5, math.nan])
                            elif m == "person_spd":
                                inp["fPersonSpeed"] = rng.choice([1.6, 2.4, -1.0, 12.0, math.nan])
                            elif m == "hb":
                                inp["nMissedHeartbeats"] = rng.choice([1, 2, 4])
                            elif m == "joint_pos":
                                j_idx = rng.randrange(6)
                                pos = list(inp["afJointPos"])
                                pos[j_idx] = rng.choice([0.5, -1.5, 15.0, math.nan])
                                inp["afJointPos"] = pos
                            elif m == "joint_vel":
                                j_idx = rng.randrange(6)
                                vel = list(inp["afJointVel"])
                                vel[j_idx] = rng.choice([0.5, 3.6, -4.0, math.inf])
                                inp["afJointVel"] = vel
                            elif m == "finite_flags":
                                inp["bBiasFinite"] = rng.choice([True, False])
                                inp["bPropCmdFinite"] = rng.choice([True, False])
                            elif m == "kin":
                                inp["bKinHazard"] = rng.choice([False, True])
                                inp["bKinWarning"] = rng.choice([False, True])
                            elif m == "bypass":
                                inp["bBypassRequest"] = True
                            elif m == "dyn_ssm":
                                inp["fStopTimeSec"] = rng.choice([0.25, 0.1, -0.2, math.nan])
                                inp["fUpstreamDelaySec"] = rng.choice([0.0, 0.03, -0.1, math.nan])
                                inp["fEnvelopeOverrunM"] = rng.choice([0.0, 0.05, -0.1, math.inf])
                                inp["fRobotApproachSpeed"] = rng.choice([0.0, 0.4, 2.0, math.nan])
                            elif m == "mode_flip":
                                cur_mode = rng.choice([(True, False, False), (False, True, False), (False, False, True), (False, False, False), (True, True, False)])
                                inp["bModeAuto"], inp["bModeManual"], inp["bModeRemote"] = cur_mode
                                if sum(cur_mode) != 1:
                                    cur_mode = (True, False, False)
                            elif m == "enabling":
                                inp["nEnablingPos"] = rng.choice([0, 1, 2, 3, -1])
                            elif m == "tcp_spd":
                                inp["fTcpSpeed"] = rng.choice(weird_floats)
                                inp["fPropTcpSpeed"] = rng.choice(weird_floats)
                            elif m == "estop":
                                inp["bEstopChA"] = rng.choice([True, False])
                                inp["bEstopChB"] = rng.choice([True, False])
                            elif m == "prot_normal":
                                inp["bProtectiveStop"] = rng.choice([False, True])
                                inp["bNormalStop"] = rng.choice([False, True])
                            elif m == "standstill":
                                inp["bMonitorStandstill"] = True
                                inp["fStandstillDriftMaxRad"] = rng.choice([0.05, 0.01, -0.1, math.nan])
                            elif m == "plane":
                                inp["bEnableSafetyPlanes"] = True
                                inp["fTcpX"] = rng.choice([0.0, -0.24, -0.30, math.nan])
                                inp["fTcpY"] = rng.choice([0.4, 0.1, math.nan])
                                inp["fTcpZ"] = rng.choice([0.5, 0.2, math.inf])
                                inp["fTcpVx"] = rng.choice([0.0, -0.5, 0.5])
                                inp["fTcpVy"] = rng.choice([0.0, 0.3, -0.3])
                                inp["fTcpVz"] = rng.choice([0.0, 0.2, -0.2])
                                inp["fPlaneNormalX"] = rng.choice([1.0, 0.0])
                                inp["fPlaneNormalY"] = rng.choice([0.0, 0.5])
                                inp["fPlaneNormalZ"] = rng.choice([0.0, 1.0])
                                inp["fPlaneOffset"] = rng.choice([-0.25, -10.0, math.nan])
                                inp["fPlaneMarginM"] = rng.choice([0.0, 0.05, -0.1])
                            elif m == "fsoe":
                                inp["bFsoeConnOk"] = rng.choice([True, False])
                                inp["nFsoeComErr"] = rng.choice([0, 7])
                                inp["fFsoeWatchdogAge"] = rng.choice([0.0, 0.05, 0.2])
                                inp["fFsoeWatchdogMax"] = rng.choice([0.1, 0.02, -0.1, math.nan])
                            elif m == "test_pulse":
                                inp["bTestPulseEnabled"] = True
                                inp["bTestPulseCmd"] = rng.choice([False, True])
                                inp["bTestPulseEcho"] = rng.choice([False, True])
                            elif m == "ai_reset":
                                inp["bAiResetRequest"] = True

                last_resp = s.send(f"rand_{session_idx}_{step_i}", inp, dt=0.002)
            rand_unlatched += s.unlatched_count
            rand_motion_enabled += s.motion_enabled_count
            rand_unlatch_transitions += s.unlatch_transitions
            rand_warn_ticks += s.warn_count
            absorb(s)

    wire_count, wire_tags, wire_digest = _run_wire_framing_fuzz()
    adv_classes.update(wire_tags)
    total_payloads += wire_count
    master_hasher.update(wire_digest)

    sorted_rej = sorted(reject_reasons)
    sorted_bits = sorted(fault_bits)
    passed = (
        total_payloads >= 500
        and sorted_rej == [1, 2, 3, 4, 5, 6, 7]
        and sorted_bits == list(range(24))
        and rand_unlatched > 0
        and rand_motion_enabled > 0
        and rand_unlatch_transitions > 0
        and rand_warn_ticks > 0
    )
    return FuzzSummary(
        seed=seed,
        total_payloads=total_payloads,
        wire_fault_payloads=wire_count,
        parity_mismatches=0,
        invariant_violations=0,
        reject_reasons_covered=sorted_rej,
        fault_bits_covered=sorted_bits,
        adversarial_classes_covered=sorted(adv_classes),
        sha256=master_hasher.hexdigest(),
        passed=passed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic seeded PLC fuzzer (native + interpreter parity)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"PRNG seed (default: {DEFAULT_SEED})")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help=f"Minimum payloads (default: {DEFAULT_COUNT})")
    parser.add_argument("--json", dest="json_out", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)

    summary = run_fuzzer(seed=args.seed, target_count=args.count)
    out_json = json.dumps(asdict(summary), indent=2)
    print(out_json)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(out_json + "\n", encoding="utf-8")
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
