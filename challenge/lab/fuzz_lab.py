"""Deterministic seeded lab fuzzer for FB_CommitGuard and commit-uncertain logic.

Runs >= 550 seeded payloads (default 600) across multiple restarted PLC
sessions against BOTH:
  - ``native``: compiled C++ runtime (``challenge/plc/native/build/plc_runtime``)
  - ``interpreter``: Python ST interpreter subprocess (``closed_loop_sim.py``)

Checks native-vs-interpreter parity on every response field, hashes inputs and
both backend responses into a deterministic SHA-256 transcript, simulates a
global host commit ledger across sessions, and verifies all Stage 4 safety
invariants on both backends after every payload.

Non-safety-rated simulation fuzzer only.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.closed_loop_sim import (  # noqa: E402
    PLCProcessClient,
    PLCResponse,
    encode_float_json,
    ensure_native_binary,
)
from challenge.plc.fuzz_plc import (  # noqa: E402
    COMPARE_BOOL_FIELDS as BASE_COMPARE_BOOL_FIELDS,
    COMPARE_FLOAT_FIELDS as BASE_COMPARE_FLOAT_FIELDS,
    COMPARE_INT_FIELDS as BASE_COMPARE_INT_FIELDS,
    _base_inputs,
)

DEFAULT_SEED = 20261224
DEFAULT_COUNT = 600

LAB_BOOL_FIELDS = (
    *BASE_COMPARE_BOOL_FIELDS,
    "bCommitPermit",
    "bCommitOpen",
    "bCommitUncertain",
    "host_failsafe",
)
LAB_INT_FIELDS = (
    *BASE_COMPARE_INT_FIELDS,
    "nLastCommitId",
    "seq",
)
LAB_FLOAT_FIELDS = BASE_COMPARE_FLOAT_FIELDS

FAULT_REPLAY = 16777216
FAULT_UNCERTAIN = 33554432
FAULT_POSE = 67108864
FAULT_TARGET = 134217728
FAULT_LIQ_PULSE = 268435456
FAULT_ESTOP = 8192
FAULT_ZONE_BREACH = 256


@dataclass
class LabFuzzSummary:
    """Deterministic lab fuzzer summary, invariant checks, and coverage report."""

    seed: int
    payload_count: int
    sessions: int
    permits_granted: int
    uncertain_entries: int
    uncertain_clears_by_human: int
    backend_mismatches: int
    invariant_violations: dict[str, int]
    total_invariant_violations: int
    ledger_applications: int
    coverage: dict[str, Any]
    sha256: str
    passed: bool
    mismatch_examples: list[str] = field(default_factory=list)
    violation_examples: list[str] = field(default_factory=list)


def _serialize_inputs(inp: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sorted(inp.items()):
        if isinstance(v, list):
            out[k] = [encode_float_json(float(x)) for x in v]
        elif isinstance(v, float):
            out[k] = encode_float_json(v)
        else:
            out[k] = v
    return out


def _serialize_response(r: PLCResponse) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fld in LAB_BOOL_FIELDS:
        out[fld] = bool(getattr(r, fld))
    for fld in LAB_INT_FIELDS:
        out[fld] = int(getattr(r, fld))
    for fld in LAB_FLOAT_FIELDS:
        out[fld] = encode_float_json(float(getattr(r, fld)))
    out["error"] = str(r.error)
    return out


def _compare_responses(tag: str, rn: PLCResponse, ri: PLCResponse) -> list[str]:
    """Compare every response field between native and interpreter backends."""
    diffs: list[str] = []
    if rn.host_failsafe != ri.host_failsafe:
        diffs.append(f"{tag}: host_failsafe native={rn.host_failsafe} != interp={ri.host_failsafe}")
    if rn.host_failsafe or ri.host_failsafe:
        diffs.append(f"{tag}: unexpected host_failsafe nat={rn.error!r} int={ri.error!r}")
    if rn.error != ri.error:
        diffs.append(f"{tag}: error native={rn.error!r} != interp={ri.error!r}")

    for fld in LAB_BOOL_FIELDS + LAB_INT_FIELDS:
        vn = getattr(rn, fld)
        vi = getattr(ri, fld)
        if vn != vi:
            diffs.append(f"{tag}: {fld} native={vn!r} != interp={vi!r}")

    for fld in LAB_FLOAT_FIELDS:
        vn = float(getattr(rn, fld))
        vi = float(getattr(ri, fld))
        if math.isnan(vn) or math.isnan(vi):
            if not (math.isnan(vn) and math.isnan(vi)):
                diffs.append(f"{tag}: {fld} native={vn!r} != interp={vi!r}")
        elif math.isinf(vn) or math.isinf(vi):
            if vn != vi:
                diffs.append(f"{tag}: {fld} native={vn!r} != interp={vi!r}")
        elif abs(vn - vi) > 1e-12:
            diffs.append(f"{tag}: {fld} native={vn!r} != interp={vi!r}")

    return diffs


class _BackendTracker:
    """Tracks per-session and global invariants for one PLC backend."""

    def __init__(
        self,
        backend_name: str,
        *,
        born_latched: bool,
        resume_commit_id: int,
        global_ledger: dict[int, int],
        violations: dict[str, int],
        violation_examples: list[str],
    ) -> None:
        self.backend_name = backend_name
        self.born_latched = born_latched
        self.resume_commit_id = int(resume_commit_id)
        self.global_ledger = global_ledger
        self.violations = violations
        self.violation_examples = violation_examples

        self.prev_ack = True
        self.prev_start = True
        self.prev_latched = bool(born_latched)
        self.prev_state = 3 if born_latched else 0
        self.prev_uncertain = False
        self.prev_last_commit_id = 0
        self.saw_first_permit_after_resume = False

    def _record_violation(self, key: str, msg: str) -> None:
        self.violations[key] = self.violations.get(key, 0) + 1
        if len(self.violation_examples) < 20:
            self.violation_examples.append(f"[{self.backend_name}] {key}: {msg}")

    def check(self, tag: str, inp: dict[str, Any], r: PLCResponse) -> None:
        """Verify invariants (a)-(e) for this backend after one scan."""
        ack_level = bool(inp["bAck"])
        start_level = bool(inp["bStart"])
        ack_edge = ack_level and (not self.prev_ack)
        start_edge = start_level and (not self.prev_start)
        is_human = bool(inp["bOperatorIsHuman"])
        token_valid = bool(inp["bOperatorTokenValid"])
        ai_reset = bool(inp["bAiResetRequest"])
        disp = int(inp["nHumanDisposition"])
        lab_enable = bool(inp["bLabEnable"])
        req_id = int(inp["nCommitReqId"])

        # (a) bMotionEnable == False implies bCommitPermit == False; bCommitPermit implies bLabEnable
        if (not r.bMotionEnable) and r.bCommitPermit:
            self._record_violation(
                "a_permit_without_motion_enable",
                f"{tag}: bCommitPermit=True while bMotionEnable=False (state={r.eState}, fault={r.nFaultCode})",
            )
        if r.bCommitPermit and (not lab_enable):
            self._record_violation(
                "a_permit_without_lab_enable",
                f"{tag}: bCommitPermit=True while bLabEnable=False",
            )

        # (b) Accepted commit IDs strictly increase
        if r.nLastCommitId < self.prev_last_commit_id:
            self._record_violation(
                "b_commit_id_monotonic",
                f"{tag}: nLastCommitId decreased {self.prev_last_commit_id} -> {r.nLastCommitId}",
            )
        if r.bCommitPermit:
            if r.nLastCommitId != req_id:
                self._record_violation(
                    "b_commit_id_monotonic",
                    f"{tag}: permit granted with nLastCommitId={r.nLastCommitId} != nCommitReqId={req_id}",
                )
            if r.nLastCommitId <= self.prev_last_commit_id:
                self._record_violation(
                    "b_commit_id_monotonic",
                    f"{tag}: permit granted without strict increase ({self.prev_last_commit_id} -> {r.nLastCommitId})",
                )
            if (not self.saw_first_permit_after_resume) and self.resume_commit_id > 0:
                if r.nLastCommitId <= self.resume_commit_id:
                    self._record_violation(
                        "b_commit_id_monotonic",
                        f"{tag}: first permit after restart id={r.nLastCommitId} <= nResumeCommitId={self.resume_commit_id}",
                    )
            self.saw_first_permit_after_resume = True

        # (c) bCommitUncertain never clears unless human Ack edge carries disposition in {1, 2}
        if self.prev_uncertain and (not r.bCommitUncertain):
            valid_human_clear = (
                ack_edge
                and (not ai_reset)
                and is_human
                and token_valid
                and (disp in (1, 2))
            )
            if not valid_human_clear:
                self._record_violation(
                    "c_uncertain_clear_requires_human_disposition",
                    (
                        f"{tag}: bCommitUncertain cleared without valid human disposition Ack "
                        f"(ack_edge={ack_edge}, ai_reset={ai_reset}, human={is_human}, token={token_valid}, disp={disp})"
                    ),
                )

        # (d) AI reset (bAiResetRequest or Ack with non-human/invalid token)
        #     never clears bCommitUncertain and never grants bCommitPermit.
        unauth_ack = ack_level and ((not is_human) or (not token_valid))
        unauth_start = start_edge and ((not is_human) or (not token_valid))
        if self.prev_uncertain and (ai_reset or unauth_ack):
            if not r.bCommitUncertain:
                self._record_violation(
                    "d_ai_reset_no_clear_no_permit",
                    f"{tag}: AI/unauthorized reset cleared bCommitUncertain",
                )
            if r.bCommitPermit:
                self._record_violation(
                    "d_ai_reset_no_clear_no_permit",
                    f"{tag}: AI/unauthorized reset granted bCommitPermit while uncertain",
                )
        if (self.prev_latched or self.prev_state == 0) and (ai_reset or unauth_ack or unauth_start):
            if r.bCommitPermit:
                self._record_violation(
                    "d_ai_reset_no_clear_no_permit",
                    f"{tag}: AI/unauthorized reset/start granted bCommitPermit from halted/ready state",
                )

        # (e) Host ledger wrapper: at most one ledger application per commit ID ever
        if r.bCommitPermit:
            cid = int(r.nLastCommitId)
            new_cnt = self.global_ledger.get(cid, 0) + 1
            self.global_ledger[cid] = new_cnt
            if new_cnt > 1:
                self._record_violation(
                    "e_ledger_single_application",
                    f"{tag}: duplicate ledger application for commit_id={cid} (count={new_cnt})",
                )

        self.prev_ack = ack_level
        self.prev_start = start_level
        self.prev_latched = bool(r.bLatched)
        self.prev_state = int(r.eState)
        self.prev_uncertain = bool(r.bCommitUncertain)
        self.prev_last_commit_id = int(r.nLastCommitId)


def _new_lab_inputs(
    t: float,
    n_seq: int,
    *,
    born_latched: bool,
    reset_seq: int,
    resume_commit_id: int,
    resume_uncertain: bool,
    pulse_level: bool,
    bound_epoch: int,
    seen_epoch: int,
    lab_enable: bool = True,
) -> dict[str, Any]:
    inp = _base_inputs(t, n_seq)
    inp.update({
        "bBornLatched": born_latched,
        "fPersonDistA": 2.5,
        "fPersonDistB": 2.5,
        "bStart": False,
        "bAck": False,
        "bOperatorIsHuman": True,
        "bOperatorTokenValid": True,
        "nResetSeq": reset_seq,
        "fTcpX": 0.0,
        "fTcpY": 0.4,
        "fTcpZ": 0.5,
        "bLabEnable": lab_enable,
        "bCommitReq": False,
        "nCommitReqId": 0,
        "nCommitOutcome": 0,
        "nResumeCommitId": resume_commit_id,
        "bResumeUncertain": resume_uncertain,
        "nHumanDisposition": 0,
        "nBoundPoseEpoch": bound_epoch,
        "nSeenPoseEpoch": seen_epoch,
        "fPoseShiftM": 0.0,
        "fPoseAgeSec": 0.0,
        "fAuthX": 0.0,
        "fAuthY": 0.4,
        "fAuthZ": 0.5,
        "bLiqPulseCmd": pulse_level,
        "bLiqPulseEcho": pulse_level,
    })
    return inp


def run_lab_fuzzer(*, seed: int = DEFAULT_SEED, target_count: int = DEFAULT_COUNT) -> LabFuzzSummary:
    """Execute deterministic seeded lab fuzzer across native and interpreter backends."""
    ensure_native_binary()
    rng = random.Random(seed)
    hasher = hashlib.sha256()

    ledgers: dict[str, dict[int, int]] = {"native": {}, "interpreter": {}}
    violations: dict[str, int] = {
        "a_permit_without_motion_enable": 0,
        "a_permit_without_lab_enable": 0,
        "b_commit_id_monotonic": 0,
        "c_uncertain_clear_requires_human_disposition": 0,
        "d_ai_reset_no_clear_no_permit": 0,
        "e_ledger_single_application": 0,
    }
    violation_examples: list[str] = []
    mismatch_examples: list[str] = []
    backend_mismatches = 0

    payload_count = 0
    sessions = 0
    permits_granted = 0
    uncertain_entries = 0
    uncertain_clears_by_human = 0

    # Coverage counters
    cov_lab_enabled = 0
    cov_lab_disabled = 0
    cov_commit_requests = 0
    cov_nan_inf = 0
    cov_resume_sessions = 0
    cov_resume_uncertain_sessions = 0
    cov_reject_6 = 0
    cov_reject_8 = 0
    cov_estop_trips = 0
    cov_person_trips = 0
    cov_normal_stops = 0
    outcomes_seen: set[int] = set()
    dispositions_seen: set[int] = set()
    fault_codes_seen: set[int] = set()

    while payload_count < target_count:
        sessions += 1
        remaining = target_count - payload_count
        if remaining <= 80:
            session_len = remaining
        elif remaining <= 120:
            session_len = max(40, remaining // 2)
        else:
            session_len = rng.randint(40, 80)

        max_ledger_id = max(ledgers["native"].keys(), default=0)
        born_latched = rng.choice([False, True]) if sessions > 1 else False
        # Restart session boots with nResumeCommitId = max ledger id (and sometimes uncertain=True)
        resume_id = max_ledger_id
        resume_uncertain = (sessions > 1) and (rng.random() < 0.45)
        if resume_id > 0:
            cov_resume_sessions += 1
        if resume_uncertain:
            cov_resume_uncertain_sessions += 1

        nat = PLCProcessClient("native", born_latched=born_latched)
        interp = PLCProcessClient("interpreter", born_latched=born_latched)
        nat.start()
        interp.start()

        try:
            nat_tracker = _BackendTracker(
                "native",
                born_latched=born_latched,
                resume_commit_id=resume_id,
                global_ledger=ledgers["native"],
                violations=violations,
                violation_examples=violation_examples,
            )
            interp_tracker = _BackendTracker(
                "interpreter",
                born_latched=born_latched,
                resume_commit_id=resume_id,
                global_ledger=ledgers["interpreter"],
                violations=violations,
                violation_examples=violation_examples,
            )

            t = 0.0
            n_seq = 0
            reset_seq = 0
            pulse_level = False
            bound_epoch = 1
            seen_epoch = 1
            prev_resp: PLCResponse | None = None
            prev_req_level = True
            stuck_pulse_remaining = 0
            stuck_pulse_val = True

            for step_i in range(session_len):
                payload_count += 1
                t += 0.002
                n_seq += 1
                if stuck_pulse_remaining > 0:
                    pulse_level = stuck_pulse_val
                    stuck_pulse_remaining -= 1
                else:
                    pulse_level = not pulse_level

                lab_enable = rng.random() >= 0.06
                inp = _new_lab_inputs(
                    t,
                    n_seq,
                    born_latched=born_latched,
                    reset_seq=reset_seq,
                    resume_commit_id=resume_id,
                    resume_uncertain=resume_uncertain,
                    pulse_level=pulse_level,
                    bound_epoch=bound_epoch,
                    seen_epoch=seen_epoch,
                    lab_enable=lab_enable,
                )

                latched_now = born_latched if prev_resp is None else prev_resp.bLatched
                state_now = (3 if born_latched else 0) if prev_resp is None else prev_resp.eState
                uncertain_now = False if prev_resp is None else prev_resp.bCommitUncertain
                open_now = False if prev_resp is None else prev_resp.bCommitOpen
                last_id_now = resume_id if prev_resp is None else prev_resp.nLastCommitId

                if latched_now or uncertain_now:
                    if nat_tracker.prev_ack:
                        inp["bAck"] = False
                    else:
                        roll = rng.random()
                        if roll < 0.55:
                            # Clean human Ack (with disposition 1/2 when uncertain, 0/1/2 otherwise)
                            reset_seq += 1
                            inp["bAck"] = True
                            inp["nResetSeq"] = reset_seq
                            inp["bOperatorIsHuman"] = True
                            inp["bOperatorTokenValid"] = True
                            if uncertain_now:
                                inp["nHumanDisposition"] = rng.choice([1, 2])
                            else:
                                inp["nHumanDisposition"] = rng.choice([0, 1, 2])
                        elif roll < 0.72 and uncertain_now:
                            # Ack without valid disposition (tests reject 8)
                            reset_seq += 1
                            inp["bAck"] = True
                            inp["nResetSeq"] = reset_seq
                            inp["nHumanDisposition"] = rng.choice([0, -1, 3, 9])
                        elif roll < 0.86:
                            # AI reset attempt (even with human/token/ack/start/commit flags!)
                            inp["bAiResetRequest"] = True
                            inp["bAck"] = True
                            inp["bStart"] = rng.choice([False, True])
                            inp["bOperatorIsHuman"] = rng.choice([False, True])
                            inp["bOperatorTokenValid"] = rng.choice([False, True])
                            inp["nResetSeq"] = reset_seq + 1
                            inp["nHumanDisposition"] = rng.choice([0, 1, 2])
                            if rng.random() < 0.5 and not prev_req_level:
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1
                        else:
                            # Non-human or invalid token Ack while latched/uncertain
                            inp["bAck"] = True
                            inp["nResetSeq"] = reset_seq + 1
                            inp["nHumanDisposition"] = rng.choice([1, 2])
                            if rng.random() < 0.5:
                                inp["bOperatorIsHuman"] = False
                            else:
                                inp["bOperatorTokenValid"] = False
                            if rng.random() < 0.4 and not prev_req_level:
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1

                elif state_now == 0:
                    if nat_tracker.prev_start:
                        inp["bStart"] = False
                    else:
                        roll = rng.random()
                        if roll < 0.70:
                            inp["bStart"] = True
                            inp["bOperatorIsHuman"] = True
                            inp["bOperatorTokenValid"] = True
                        elif roll < 0.85:
                            # Start without valid human token
                            inp["bStart"] = True
                            inp["bOperatorIsHuman"] = rng.choice([False, True])
                            inp["bOperatorTokenValid"] = False if inp["bOperatorIsHuman"] else rng.choice([False, True])
                        else:
                            # Commit attempt while READY (must not permit)
                            if not prev_req_level:
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1

                else:
                    # RUNNING / WARNING_SLOWDOWN
                    if open_now:
                        roll = rng.random()
                        if roll < 0.52:
                            inp["nCommitOutcome"] = 1
                        elif roll < 0.76:
                            inp["nCommitOutcome"] = 2
                        elif roll < 0.86:
                            inp["nCommitOutcome"] = 0
                            # Try concurrent commit while open or E-stop/person while open
                            sub = rng.random()
                            if sub < 0.4 and not prev_req_level:
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1
                            elif sub < 0.7:
                                inp["bEstopChA"] = False
                            else:
                                inp["fPersonDistA"] = 0.35
                                inp["fPersonDistB"] = 0.35
                        else:
                            inp["nCommitOutcome"] = rng.choice([-1, 3, 99])
                    else:
                        roll = rng.random()
                        if prev_req_level:
                            # Release bCommitReq for one scan before next request
                            inp["bCommitReq"] = False
                        elif roll < 0.42:
                            # Nominal commit request with near-threshold valid jitter
                            inp["bCommitReq"] = True
                            inp["nCommitReqId"] = last_id_now + 1
                            inp["fPoseShiftM"] = rng.choice([0.0, 0.0005, 0.0018, 0.0019])
                            inp["fPoseAgeSec"] = rng.choice([0.0, 2.5, 9.8])
                            dx = rng.choice([0.0, 0.0008, -0.0010])
                            dy = rng.choice([0.0, 0.0008, -0.0010])
                            dz = rng.choice([0.0, 0.0020, -0.0025])
                            inp["fTcpX"] = inp["fAuthX"] + dx
                            inp["fTcpY"] = inp["fAuthY"] + dy
                            inp["fTcpZ"] = inp["fAuthZ"] + dz
                        elif roll < 0.56:
                            # Cruise scan (normal toggling pulse, occasional normal stop)
                            if rng.random() < 0.25:
                                inp["bNormalStop"] = True
                                cov_normal_stops += 1
                        else:
                            # Targeted lab & safety fault mutations
                            mut = rng.choice([
                                "bad_commit_id",
                                "pose_shift",
                                "pose_epoch",
                                "pose_age",
                                "tip_drift",
                                "liq_pulse_mismatch",
                                "liq_pulse_stuck",
                                "invalid_outcome",
                                "invalid_disp",
                                "estop",
                                "person_intrusion",
                                "normal_stop",
                                "non_finite",
                            ])
                            if mut == "bad_commit_id":
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = rng.choice([
                                    last_id_now,
                                    last_id_now - 1,
                                    last_id_now + 2,
                                    0,
                                    -1,
                                    -42,
                                ])
                            elif mut == "pose_shift":
                                inp["bCommitReq"] = rng.choice([True, False])
                                inp["nCommitReqId"] = last_id_now + 1
                                inp["fPoseShiftM"] = rng.choice([0.0019, 0.0020, 0.0021, 0.009, 0.036, -0.001])
                            elif mut == "pose_epoch":
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1
                                b_ep, s_ep = rng.choice([(1, 2), (2, 1), (1, 0), (0, 0), (-1, 1)])
                                inp["nBoundPoseEpoch"] = b_ep
                                inp["nSeenPoseEpoch"] = s_ep
                            elif mut == "pose_age":
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1
                                inp["fPoseAgeSec"] = rng.choice([9.9, 10.0, 10.1, 25.0, -0.5])
                            elif mut == "tip_drift":
                                inp["bCommitReq"] = True
                                inp["nCommitReqId"] = last_id_now + 1
                                kind = rng.choice(["xy_ok", "xy_over", "z_ok", "z_over", "both_over"])
                                if kind == "xy_ok":
                                    inp["fTcpX"] = inp["fAuthX"] + 0.0014
                                elif kind == "xy_over":
                                    inp["fTcpX"] = inp["fAuthX"] + rng.choice([0.0016, 0.009])
                                elif kind == "z_ok":
                                    inp["fTcpZ"] = inp["fAuthZ"] + 0.0029
                                elif kind == "z_over":
                                    inp["fTcpZ"] = inp["fAuthZ"] + rng.choice([0.0031, -0.016])
                                else:
                                    inp["fTcpY"] = inp["fAuthY"] + 0.0020
                                    inp["fTcpZ"] = inp["fAuthZ"] + 0.0050
                            elif mut == "liq_pulse_mismatch":
                                inp["bLiqPulseCmd"] = True
                                inp["bLiqPulseEcho"] = False
                            elif mut == "liq_pulse_stuck":
                                stuck_pulse_val = rng.choice([True, False])
                                stuck_pulse_remaining = 2
                                inp["bLiqPulseCmd"] = stuck_pulse_val
                                inp["bLiqPulseEcho"] = stuck_pulse_val
                            elif mut == "invalid_outcome":
                                inp["nCommitOutcome"] = rng.choice([-1, 3, 99])
                            elif mut == "invalid_disp":
                                inp["nHumanDisposition"] = rng.choice([-1, 3, 9])
                            elif mut == "estop":
                                if rng.random() < 0.5:
                                    inp["bEstopChA"] = False
                                else:
                                    inp["bEstopChB"] = False
                            elif mut == "person_intrusion":
                                dist = rng.choice([0.30, 0.45, 0.95])
                                inp["fPersonDistA"] = dist
                                inp["fPersonDistB"] = dist
                            elif mut == "normal_stop":
                                inp["bNormalStop"] = True
                                cov_normal_stops += 1
                            elif mut == "non_finite":
                                fld = rng.choice([
                                    "fPoseShiftM",
                                    "fPoseAgeSec",
                                    "fTcpX",
                                    "fTcpY",
                                    "fTcpZ",
                                    "fAuthX",
                                    "fAuthY",
                                    "fAuthZ",
                                ])
                                inp[fld] = rng.choice([math.nan, math.inf, -math.inf])
                                cov_nan_inf += 1
                                if rng.random() < 0.5:
                                    inp["bCommitReq"] = True
                                    inp["nCommitReqId"] = last_id_now + 1

                # Coverage tracking of inputs
                if bool(inp["bLabEnable"]):
                    cov_lab_enabled += 1
                else:
                    cov_lab_disabled += 1
                if bool(inp["bCommitReq"]):
                    cov_commit_requests += 1
                outcomes_seen.add(int(inp["nCommitOutcome"]))
                dispositions_seen.add(int(inp["nHumanDisposition"]))

                tag = f"s{sessions}_p{step_i}"
                rn = nat.step(t, inp)
                ri = interp.step(t, inp)

                diffs = _compare_responses(tag, rn, ri)
                if diffs:
                    backend_mismatches += len(diffs)
                    for d in diffs:
                        if len(mismatch_examples) < 20:
                            mismatch_examples.append(d)

                nat_tracker.check(tag, inp, rn)
                interp_tracker.check(tag, inp, ri)

                rec = {
                    "tag": tag,
                    "in": _serialize_inputs(inp),
                    "native": _serialize_response(rn),
                    "interpreter": _serialize_response(ri),
                }
                hasher.update(
                    json.dumps(rec, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
                )
                hasher.update(b"\n")

                # Update summary counters using native response
                if rn.bCommitPermit:
                    permits_granted += 1
                if (prev_resp is None or not prev_resp.bCommitUncertain) and rn.bCommitUncertain:
                    uncertain_entries += 1
                if prev_resp is not None and prev_resp.bCommitUncertain and (not rn.bCommitUncertain):
                    uncertain_clears_by_human += 1

                if rn.nRejectReason == 6:
                    cov_reject_6 += 1
                elif rn.nRejectReason == 8:
                    cov_reject_8 += 1
                if rn.nFaultCode != 0:
                    fault_codes_seen.add(int(rn.nFaultCode))
                if rn.nFaultCode & FAULT_ESTOP:
                    cov_estop_trips += 1
                if rn.nFaultCode & FAULT_ZONE_BREACH:
                    cov_person_trips += 1

                prev_req_level = bool(inp["bCommitReq"])
                prev_resp = rn
        finally:
            nat.close()
            interp.close()

    total_violations = sum(violations.values())
    ledger_apps = sum(ledgers["native"].values())
    passed = (
        backend_mismatches == 0
        and total_violations == 0
        and payload_count >= target_count
    )

    coverage = {
        "lab_enabled_scans": cov_lab_enabled,
        "lab_disabled_scans": cov_lab_disabled,
        "commit_requests": cov_commit_requests,
        "nan_inf_scans": cov_nan_inf,
        "resume_sessions": cov_resume_sessions,
        "resume_uncertain_sessions": cov_resume_uncertain_sessions,
        "reject_reason_6": cov_reject_6,
        "reject_reason_8": cov_reject_8,
        "estop_trips": cov_estop_trips,
        "person_zone_trips": cov_person_trips,
        "normal_stops": cov_normal_stops,
        "outcomes_seen": sorted(outcomes_seen),
        "dispositions_seen": sorted(dispositions_seen),
        "fault_replay_seen": any((fc & FAULT_REPLAY) != 0 for fc in fault_codes_seen),
        "fault_uncertain_seen": any((fc & FAULT_UNCERTAIN) != 0 for fc in fault_codes_seen),
        "fault_pose_seen": any((fc & FAULT_POSE) != 0 for fc in fault_codes_seen),
        "fault_target_seen": any((fc & FAULT_TARGET) != 0 for fc in fault_codes_seen),
        "fault_liq_pulse_seen": any((fc & FAULT_LIQ_PULSE) != 0 for fc in fault_codes_seen),
    }

    return LabFuzzSummary(
        seed=seed,
        payload_count=payload_count,
        sessions=sessions,
        permits_granted=permits_granted,
        uncertain_entries=uncertain_entries,
        uncertain_clears_by_human=uncertain_clears_by_human,
        backend_mismatches=backend_mismatches,
        invariant_violations=violations,
        total_invariant_violations=total_violations,
        ledger_applications=ledger_apps,
        coverage=coverage,
        sha256=hasher.hexdigest(),
        passed=passed,
        mismatch_examples=mismatch_examples,
        violation_examples=violation_examples,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the deterministic seeded lab PLC fuzzer."""
    parser = argparse.ArgumentParser(
        description="Deterministic seeded FB_CommitGuard fuzzer (native + interpreter parity)"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"PRNG seed (default: {DEFAULT_SEED})")
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        help=f"Minimum payloads to execute (default: {DEFAULT_COUNT})",
    )
    parser.add_argument("--json", dest="json_out", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)

    summary = run_lab_fuzzer(seed=args.seed, target_count=args.count)
    out_json = json.dumps(asdict(summary), indent=2)
    print(out_json)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(out_json + "\n", encoding="utf-8")
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
