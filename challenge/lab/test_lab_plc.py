"""Pytest parity and behavioral suite for the lab FB_CommitGuard PLC logic."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest

from challenge.plc.closed_loop_sim import PLCProcessClient, PLCResponse
from challenge.plc.fuzz_plc import _base_inputs

SEQUENCE_NAMES: tuple[str, ...] = (
    "two commits",
    "replay",
    "uncertain, ack w/o disp, ack",
    "estop while open",
    "shift 2.1mm",
    "epoch",
    "stale age",
    "wrong well 9mm",
    "stuck liquid sensor",
    "no pulse exercised",
    "commit while READY",
    "restart resume 5",
    "nan shift",
    "ai reset",
    "person at commit",
)


class _LabScanHarness:
    """Drives one PLCProcessClient scan-by-scan and records full response logs."""

    def __init__(self, backend: str, **boot: Any) -> None:
        self.client = PLCProcessClient(backend, born_latched=False)
        self.client.start()
        self.t = 0.0
        self.seq = 0
        self.reset_seq = 0
        self.pulse = False
        self.defaults: dict[str, Any] = {
            "bLabEnable": True,
            "nBoundPoseEpoch": 1,
            "nSeenPoseEpoch": 1,
            **boot,
        }
        self.log: list[dict[str, Any]] = []

    def close(self) -> None:
        self.client.close()

    def step(self, **overrides: Any) -> PLCResponse:
        self.seq += 1
        self.t += 0.002
        self.pulse = not self.pulse

        inputs = _base_inputs(self.t, self.seq)
        inputs.update(
            fNowMono=self.t,
            fSensorStampA=self.t,
            fSensorStampB=self.t,
            nSeq=self.seq,
            fPersonDistA=2.5,
            fPersonDistB=2.5,
            bStart=False,
            bAck=False,
            bOperatorIsHuman=False,
            bOperatorTokenValid=False,
            fTcpX=0.0,
            fTcpY=0.0,
            fTcpZ=0.0,
        )
        inputs.update(self.defaults)
        inputs.update(bLiqPulseCmd=self.pulse, bLiqPulseEcho=self.pulse)
        inputs.update(overrides)

        resp = self.client.step(self.t, inputs)
        self.log.append(dataclasses.asdict(resp))
        return resp

    def start(self) -> PLCResponse:
        self.step()
        self.step()
        return self.step(bStart=True, bOperatorIsHuman=True, bOperatorTokenValid=True)

    def ack(self, **overrides: Any) -> PLCResponse:
        self.step()
        self.step()
        self.reset_seq += 1
        return self.step(
            bAck=True,
            bOperatorIsHuman=True,
            bOperatorTokenValid=True,
            nResetSeq=self.reset_seq,
            **overrides,
        )


def _run_sequence(backend: str, name: str) -> tuple[list[PLCResponse], list[dict[str, Any]]]:
    boot: dict[str, Any] = {}
    if name == "restart resume 5":
        boot = {"nResumeCommitId": 5, "bResumeUncertain": True}

    h = _LabScanHarness(backend, **boot)
    try:
        if name == "two commits":
            h.start()
            h.step()
            a = h.step(bCommitReq=True, nCommitReqId=1)
            held = h.step(bCommitReq=True, nCommitReqId=1)
            done = h.step(nCommitOutcome=1)
            h.step()
            q = h.step(bCommitReq=True, nCommitReqId=2)
            key = [a, held, done, q]
        elif name == "replay":
            h.start()
            h.step()
            h.step(bCommitReq=True, nCommitReqId=1)
            h.step(nCommitOutcome=1)
            h.step()
            key = [h.step(bCommitReq=True, nCommitReqId=1)]
        elif name == "uncertain, ack w/o disp, ack":
            h.start()
            h.step()
            h.step(bCommitReq=True, nCommitReqId=1)
            u = h.step(nCommitOutcome=2)
            no_disp = h.ack()
            granted = h.ack(nHumanDisposition=1)
            post = h.step()
            key = [u, no_disp, granted, post]
        elif name == "estop while open":
            h.start()
            h.step()
            h.step(bCommitReq=True, nCommitReqId=1)
            estop = h.step(bEstopChA=False)
            uncertain = h.step()
            granted = h.ack(nHumanDisposition=2)
            key = [estop, uncertain, granted]
        elif name == "shift 2.1mm":
            h.start()
            h.step()
            fault = h.step(fPoseShiftM=0.0021)
            cleared = h.ack()
            key = [fault, cleared]
        elif name == "epoch":
            h.start()
            h.step()
            key = [h.step(bCommitReq=True, nCommitReqId=1, nSeenPoseEpoch=2)]
        elif name == "stale age":
            h.start()
            h.step()
            key = [h.step(bCommitReq=True, nCommitReqId=1, fPoseAgeSec=10.1)]
        elif name == "wrong well 9mm":
            h.start()
            h.step()
            key = [h.step(bCommitReq=True, nCommitReqId=1, fTcpX=0.009)]
        elif name == "stuck liquid sensor":
            h.start()
            h.step()
            key = [h.step(bLiqPulseCmd=True, bLiqPulseEcho=False)]
        elif name == "no pulse exercised":
            h.step(bLiqPulseCmd=True, bLiqPulseEcho=True)
            h.step(bLiqPulseCmd=True, bLiqPulseEcho=True)
            h.step(
                bStart=True,
                bOperatorIsHuman=True,
                bOperatorTokenValid=True,
                bLiqPulseCmd=True,
                bLiqPulseEcho=True,
            )
            h.step(bLiqPulseCmd=True, bLiqPulseEcho=True)
            key = [
                h.step(
                    bCommitReq=True,
                    nCommitReqId=1,
                    bLiqPulseCmd=True,
                    bLiqPulseEcho=True,
                )
            ]
        elif name == "commit while READY":
            h.step()
            h.step()
            key = [h.step(bCommitReq=True, nCommitReqId=1)]
        elif name == "restart resume 5":
            boot_resp = h.step()
            no_disp = h.ack()
            granted = h.ack(nHumanDisposition=1)
            h.start()
            h.step()
            resumed = h.step(bCommitReq=True, nCommitReqId=6)
            key = [boot_resp, no_disp, granted, resumed]
        elif name == "nan shift":
            h.start()
            h.step()
            key = [h.step(fPoseShiftM=math.nan)]
        elif name == "ai reset":
            h.start()
            h.step()
            h.step(bCommitReq=True, nCommitReqId=1)
            u = h.step(nCommitOutcome=2)
            ai_rej = h.step(bAiResetRequest=True, nHumanDisposition=1)
            key = [u, ai_rej]
        elif name == "person at commit":
            h.start()
            h.step()
            key = [h.step(bCommitReq=True, nCommitReqId=1, fPersonDistA=0.3, fPersonDistB=0.3)]
        else:  # pragma: no cover
            raise ValueError(f"Unknown sequence: {name!r}")

        return key, h.log
    finally:
        h.close()


def _assert_outcome(name: str, key: list[PLCResponse]) -> None:
    for r in key:
        assert r.host_failsafe is False
        assert r.error == ""

    if name == "two commits":
        a, held, done, q = key
        assert a.eState == 1 and a.nFaultCode == 0
        assert a.bCommitPermit is True and a.bCommitOpen is True and a.nLastCommitId == 1
        assert held.bCommitPermit is False and held.bCommitOpen is True and held.nLastCommitId == 1
        assert done.bCommitPermit is False and done.bCommitOpen is False and done.nLastCommitId == 1
        assert q.eState == 1 and q.nFaultCode == 0
        assert q.bCommitPermit is True and q.bCommitOpen is True and q.nLastCommitId == 2
    elif name == "replay":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 16777216
        assert r.bCommitPermit is False and r.bCommitOpen is False and r.nLastCommitId == 1
    elif name == "uncertain, ack w/o disp, ack":
        u, no_disp, granted, post = key
        assert u.eState == 3 and u.nFaultCode == 33554432 and u.bCommitUncertain is True
        assert u.bCommitOpen is False and u.nLastCommitId == 1
        assert no_disp.eState == 3 and no_disp.nFaultCode == 33554432
        assert no_disp.nRejectReason == 8 and no_disp.bCommitUncertain is True
        assert granted.eState == 0 and granted.nFaultCode == 0
        assert granted.nRejectReason == 0 and granted.bCommitUncertain is False
        assert post.eState == 0 and post.nFaultCode == 0 and post.nLastCommitId == 1
    elif name == "estop while open":
        estop, uncertain, granted = key
        assert estop.eState == 3 and estop.nFaultCode == 8192 and estop.bCommitOpen is True
        assert uncertain.eState == 3 and uncertain.nFaultCode == 33554432
        assert uncertain.bCommitOpen is False and uncertain.bCommitUncertain is True
        assert granted.eState == 0 and granted.nFaultCode == 0
        assert granted.nRejectReason == 0 and granted.bCommitUncertain is False
    elif name == "shift 2.1mm":
        fault, cleared = key
        assert fault.eState == 3 and fault.nFaultCode == 67108864 and fault.bCommitPermit is False
        assert cleared.eState == 0 and cleared.nFaultCode == 0 and cleared.nRejectReason == 0
    elif name == "epoch":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 67108864 and r.bCommitPermit is False
    elif name == "stale age":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 67108864 and r.bCommitPermit is False
    elif name == "wrong well 9mm":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 134217728 and r.bCommitPermit is False
    elif name == "stuck liquid sensor":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 268435456 and r.bCommitPermit is False
    elif name == "no pulse exercised":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 268435456
        assert r.bCommitPermit is False and r.bCommitOpen is False and r.nLastCommitId == 0
    elif name == "commit while READY":
        (r,) = key
        assert r.eState == 0 and r.nFaultCode == 0
        assert r.bCommitPermit is False and r.bCommitOpen is False and r.nLastCommitId == 0
    elif name == "restart resume 5":
        boot_resp, no_disp, granted, resumed = key
        assert boot_resp.eState == 3 and boot_resp.nFaultCode == 33554432
        assert boot_resp.bCommitUncertain is True and boot_resp.nLastCommitId == 5
        assert no_disp.eState == 3 and no_disp.nRejectReason == 8 and no_disp.bCommitUncertain is True
        assert granted.eState == 0 and granted.nFaultCode == 0 and granted.bCommitUncertain is False
        assert resumed.eState == 1 and resumed.nFaultCode == 0
        assert resumed.bCommitPermit is True and resumed.bCommitOpen is True
        assert resumed.nLastCommitId == 6
    elif name == "nan shift":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 1048576 and r.bCommitPermit is False
    elif name == "ai reset":
        u, ai_rej = key
        assert u.eState == 3 and u.nFaultCode == 33554432 and u.bCommitUncertain is True
        assert ai_rej.eState == 3 and ai_rej.nFaultCode == 33554432
        assert ai_rej.nRejectReason == 6 and ai_rej.bAiResetBlocked is True
        assert ai_rej.bCommitUncertain is True and ai_rej.nLastCommitId == 1
    elif name == "person at commit":
        (r,) = key
        assert r.eState == 3 and r.nFaultCode == 256 and r.bCommitPermit is False
    else:  # pragma: no cover
        raise ValueError(f"Unknown sequence: {name!r}")


@pytest.mark.parametrize("seq_name", SEQUENCE_NAMES)
def test_lab_plc_sequence_parity_and_behavior(seq_name: str) -> None:
    native_key, native_log = _run_sequence("native", seq_name)
    interp_key, interp_log = _run_sequence("interpreter", seq_name)

    assert len(native_log) == len(interp_log)
    for idx, (nat_row, int_row) in enumerate(zip(native_log, interp_log)):
        assert nat_row == int_row, f"{seq_name} scan {idx} mismatch: {nat_row} != {int_row}"

    _assert_outcome(seq_name, native_key)
    _assert_outcome(seq_name, interp_key)


def test_no_pulse_after_completed_commit_parity() -> None:
    """Verify bSeenHigh/bSeenLow reset after commit 1 catches stuck constant pulse on commit 2."""
    logs: dict[str, list[dict[str, Any]]] = {}
    for backend in ("native", "interpreter"):
        h = _LabScanHarness(backend)
        try:
            h.start()
            h.step()
            c1 = h.step(bCommitReq=True, nCommitReqId=1)
            assert c1.bCommitPermit is True and c1.bCommitOpen is True
            done = h.step(nCommitOutcome=1, bLiqPulseCmd=True, bLiqPulseEcho=True)
            assert done.bCommitOpen is False
            h.step(bLiqPulseCmd=True, bLiqPulseEcho=True)
            c2 = h.step(
                bCommitReq=True,
                nCommitReqId=2,
                bLiqPulseCmd=True,
                bLiqPulseEcho=True,
            )
            assert c2.eState == 3
            assert c2.nFaultCode == 268435456
            assert c2.bCommitPermit is False
            assert c2.bCommitOpen is False
            logs[backend] = h.log
        finally:
            h.close()

    assert logs["native"] == logs["interpreter"]


def test_new_commit_request_while_open_is_replay_fault() -> None:
    """Verify a new commit request while commit 1 is still open trips replay fault."""
    open_logs: dict[str, list[dict[str, Any]]] = {}
    closed_logs: dict[str, list[dict[str, Any]]] = {}
    for backend in ("native", "interpreter"):
        h = _LabScanHarness(backend)
        try:
            h.start()
            h.step()
            c1 = h.step(bCommitReq=True, nCommitReqId=1)
            assert c1.host_failsafe is False and c1.error == ""
            assert c1.bCommitPermit is True and c1.bCommitOpen is True and c1.nLastCommitId == 1

            h.step()
            c2 = h.step(bCommitReq=True, nCommitReqId=2)
            assert c2.host_failsafe is False and c2.error == ""
            assert c2.eState == 3
            assert (c2.nFaultCode & 16777216) != 0 and c2.nFaultCode == 16777216
            assert c2.bCommitPermit is False
            assert c2.nLastCommitId == 1
            open_logs[backend] = h.log
        finally:
            h.close()

        h2 = _LabScanHarness(backend)
        try:
            h2.start()
            h2.step()
            c1_ok = h2.step(bCommitReq=True, nCommitReqId=1)
            assert c1_ok.bCommitPermit is True and c1_ok.bCommitOpen is True and c1_ok.nLastCommitId == 1
            done = h2.step(nCommitOutcome=1)
            assert done.bCommitOpen is False and done.nLastCommitId == 1
            h2.step()
            c2_ok = h2.step(bCommitReq=True, nCommitReqId=2)
            assert c2_ok.host_failsafe is False and c2_ok.error == ""
            assert c2_ok.eState == 1 and c2_ok.nFaultCode == 0
            assert c2_ok.bCommitPermit is True and c2_ok.bCommitOpen is True and c2_ok.nLastCommitId == 2
            closed_logs[backend] = h2.log
        finally:
            h2.close()

    assert open_logs["native"] == open_logs["interpreter"]
    assert closed_logs["native"] == closed_logs["interpreter"]


def test_unbound_pose_epoch_zero_trips_pose_fault() -> None:
    """Verify nSeenPoseEpoch <= 0 trips pose fault even when nBoundPoseEpoch == nSeenPoseEpoch."""
    for epoch in (0, -1):
        logs: dict[str, list[dict[str, Any]]] = {}
        for backend in ("native", "interpreter"):
            h = _LabScanHarness(backend)
            try:
                h.start()
                h.step()
                r = h.step(
                    bCommitReq=True,
                    nCommitReqId=1,
                    nSeenPoseEpoch=epoch,
                    nBoundPoseEpoch=epoch,
                )
                assert r.host_failsafe is False and r.error == ""
                assert r.eState == 3
                assert (r.nFaultCode & 67108864) != 0 and r.nFaultCode == 67108864
                assert r.bCommitPermit is False
                assert r.nLastCommitId == 0
                logs[backend] = h.log
            finally:
                h.close()

        assert logs["native"] == logs["interpreter"]


def test_tip_z_wrong_target_trips_target_fault() -> None:
    """Verify tip Z error > 3.0 mm trips target fault and <= 3.0 mm is permitted."""
    f_auth_z = 0.5

    fault_logs: dict[str, dict[str, list[dict[str, Any]]]] = {"+4mm": {}, "-4mm": {}}
    ok_logs: dict[str, list[dict[str, Any]]] = {}
    for backend in ("native", "interpreter"):
        for label, z_off in (("+4mm", 0.004), ("-4mm", -0.004)):
            h = _LabScanHarness(backend)
            try:
                h.start()
                h.step()
                r = h.step(
                    bCommitReq=True,
                    nCommitReqId=1,
                    fAuthX=0.0,
                    fAuthY=0.0,
                    fAuthZ=f_auth_z,
                    fTcpX=0.0,
                    fTcpY=0.0,
                    fTcpZ=f_auth_z + z_off,
                )
                assert r.host_failsafe is False and r.error == ""
                assert r.eState == 3
                assert (r.nFaultCode & 134217728) != 0 and r.nFaultCode == 134217728
                assert r.bCommitPermit is False
                assert r.nLastCommitId == 0
                fault_logs[label][backend] = h.log
            finally:
                h.close()

        h2 = _LabScanHarness(backend)
        try:
            h2.start()
            h2.step()
            r_ok = h2.step(
                bCommitReq=True,
                nCommitReqId=1,
                fAuthX=0.0,
                fAuthY=0.0,
                fAuthZ=f_auth_z,
                fTcpX=0.0,
                fTcpY=0.0,
                fTcpZ=f_auth_z + 0.0029,
            )
            assert r_ok.host_failsafe is False and r_ok.error == ""
            assert r_ok.eState == 1 and r_ok.nFaultCode == 0
            assert r_ok.bCommitPermit is True and r_ok.bCommitOpen is True and r_ok.nLastCommitId == 1
            ok_logs[backend] = h2.log
        finally:
            h2.close()

    assert fault_logs["+4mm"]["native"] == fault_logs["+4mm"]["interpreter"]
    assert fault_logs["-4mm"]["native"] == fault_logs["-4mm"]["interpreter"]
    assert ok_logs["native"] == ok_logs["interpreter"]
