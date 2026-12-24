"""Optional pyads ADS bridge for TwinCAT 3.1 Build 4026 User Mode Runtime.

Default target: Windows TwinCAT 3.1 Build 4026 User Mode Runtime at AMS NetId
``127.0.0.1.1.1``, ADS port ``851``.

Supports:
  - ``--mock`` mode (in-process via ``st_interpreter.PLCProgram`` or symbol dict)
  - Batched symbol read/write matching ``GVL_IO.st`` tags
  - Single-writer ownership enforcement (bridge writes inputs; PLC owns outputs)
  - Stale-bridge fail-safe hold when communication ages past ``max_bridge_age_s``
    or fails

Never fabricates live TwinCAT connection results when ``mock=False``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.st_interpreter import PLCProgram

try:
    import pyads  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    pyads = None

DEFAULT_AMS_NET_ID = "127.0.0.1.1.1"
DEFAULT_ADS_PORT = 851
TWINCAT_DIR = Path(__file__).resolve().parent / "twincat"

STATE_NAMES: dict[int, str] = {
    0: "READY",
    1: "RUNNING",
    2: "WARNING_SLOWDOWN",
    3: "HALTED_WAIT_HUMAN",
}

MODE_NAMES: dict[int, str] = {
    0: "HOLD",
    1: "SLOW",
    2: "FULL",
}

INPUT_SYMBOLS: tuple[str, ...] = (
    "GVL_IO.fNowMono",
    "GVL_IO.bBornLatched",
    "GVL_IO.fPersonDistA",
    "GVL_IO.fPersonDistB",
    "GVL_IO.fPersonSpeed",
    "GVL_IO.fSensorStampA",
    "GVL_IO.fSensorStampB",
    "GVL_IO.bPacketReceived",
    "GVL_IO.bHasSeq",
    "GVL_IO.nSeq",
    "GVL_IO.nMissedHeartbeats",
    "GVL_IO.afJointPos",
    "GVL_IO.afJointVel",
    "GVL_IO.bBiasFinite",
    "GVL_IO.bPropCmdFinite",
    "GVL_IO.bKinHazard",
    "GVL_IO.bKinWarning",
    "GVL_IO.bStart",
    "GVL_IO.bAck",
    "GVL_IO.bOperatorIsHuman",
    "GVL_IO.bOperatorTokenValid",
    "GVL_IO.nResetSeq",
    "GVL_IO.bBypassRequest",
    "GVL_IO.fStopTimeSec",
    "GVL_IO.fUpstreamDelaySec",
    "GVL_IO.fEnvelopeOverrunM",
    "GVL_IO.fRobotApproachSpeed",
    "GVL_IO.bModeAuto",
    "GVL_IO.bModeManual",
    "GVL_IO.bModeRemote",
    "GVL_IO.nEnablingPos",
    "GVL_IO.fTcpSpeed",
    "GVL_IO.fPropTcpSpeed",
    "GVL_IO.bEstopChA",
    "GVL_IO.bEstopChB",
    "GVL_IO.bProtectiveStop",
    "GVL_IO.bNormalStop",
    "GVL_IO.bMonitorStandstill",
    "GVL_IO.fStandstillDriftMaxRad",
    "GVL_IO.bEnableSafetyPlanes",
    "GVL_IO.fTcpX",
    "GVL_IO.fTcpY",
    "GVL_IO.fTcpZ",
    "GVL_IO.fTcpVx",
    "GVL_IO.fTcpVy",
    "GVL_IO.fTcpVz",
    "GVL_IO.fPlaneNormalX",
    "GVL_IO.fPlaneNormalY",
    "GVL_IO.fPlaneNormalZ",
    "GVL_IO.fPlaneOffset",
    "GVL_IO.fPlaneMarginM",
    "GVL_IO.bFsoeConnOk",
    "GVL_IO.nFsoeComErr",
    "GVL_IO.fFsoeWatchdogAge",
    "GVL_IO.fFsoeWatchdogMax",
    "GVL_IO.bTestPulseEnabled",
    "GVL_IO.bTestPulseCmd",
    "GVL_IO.bTestPulseEcho",
    "GVL_IO.bAiResetRequest",
    "GVL_IO.bRequireIntentBind",
    "GVL_IO.nPendingIntentId",
    "GVL_IO.nAckIntentId",
    "GVL_IO.bLabEnable",
    "GVL_IO.bCommitReq",
    "GVL_IO.bResumeUncertain",
    "GVL_IO.bLiqPulseCmd",
    "GVL_IO.bLiqPulseEcho",
    "GVL_IO.nCommitReqId",
    "GVL_IO.nCommitOutcome",
    "GVL_IO.nResumeCommitId",
    "GVL_IO.nHumanDisposition",
    "GVL_IO.nBoundPoseEpoch",
    "GVL_IO.nSeenPoseEpoch",
    "GVL_IO.fPoseShiftM",
    "GVL_IO.fPoseAgeSec",
    "GVL_IO.fAuthX",
    "GVL_IO.fAuthY",
    "GVL_IO.fAuthZ",
)

OUTPUT_SYMBOLS: tuple[str, ...] = (
    "GVL_IO.eState",
    "GVL_IO.nMode",
    "GVL_IO.bLatched",
    "GVL_IO.bResetOk",
    "GVL_IO.bRunPermissive",
    "GVL_IO.bMotionEnable",
    "GVL_IO.fSpeedScale",
    "GVL_IO.fProtectiveDistS",
    "GVL_IO.fPersonDistEff",
    "GVL_IO.fSensorAge",
    "GVL_IO.bAckEdge",
    "GVL_IO.bStartEdge",
    "GVL_IO.bBypassBlocked",
    "GVL_IO.nRejectReason",
    "GVL_IO.nFaultCode",
    "GVL_IO.nLastAcceptedSeq",
    "GVL_IO.bZoneBreach",
    "GVL_IO.bZoneWarning",
    "GVL_IO.bDualChannelFault",
    "GVL_IO.bTestPulseFault",
    "GVL_IO.bAiResetBlocked",
    "GVL_IO.nAiResetRejectCount",
    "GVL_IO.nLastAcceptedIntentId",
    "GVL_IO.bAutoOverspeedFault",
    "GVL_IO.bCommitPermit",
    "GVL_IO.bCommitOpen",
    "GVL_IO.bCommitUncertain",
    "GVL_IO.nLastCommitId",
)


class ADSBridgeError(RuntimeError):
    """Raised when live ADS transport is unavailable or fails unexpectedly."""


class SingleWriterViolationError(ADSBridgeError):
    """Raised when a caller violates the single-writer ownership rule."""


def _is_ads_write_ok(status: Any) -> bool:
    """Return True only when a pyads write_list_by_name status indicates no error."""
    if isinstance(status, bool):
        return status
    if isinstance(status, int):
        return status == 0
    if isinstance(status, str):
        return status.strip().lower() in {"no error", "adserr_noerr"}
    return False


@dataclass(frozen=True)
class BridgeOutput:
    """Output snapshot returned by the ADS bridge (or fail-safe hold)."""

    eState: int
    state: str
    nMode: int
    mode: str
    bLatched: bool
    bResetOk: bool
    bRunPermissive: bool
    bMotionEnable: bool
    fSpeedScale: float
    fProtectiveDistS: float
    fPersonDistEff: float
    fSensorAge: float
    bAckEdge: bool
    bStartEdge: bool
    bBypassBlocked: bool
    nRejectReason: int
    nFaultCode: int
    nLastAcceptedSeq: int
    bZoneBreach: bool
    bZoneWarning: bool
    bDualChannelFault: bool
    bTestPulseFault: bool = False
    bAiResetBlocked: bool = False
    nAiResetRejectCount: int = 0
    nLastAcceptedIntentId: int = 0
    bAutoOverspeedFault: bool = False
    bCommitPermit: bool = False
    bCommitOpen: bool = False
    bCommitUncertain: bool = False
    nLastCommitId: int = 0
    stale: bool = False


def fail_safe_output() -> BridgeOutput:
    """Return a conservative fail-safe HOLD output when the bridge is stale or down."""
    return BridgeOutput(
        eState=3,
        state="HALTED_WAIT_HUMAN",
        nMode=0,
        mode="HOLD",
        bLatched=True,
        bResetOk=False,
        bRunPermissive=False,
        bMotionEnable=False,
        fSpeedScale=0.0,
        fProtectiveDistS=0.73,
        fPersonDistEff=0.0,
        fSensorAge=1.0e9,
        bAckEdge=False,
        bStartEdge=False,
        bBypassBlocked=False,
        nRejectReason=0,
        nFaultCode=0,
        nLastAcceptedSeq=0,
        bZoneBreach=False,
        bZoneWarning=False,
        bDualChannelFault=False,
        bTestPulseFault=False,
        bAiResetBlocked=False,
        nAiResetRejectCount=0,
        nLastAcceptedIntentId=0,
        bAutoOverspeedFault=False,
        bCommitPermit=False,
        bCommitOpen=False,
        bCommitUncertain=False,
        nLastCommitId=0,
        stale=True,
    )


class TwinCATADSBridge:
    """Batched ADS symbol client for ``GVL_IO`` with mock mode and fail-safe hold."""

    def __init__(
        self,
        *,
        ams_net_id: str = DEFAULT_AMS_NET_ID,
        port: int = DEFAULT_ADS_PORT,
        mock: bool = True,
        plc: PLCProgram | None = None,
        writer_id: str = "primary_bridge",
        max_bridge_age_s: float = 0.04,
    ) -> None:
        self.ams_net_id = ams_net_id
        self.port = int(port)
        self.mock = bool(mock)
        self.writer_id = writer_id
        self.max_bridge_age_s = float(max_bridge_age_s)

        self._plc: PLCProgram | None = None
        self._conn: Any = None
        self._connected: bool = False
        self._last_ok_mono: float | None = None
        self._last_write_failed: bool = False
        self._simulate_link_down: bool = False

        if self.mock:
            self._plc = plc if plc is not None else PLCProgram.from_directory(TWINCAT_DIR)
            self._connected = True

    def connect(self) -> None:
        """Open connection to TwinCAT ADS (or validate mock backend)."""
        self._last_write_failed = False
        self._last_ok_mono = None
        if self.mock:
            self._connected = True
            return
        if pyads is None:
            raise ADSBridgeError("pyads is not installed; install pyads or pass mock=True")
        try:
            self._conn = pyads.Connection(self.ams_net_id, self.port)
            self._conn.open()
            self._connected = True
        except Exception as exc:  # pragma: no cover - requires live TwinCAT router
            self._connected = False
            raise ADSBridgeError(
                f"Failed to open TwinCAT ADS connection {self.ams_net_id}:{self.port}: {exc}"
            ) from exc

    def close(self) -> None:
        """Close ADS connection if open."""
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
        self._connected = False

    def set_mock_link_down(self, down: bool) -> None:
        """Inject a transport drop in mock mode to exercise fail-safe hold."""
        if not self.mock:
            raise ADSBridgeError("set_mock_link_down is only valid in mock mode")
        self._simulate_link_down = bool(down)

    def _check_writer(self, writer_id: str, symbols: dict[str, Any]) -> None:
        if writer_id != self.writer_id:
            raise SingleWriterViolationError(
                f"Single-writer violation: expected {self.writer_id!r}, got {writer_id!r}"
            )
        output_set = set(OUTPUT_SYMBOLS)
        input_set = set(INPUT_SYMBOLS)
        for sym in symbols:
            if sym in output_set:
                raise SingleWriterViolationError(
                    f"Single-writer violation: output symbol {sym!r} is owned by PLC"
                )
            if sym not in input_set:
                raise ADSBridgeError(f"Unknown GVL_IO input symbol {sym!r}")

    def write_inputs(
        self,
        inputs: dict[str, Any],
        *,
        writer_id: str = "primary_bridge",
        now_mono: float | None = None,
    ) -> None:
        """Write a batch of ``GVL_IO.<input>`` symbols."""
        self._check_writer(writer_id, inputs)
        if not self._connected:
            self._last_write_failed = True
            raise ADSBridgeError("Bridge is not connected")
        write_now = time.monotonic() if now_mono is None else float(now_mono)
        if not math.isfinite(write_now) or (
            self._last_ok_mono is not None and write_now < self._last_ok_mono
        ):
            self._last_write_failed = True
            raise ADSBridgeError("Invalid or backwards bridge timestamp")
        if self.mock:
            if self._simulate_link_down:
                self._last_write_failed = True
                raise ADSBridgeError("Simulated ADS link down")
            assert self._plc is not None
            try:
                for sym, val in inputs.items():
                    tag = sym.split(".", 1)[1]
                    self._plc.globals[tag] = val
                self._plc.scan()
            except Exception:
                self._last_write_failed = True
                raise
            self._last_write_failed = False
            self._last_ok_mono = write_now
            return

        # Live TwinCAT 3.1 Build 4026 batched ADS write
        assert self._conn is not None
        try:
            write_res = self._conn.write_list_by_name(dict(inputs))  # pragma: no cover
        except Exception as exc:  # pragma: no cover - requires live TwinCAT router
            self._last_write_failed = True
            raise ADSBridgeError(f"ADS write_list_by_name failed: {exc}") from exc
        if not isinstance(write_res, dict):
            self._last_write_failed = True
            raise ADSBridgeError(
                f"ADS write_list_by_name returned unexpected {type(write_res).__name__}"
            )
        failed_syms: dict[str, Any] = {}
        for sym in inputs:
            if sym not in write_res:
                failed_syms[sym] = "missing write status"
            elif not _is_ads_write_ok(write_res[sym]):
                failed_syms[sym] = write_res[sym]
        for sym, status in write_res.items():
            if sym not in failed_syms and not _is_ads_write_ok(status):
                failed_syms[sym] = status
        if failed_syms:
            self._last_write_failed = True
            raise ADSBridgeError(f"ADS write_list_by_name symbol errors: {failed_syms}")
        self._last_write_failed = False
        self._last_ok_mono = write_now

    def read_outputs(self, *, now_mono: float | None = None) -> BridgeOutput:
        """Read all ``GVL_IO`` outputs in one batch, returning fail-safe HOLD if stale."""
        check_now = time.monotonic() if now_mono is None else float(now_mono)
        if not math.isfinite(check_now):
            return fail_safe_output()
        if self._last_write_failed:
            return fail_safe_output()
        if self._last_ok_mono is not None:
            if not math.isfinite(self._last_ok_mono):
                return fail_safe_output()
            if check_now < self._last_ok_mono:
                return fail_safe_output()
            if (check_now - self._last_ok_mono) > self.max_bridge_age_s:
                return fail_safe_output()
        if not self._connected or self._simulate_link_down:
            return fail_safe_output()

        try:
            if self.mock:
                assert self._plc is not None
                raw = {
                    sym: self._plc.globals[sym.split(".", 1)[1]]
                    for sym in OUTPUT_SYMBOLS
                }
            else:  # pragma: no cover - requires live TwinCAT runtime
                assert self._conn is not None
                raw = self._conn.read_list_by_name(list(OUTPUT_SYMBOLS))

            e_state = int(raw["GVL_IO.eState"])
            n_mode = int(raw["GVL_IO.nMode"])
            out = BridgeOutput(
                eState=e_state,
                state=STATE_NAMES.get(e_state, "HALTED_WAIT_HUMAN"),
                nMode=n_mode,
                mode=MODE_NAMES.get(n_mode, "HOLD"),
                bLatched=bool(raw["GVL_IO.bLatched"]),
                bResetOk=bool(raw["GVL_IO.bResetOk"]),
                bRunPermissive=bool(raw["GVL_IO.bRunPermissive"]),
                bMotionEnable=bool(raw["GVL_IO.bMotionEnable"]),
                fSpeedScale=float(raw["GVL_IO.fSpeedScale"]),
                fProtectiveDistS=float(raw["GVL_IO.fProtectiveDistS"]),
                fPersonDistEff=float(raw["GVL_IO.fPersonDistEff"]),
                fSensorAge=float(raw["GVL_IO.fSensorAge"]),
                bAckEdge=bool(raw["GVL_IO.bAckEdge"]),
                bStartEdge=bool(raw["GVL_IO.bStartEdge"]),
                bBypassBlocked=bool(raw["GVL_IO.bBypassBlocked"]),
                nRejectReason=int(raw["GVL_IO.nRejectReason"]),
                nFaultCode=int(raw["GVL_IO.nFaultCode"]),
                nLastAcceptedSeq=int(raw["GVL_IO.nLastAcceptedSeq"]),
                bZoneBreach=bool(raw["GVL_IO.bZoneBreach"]),
                bZoneWarning=bool(raw["GVL_IO.bZoneWarning"]),
                bDualChannelFault=bool(raw["GVL_IO.bDualChannelFault"]),
                bTestPulseFault=bool(raw["GVL_IO.bTestPulseFault"]),
                bAiResetBlocked=bool(raw["GVL_IO.bAiResetBlocked"]),
                nAiResetRejectCount=int(raw["GVL_IO.nAiResetRejectCount"]),
                nLastAcceptedIntentId=int(raw["GVL_IO.nLastAcceptedIntentId"]),
                bAutoOverspeedFault=bool(raw["GVL_IO.bAutoOverspeedFault"]),
                bCommitPermit=bool(raw["GVL_IO.bCommitPermit"]),
                bCommitOpen=bool(raw["GVL_IO.bCommitOpen"]),
                bCommitUncertain=bool(raw["GVL_IO.bCommitUncertain"]),
                nLastCommitId=int(raw["GVL_IO.nLastCommitId"]),
                stale=False,
            )
        except Exception:
            return fail_safe_output()

        self._last_ok_mono = check_now
        return out

    def exchange(
        self,
        inputs: dict[str, Any],
        *,
        writer_id: str = "primary_bridge",
        now_mono: float | None = None,
    ) -> BridgeOutput:
        """Perform one batched input write + output read cycle with fail-safe fallback."""
        check_now = time.monotonic() if now_mono is None else float(now_mono)
        self._check_writer(writer_id, inputs)
        try:
            self.write_inputs(inputs, writer_id=writer_id, now_mono=check_now)
        except SingleWriterViolationError:
            raise
        except Exception:
            return fail_safe_output()
        return self.read_outputs(now_mono=check_now)


def run_mock_selftest() -> int:
    """Exercise mock ADS bridge contract, single-writer rule, and stale fail-safe."""
    bridge = TwinCATADSBridge(mock=True)
    bridge.connect()

    base = {
        "GVL_IO.fNowMono": 0.0,
        "GVL_IO.bBornLatched": False,
        "GVL_IO.fPersonDistA": 2.5,
        "GVL_IO.fPersonDistB": 2.5,
        "GVL_IO.fPersonSpeed": 1.6,
        "GVL_IO.fSensorStampA": 0.0,
        "GVL_IO.fSensorStampB": 0.0,
        "GVL_IO.bPacketReceived": True,
        "GVL_IO.bHasSeq": True,
        "GVL_IO.nSeq": 1,
        "GVL_IO.nMissedHeartbeats": 0,
        "GVL_IO.afJointPos": [0.0] * 6,
        "GVL_IO.afJointVel": [0.0] * 6,
        "GVL_IO.bBiasFinite": True,
        "GVL_IO.bPropCmdFinite": True,
        "GVL_IO.bKinHazard": False,
        "GVL_IO.bKinWarning": False,
        "GVL_IO.bStart": False,
        "GVL_IO.bAck": False,
        "GVL_IO.bOperatorIsHuman": True,
        "GVL_IO.bOperatorTokenValid": True,
        "GVL_IO.nResetSeq": 0,
        "GVL_IO.bBypassRequest": False,
    }
    out0 = bridge.exchange(base, now_mono=0.0)
    assert out0.state == "READY" and out0.mode == "HOLD" and not out0.stale

    base.update({"GVL_IO.fNowMono": 0.002, "GVL_IO.fSensorStampA": 0.002, "GVL_IO.fSensorStampB": 0.002, "GVL_IO.nSeq": 2, "GVL_IO.bStart": True})
    out1 = bridge.exchange(base, now_mono=0.002)
    assert out1.state == "RUNNING" and out1.mode == "FULL" and out1.bMotionEnable

    # Single-writer check
    try:
        bridge.write_inputs({"GVL_IO.bStart": False}, writer_id="rogue_writer", now_mono=0.004)
        raise AssertionError("Expected SingleWriterViolationError")
    except SingleWriterViolationError:
        pass

    # Stale fail-safe check (> 0.04 s without refresh)
    stale_out = bridge.read_outputs(now_mono=0.10)
    assert stale_out.stale and stale_out.mode == "HOLD" and not stale_out.bMotionEnable
    print("ADS_BRIDGE_MOCK_SELFTEST PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TwinCAT 3.1 Build 4026 ADS bridge")
    parser.add_argument("--ams-net-id", default=DEFAULT_AMS_NET_ID)
    parser.add_argument("--port", type=int, default=DEFAULT_ADS_PORT)
    parser.add_argument("--mock", action="store_true", help="Run against local ST interpreter")
    parser.add_argument("--selftest", action="store_true", help="Run mock contract self-test")
    args = parser.parse_args()

    if args.selftest:
        return run_mock_selftest()
    if args.mock:
        return run_mock_selftest()

    bridge = TwinCATADSBridge(ams_net_id=args.ams_net_id, port=args.port, mock=False)
    bridge.connect()
    try:
        out = bridge.read_outputs()
        print(f"Connected {args.ams_net_id}:{args.port} -> state={out.state}, mode={out.mode}")
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
