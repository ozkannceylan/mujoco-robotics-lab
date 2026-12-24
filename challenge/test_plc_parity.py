"""Pytest verification suite for the challenge/plc/ TwinCAT & TwinSAFE layer."""

from __future__ import annotations

import base64
import math
from pathlib import Path
import re
import shutil
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.ads_bridge import (  # noqa: E402
    ADSBridgeError,
    INPUT_SYMBOLS,
    OUTPUT_SYMBOLS,
    SingleWriterViolationError,
    TwinCATADSBridge,
)
from challenge.plc.parity_runner import (  # noqa: E402
    capture_replay_inputs,
    run_dedicated_s1_s8,
    run_mutation_tests,
    run_replay_parity,
)
from challenge.plc.st_interpreter import (  # noqa: E402
    PLCProgram,
    STRuntimeError,
    STSyntaxError,
)

PLC_DIR = PROJECT_ROOT / "challenge" / "plc"
TWINCAT_DIR = PLC_DIR / "twincat"
CHALLENGE_README = PROJECT_ROOT / "challenge" / "README.md"

_DENYLIST_B64 = (
    "XGJ0ZXNsYVxi",
    "XGJnaWdhXGI=",
    "YXV0b25vbW91cy1mb3JrbGlmdA==",
    "YW1yLWFnZW50",
    "XGJtNV92ZXIyXGI=",
    "XGJzdGVwNVxi",
    "XGJwbGNzaW1cYg==",
    "XGJnYXplYm9cYg==",
    "XGJmb3JrbGlmdFxi",
    "XGJ3YXJlaG91c2VcYg==",
    "XGJvemthblxi",
    "XGJncm9rXGI=",
    "XGJjbGF1ZGVcYg==",
    "XGJhZ3lcYg==",
    "XGJhbnRpZ3Jhdml0eVxi",
    "XGJnZW1pbmlcYg==",
    "aW50ZXJuYWwgaW5zdHJ1Y3Rpb25z",
)
DENYLIST_PATTERNS = tuple(base64.b64decode(item).decode("utf-8") for item in _DENYLIST_B64)


# ---------------------------------------------------------------------------
# 1. ST Interpreter Unit Tests
# ---------------------------------------------------------------------------

def test_interpreter_basic_constructs_and_nan() -> None:
    src = {
        "GVL.st": """
        VAR_GLOBAL
            fIn : LREAL := 0.0;
            bGt : BOOL := FALSE;
            bEq : BOOL := FALSE;
            bNeq : BOOL := FALSE;
            nSum : DINT := 0;
            aVals : ARRAY[0..2] OF DINT := [10, 20, 30];
        END_VAR
        """,
        "MAIN.st": """
        PROGRAM MAIN
        VAR
            nI : DINT := 0;
        END_VAR
        (* NaN comparison checks *)
        bGt := fIn > 0.0;
        bEq := (fIn <= 1.0) AND (fIn >= 1.0);
        bNeq := fIn <> 0.0;
        nSum := 0;
        FOR nI := 0 TO 2 DO
            nSum := nSum + aVals[nI];
        END_FOR;
        END_PROGRAM
        """,
    }
    plc = PLCProgram.from_sources(src)
    plc.globals["fIn"] = math.nan
    plc.scan()
    assert plc.globals["bGt"] is False
    assert plc.globals["bEq"] is False
    assert plc.globals["bNeq"] is True
    assert plc.globals["nSum"] == 60


def test_interpreter_case_and_fb_state() -> None:
    src = {
        "FB_Cnt.st": """
        FUNCTION_BLOCK FB_Cnt
        VAR_INPUT
            nCmd : DINT;
        END_VAR
        VAR_OUTPUT
            nOut : DINT;
        END_VAR
        VAR
            nAcc : DINT := 0;
        END_VAR
        CASE nCmd OF
            1: nAcc := nAcc + 1;
            2, 3: nAcc := nAcc + 10;
        ELSE
            nAcc := -1;
        END_CASE;
        nOut := nAcc;
        END_FUNCTION_BLOCK
        """,
        "MAIN.st": """
        VAR_GLOBAL
            nCmdIn : DINT := 0;
            nRes : DINT := 0;
        END_VAR
        PROGRAM MAIN
        VAR
            fbCnt : FB_Cnt;
        END_VAR
        fbCnt(nCmd := nCmdIn, nOut => nRes);
        END_PROGRAM
        """,
    }
    plc = PLCProgram.from_sources(src)
    plc.globals["nCmdIn"] = 1
    plc.scan()
    assert plc.globals["nRes"] == 1
    plc.globals["nCmdIn"] = 3
    plc.scan()
    assert plc.globals["nRes"] == 11
    plc.globals["nCmdIn"] = 99
    plc.scan()
    assert plc.globals["nRes"] == -1


def test_interpreter_syntax_and_runtime_errors() -> None:
    with pytest.raises(STSyntaxError):
        PLCProgram.from_sources({"BAD.st": "PROGRAM MAIN\nINVALID_TOKEN ???;\nEND_PROGRAM"})

    with pytest.raises(STRuntimeError):
        plc = PLCProgram.from_sources({
            "OOB.st": """
            VAR_GLOBAL
                aArr : ARRAY[0..1] OF DINT := [1, 2];
                nX : DINT := 0;
            END_VAR
            PROGRAM MAIN
            nX := aArr[5];
            END_PROGRAM
            """
        })
        plc.scan()


def test_real_st_files_load_and_scan() -> None:
    plc = PLCProgram.from_directory(TWINCAT_DIR)
    plc.scan()
    assert plc.globals["eState"] == 0
    assert plc.globals["nMode"] == 0
    assert math.isclose(plc.globals["fProtectiveDistS"], 0.73, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 2. Dedicated S1-S8 Scenarios
# ---------------------------------------------------------------------------

def test_dedicated_s1_to_s8() -> None:
    results = run_dedicated_s1_s8(TWINCAT_DIR)
    assert len(results) == 8
    for r in results:
        assert r.passed, f"{r.name} failed: {r.detail}"


# ---------------------------------------------------------------------------
# 3. Full Replay Parity Over All 8 Committed Logs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def captured_replays():
    return capture_replay_inputs()


def test_all_eight_replay_logs_match_st_per_tick(captured_replays) -> None:
    captured, sha_matches = captured_replays
    results = run_replay_parity(TWINCAT_DIR, captured=captured, sha_matches=sha_matches)
    assert len(results) == 8
    total_ticks = sum(r.ticks_compared for r in results)
    assert total_ticks > 15000
    for r in results:
        assert r.sha256_match, f"SHA-256 mismatch for {r.name}"
        assert r.mismatches == 0, f"{r.name} had {r.mismatches} mismatches: {r.first_mismatch}"


# ---------------------------------------------------------------------------
# 4. Mutation Sensitivity Tests
# ---------------------------------------------------------------------------

def test_mutation_sensitivity_s1_s8_and_replay(captured_replays, tmp_path: Path) -> None:
    mut_results = run_mutation_tests(TWINCAT_DIR)
    assert all(r.passed for r in mut_results)

    # Also verify mutating FB_ESTOP1.st breaks replay parity on real MuJoCo logs
    for p in TWINCAT_DIR.glob("*.st"):
        shutil.copy2(p, tmp_path / p.name)
    estop_path = tmp_path / "FB_ESTOP1.st"
    estop_path.write_text(
        estop_path.read_text(encoding="utf-8").replace(
            "bAckEdge := bAck AND (NOT bPrevAck);", "bAckEdge := bAck;"
        ),
        encoding="utf-8",
    )
    captured, sha_matches = captured_replays
    mut_replay = run_replay_parity(tmp_path, captured=captured, sha_matches=sha_matches)
    assert any(r.mismatches > 0 for r in mut_replay), "Mutation must break replay parity"


# ---------------------------------------------------------------------------
# 5. Mocked ADS Bridge Contract & Fail-Safe Tests
# ---------------------------------------------------------------------------

def test_ads_bridge_symbols_match_gvl() -> None:
    plc = PLCProgram.from_directory(TWINCAT_DIR)
    gvl_keys = {k.lower() for k in plc.globals.keys()}
    for sym in INPUT_SYMBOLS + OUTPUT_SYMBOLS:
        assert sym.startswith("GVL_IO.")
        tag = sym.split(".", 1)[1].lower()
        assert tag in gvl_keys, f"{sym} missing in GVL_IO.st"


def test_ads_bridge_mock_contract_single_writer_and_failsafe() -> None:
    bridge = TwinCATADSBridge(mock=True, max_bridge_age_s=0.04)
    bridge.connect()

    inputs = _sample_inputs()
    out0 = bridge.exchange(inputs, now_mono=0.0)
    assert out0.state == "READY" and not out0.stale

    inputs.update({
        "GVL_IO.fNowMono": 0.002,
        "GVL_IO.fSensorStampA": 0.002,
        "GVL_IO.fSensorStampB": 0.002,
        "GVL_IO.nSeq": 2,
        "GVL_IO.bStart": True,
    })
    out1 = bridge.exchange(inputs, now_mono=0.002)
    assert out1.state == "RUNNING" and out1.mode == "FULL" and out1.bMotionEnable

    # Single-writer rule: foreign writer rejected
    with pytest.raises(SingleWriterViolationError):
        bridge.write_inputs({"GVL_IO.bStart": False}, writer_id="other_task", now_mono=0.004)

    # Single-writer rule: writing PLC-owned output symbol rejected
    with pytest.raises(SingleWriterViolationError):
        bridge.write_inputs({"GVL_IO.bMotionEnable": True}, now_mono=0.004)

    # Stale bridge > 0.04 s returns fail-safe HOLD
    stale = bridge.read_outputs(now_mono=0.050)
    assert stale.stale is True
    assert stale.state == "HALTED_WAIT_HUMAN"
    assert stale.mode == "HOLD"
    assert stale.bMotionEnable is False
    assert stale.fSpeedScale == 0.0

    # Link drop returns fail-safe HOLD
    bridge.set_mock_link_down(True)
    dropped = bridge.exchange(inputs, now_mono=0.052)
    assert dropped.stale is True and dropped.mode == "HOLD" and not dropped.bMotionEnable


def _sample_inputs() -> dict[str, object]:
    return {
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


def test_ads_bridge_mock_write_inputs_defaults_monotonic_and_bad_read_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr("challenge.plc.ads_bridge.time.monotonic", lambda: clock[0])

    bridge = TwinCATADSBridge(mock=True, max_bridge_age_s=0.04)
    bridge.connect()
    inputs = _sample_inputs()
    bridge.write_inputs(inputs)

    out_ok = bridge.read_outputs()
    assert out_ok.stale is False and out_ok.state == "READY"

    # NaN / Inf timestamps fail safe to HOLD
    for bad_t in (math.nan, math.inf, -math.inf):
        out_bad = bridge.read_outputs(now_mono=bad_t)
        assert out_bad.stale is True
        assert out_bad.state == "HALTED_WAIT_HUMAN"
        assert out_bad.mode == "HOLD"
        assert out_bad.bMotionEnable is False

    # Backwards timestamp fails safe to HOLD
    out_back = bridge.read_outputs(now_mono=99.99)
    assert out_back.stale is True
    assert out_back.mode == "HOLD"
    assert out_back.bMotionEnable is False

    # Advancing monotonic clock past max_bridge_age_s fails safe to HOLD
    clock[0] = 100.05
    out_stale = bridge.read_outputs()
    assert out_stale.stale is True and out_stale.mode == "HOLD"


def test_ads_bridge_live_write_list_per_symbol_error_triggers_failsafe() -> None:
    class FakeConn:
        def __init__(self, write_resp: dict[str, object]) -> None:
            self._write_resp = write_resp

        def write_list_by_name(self, data: dict[str, object]) -> dict[str, object]:
            return dict(self._write_resp)

        def read_list_by_name(self, syms: list[str]) -> dict[str, object]:
            return {
                "GVL_IO.eState": 1,
                "GVL_IO.nMode": 2,
                "GVL_IO.bLatched": False,
                "GVL_IO.bResetOk": True,
                "GVL_IO.bRunPermissive": True,
                "GVL_IO.bMotionEnable": True,
                "GVL_IO.fSpeedScale": 1.0,
                "GVL_IO.fProtectiveDistS": 0.73,
                "GVL_IO.fPersonDistEff": 2.5,
                "GVL_IO.fSensorAge": 0.0,
                "GVL_IO.bAckEdge": False,
                "GVL_IO.bStartEdge": False,
                "GVL_IO.bBypassBlocked": False,
                "GVL_IO.nRejectReason": 0,
                "GVL_IO.nFaultCode": 0,
                "GVL_IO.nLastAcceptedSeq": 0,
                "GVL_IO.bZoneBreach": False,
                "GVL_IO.bZoneWarning": False,
                "GVL_IO.bDualChannelFault": False,
                "GVL_IO.bTestPulseFault": False,
                "GVL_IO.bAiResetBlocked": False,
                "GVL_IO.nAiResetRejectCount": 0,
                "GVL_IO.nLastAcceptedIntentId": 0,
                "GVL_IO.bAutoOverspeedFault": False,
                "GVL_IO.bCommitPermit": False,
                "GVL_IO.bCommitOpen": False,
                "GVL_IO.bCommitUncertain": False,
                "GVL_IO.nLastCommitId": 0,
            }

    inputs = _sample_inputs()
    ok_resp = {sym: "no error" for sym in inputs}

    bridge = TwinCATADSBridge(mock=False, max_bridge_age_s=0.04)
    bridge._connected = True
    bridge._conn = FakeConn(ok_resp)

    out_ok = bridge.exchange(inputs, now_mono=1.0)
    assert out_ok.stale is False and out_ok.state == "RUNNING" and out_ok.bMotionEnable

    # Per-symbol error in write_list_by_name dict fails write and triggers fail-safe
    bad_resp = dict(ok_resp)
    bad_resp["GVL_IO.bStart"] = "symbol not found"
    bridge._conn = FakeConn(bad_resp)

    with pytest.raises(ADSBridgeError):
        bridge.write_inputs(inputs, now_mono=1.002)

    out_after_err = bridge.read_outputs(now_mono=1.002)
    assert out_after_err.stale is True
    assert out_after_err.mode == "HOLD"
    assert out_after_err.bMotionEnable is False

    out_exchange_err = bridge.exchange(inputs, now_mono=1.004)
    assert out_exchange_err.stale is True
    assert out_exchange_err.mode == "HOLD"
    assert out_exchange_err.bMotionEnable is False

    # Missing symbol status in returned dict also fails safe
    missing_resp = dict(ok_resp)
    missing_resp.pop("GVL_IO.bAck")
    bridge._conn = FakeConn(missing_resp)
    out_missing = bridge.exchange(inputs, now_mono=1.006)
    assert out_missing.stale is True and out_missing.mode == "HOLD"


def test_ads_bridge_mock_write_failure_sets_failsafe(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _sample_inputs()

    # Case 1: scan() raises during mock write_inputs
    bridge = TwinCATADSBridge(mock=True, max_bridge_age_s=0.04)
    bridge.connect()
    assert bridge.exchange(inputs, now_mono=1.0).stale is False

    def boom_scan() -> None:
        raise STRuntimeError("simulated scan failure")

    assert bridge._plc is not None
    monkeypatch.setattr(bridge._plc, "scan", boom_scan)
    with pytest.raises(STRuntimeError):
        bridge.write_inputs(inputs, now_mono=1.002)

    assert bridge._last_write_failed is True
    out_after_scan_err = bridge.read_outputs(now_mono=1.002)
    assert out_after_scan_err.stale is True
    assert out_after_scan_err.state == "HALTED_WAIT_HUMAN"
    assert out_after_scan_err.mode == "HOLD"
    assert out_after_scan_err.bMotionEnable is False

    # Case 2: setting globals raises during mock write_inputs
    class FailingGlobals(dict):
        def __setitem__(self, key: str, value: object) -> None:
            raise RuntimeError("simulated globals write failure")

    bridge2 = TwinCATADSBridge(mock=True, max_bridge_age_s=0.04)
    bridge2.connect()
    assert bridge2.exchange(inputs, now_mono=2.0).stale is False
    assert bridge2._plc is not None
    bridge2._plc.globals = FailingGlobals(bridge2._plc.globals)

    with pytest.raises(RuntimeError):
        bridge2.write_inputs(inputs, now_mono=2.002)

    assert bridge2._last_write_failed is True
    out_after_glob_err = bridge2.read_outputs(now_mono=2.002)
    assert out_after_glob_err.stale is True
    assert out_after_glob_err.mode == "HOLD"
    assert out_after_glob_err.bMotionEnable is False


def test_ads_bridge_read_outputs_missing_key_or_malformed_value_returns_failsafe() -> None:
    base_outputs = {
        "GVL_IO.eState": 1,
        "GVL_IO.nMode": 2,
        "GVL_IO.bLatched": False,
        "GVL_IO.bResetOk": True,
        "GVL_IO.bRunPermissive": True,
        "GVL_IO.bMotionEnable": True,
        "GVL_IO.fSpeedScale": 1.0,
        "GVL_IO.fProtectiveDistS": 0.73,
        "GVL_IO.fPersonDistEff": 2.5,
        "GVL_IO.fSensorAge": 0.0,
        "GVL_IO.bAckEdge": False,
        "GVL_IO.bStartEdge": False,
        "GVL_IO.bBypassBlocked": False,
        "GVL_IO.nRejectReason": 0,
        "GVL_IO.nFaultCode": 0,
        "GVL_IO.nLastAcceptedSeq": 0,
        "GVL_IO.bZoneBreach": False,
        "GVL_IO.bZoneWarning": False,
        "GVL_IO.bDualChannelFault": False,
        "GVL_IO.bTestPulseFault": False,
        "GVL_IO.bAiResetBlocked": False,
        "GVL_IO.nAiResetRejectCount": 0,
        "GVL_IO.nLastAcceptedIntentId": 0,
        "GVL_IO.bAutoOverspeedFault": False,
        "GVL_IO.bCommitPermit": False,
        "GVL_IO.bCommitOpen": False,
        "GVL_IO.bCommitUncertain": False,
        "GVL_IO.nLastCommitId": 0,
    }

    class FakeReadConn:
        def __init__(self, read_resp: dict[str, object]) -> None:
            self._read_resp = read_resp

        def read_list_by_name(self, syms: list[str]) -> dict[str, object]:
            return dict(self._read_resp)

    bridge = TwinCATADSBridge(mock=False, max_bridge_age_s=0.04)
    bridge._connected = True
    bridge._last_ok_mono = 10.0

    # Missing key in returned symbol dict returns fail_safe_output() without raising
    for missing_key in (
        "GVL_IO.bMotionEnable",
        "GVL_IO.bTestPulseFault",
        "GVL_IO.bAiResetBlocked",
        "GVL_IO.nAiResetRejectCount",
        "GVL_IO.nLastAcceptedIntentId",
        "GVL_IO.bAutoOverspeedFault",
        "GVL_IO.bCommitPermit",
        "GVL_IO.bCommitOpen",
        "GVL_IO.bCommitUncertain",
        "GVL_IO.nLastCommitId",
    ):
        missing_out = dict(base_outputs)
        missing_out.pop(missing_key)
        bridge._conn = FakeReadConn(missing_out)
        out_missing = bridge.read_outputs(now_mono=10.002)
        assert out_missing.stale is True, f"Expected fail-safe for missing {missing_key}"
        assert out_missing.state == "HALTED_WAIT_HUMAN"
        assert out_missing.mode == "HOLD"
        assert out_missing.bMotionEnable is False
        assert bridge._last_ok_mono == 10.0

    # Mock ADS bridge can drive Stage 3 inputs such as fPropTcpSpeed -> bAutoOverspeedFault
    mock_bridge = TwinCATADSBridge(mock=True, max_bridge_age_s=0.04)
    mock_bridge.connect()
    stage3_in = _sample_inputs()
    stage3_in["GVL_IO.fPropTcpSpeed"] = 2.0
    out_auto = mock_bridge.exchange(stage3_in, now_mono=0.0)
    assert out_auto.bAutoOverspeedFault is True
    assert out_auto.bLatched is True
    assert out_auto.bMotionEnable is False

    # Malformed int value in returned symbol dict returns fail_safe_output()
    bad_int = dict(base_outputs)
    bad_int["GVL_IO.eState"] = "not_an_int"
    bridge._conn = FakeReadConn(bad_int)
    out_bad_int = bridge.read_outputs(now_mono=10.004)
    assert out_bad_int.stale is True
    assert out_bad_int.mode == "HOLD"
    assert out_bad_int.bMotionEnable is False
    assert bridge._last_ok_mono == 10.0

    # Malformed float value (None) in returned symbol dict returns fail_safe_output()
    bad_float = dict(base_outputs)
    bad_float["GVL_IO.fSpeedScale"] = None
    bridge._conn = FakeReadConn(bad_float)
    out_bad_float = bridge.read_outputs(now_mono=10.006)
    assert out_bad_float.stale is True
    assert out_bad_float.mode == "HOLD"
    assert out_bad_float.bMotionEnable is False
    assert bridge._last_ok_mono == 10.0


# ---------------------------------------------------------------------------
# 6. Public Repo Privacy & Typography Checks
# ---------------------------------------------------------------------------

def test_no_denylisted_words_or_em_dashes() -> None:
    files_to_scan = [
        p
        for p in PLC_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".st", ".py", ".md"}
    ]
    files_to_scan.append(Path(__file__))
    if CHALLENGE_README.exists():
        files_to_scan.append(CHALLENGE_README)

    for path in files_to_scan:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Forbidden em dash U+2014 found in {path}"
        if path != CHALLENGE_README:
            assert "\u2013" not in text, f"Forbidden en dash U+2013 found in {path}"
        for pat in DENYLIST_PATTERNS:
            m = re.search(pat, text, re.I)
            assert m is None, f"Denylisted term {pat!r} matched {m.group(0)!r} in {path}"
