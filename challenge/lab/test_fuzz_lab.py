"""Pytest checks for the deterministic seeded lab PLC fuzzer."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.lab.fuzz_lab import DEFAULT_SEED, run_lab_fuzzer  # noqa: E402
from challenge.plc.closed_loop_sim import BUILD_SCRIPT, NATIVE_BINARY  # noqa: E402


def _require_native() -> None:
    if not (NATIVE_BINARY.exists() or BUILD_SCRIPT.exists()):
        pytest.skip("Native PLC runtime unavailable")


def test_fuzz_lab_determinism_small() -> None:
    _require_native()

    s1 = run_lab_fuzzer(seed=DEFAULT_SEED, target_count=120)
    s2 = run_lab_fuzzer(seed=DEFAULT_SEED, target_count=120)

    assert s1.passed is True
    assert s2.passed is True
    assert s1.payload_count >= 120
    assert s1.sessions >= 2
    assert s1.backend_mismatches == 0
    assert s1.total_invariant_violations == 0
    assert all(v == 0 for v in s1.invariant_violations.values())
    assert s1.sha256 == s2.sha256
    assert len(s1.sha256) == 64


def test_fuzz_lab_full_600_coverage_and_invariants() -> None:
    _require_native()

    s = run_lab_fuzzer(seed=DEFAULT_SEED, target_count=600)

    assert s.passed is True
    assert s.payload_count >= 600
    assert s.sessions >= 5
    assert s.backend_mismatches == 0
    assert s.total_invariant_violations == 0
    assert all(v == 0 for v in s.invariant_violations.values())
    assert s.permits_granted > 0
    assert s.uncertain_entries > 0
    assert s.uncertain_clears_by_human > 0
    assert s.ledger_applications == s.permits_granted

    cov = s.coverage
    assert cov["lab_enabled_scans"] > 0
    assert cov["lab_disabled_scans"] > 0
    assert cov["commit_requests"] > 0
    assert cov["nan_inf_scans"] > 0
    assert cov["resume_sessions"] > 0
    assert cov["resume_uncertain_sessions"] > 0
    assert cov["reject_reason_6"] > 0
    assert cov["reject_reason_8"] > 0
    assert cov["fault_replay_seen"] is True
    assert cov["fault_uncertain_seen"] is True
    assert cov["fault_pose_seen"] is True
    assert cov["fault_target_seen"] is True
    assert cov["fault_liq_pulse_seen"] is True
