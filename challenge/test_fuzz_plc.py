"""Pytest integration for the deterministic seeded PLC fuzzer."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.plc.closed_loop_sim import BUILD_SCRIPT, NATIVE_BINARY  # noqa: E402
from challenge.plc.fuzz_plc import DEFAULT_SEED, run_fuzzer  # noqa: E402


def test_deterministic_seeded_plc_fuzzer() -> None:
    if not (NATIVE_BINARY.exists() or BUILD_SCRIPT.exists()):
        pytest.skip("Native PLC runtime unavailable")

    s1 = run_fuzzer(seed=DEFAULT_SEED, target_count=520)
    assert s1.passed is True
    assert s1.total_payloads >= 500
    assert s1.parity_mismatches == 0
    assert s1.invariant_violations == 0
    assert s1.reject_reasons_covered == [1, 2, 3, 4, 5, 6, 7]
    assert s1.fault_bits_covered == list(range(24))
    assert len(s1.sha256) == 64

    # Determinism check with smaller subset for fast second run
    s2a = run_fuzzer(seed=DEFAULT_SEED + 1, target_count=500)
    s2b = run_fuzzer(seed=DEFAULT_SEED + 1, target_count=500)
    assert s2a.sha256 == s2b.sha256
    assert s2a.total_payloads == s2b.total_payloads
