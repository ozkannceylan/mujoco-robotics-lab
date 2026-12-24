"""Unit tests for rfe_pipette.rebuild_metrics and reflect_eval v2 summary fields (Fixes F-J)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rfe_pipette import rebuild_metrics as rm
from rfe_pipette import reflect_eval


def _check(
    step: int,
    op: str,
    *,
    attempt: int = 0,
    passed: bool = True,
    reasons: list[str] | None = None,
    model: str = "gemini-3.5-flash-lite",
    fallback: bool = False,
    wells_source: str = "vlm-discs",
    wells_read: list[int] | None = None,
) -> dict:
    rec = {
        "step": step,
        "op": op,
        "attempt": attempt,
        "passed": passed,
        "reasons": list(reasons or []),
        "model": model,
        "fallback": fallback,
        "wells_source": wells_source,
        "second_look": False,
    }
    if wells_read is not None:
        rec["wells_read"] = list(wells_read)
    return rec


def test_real_recoveries_vs_false_alarm_retries_stored_and_derived():
    # Row with stored reflection counts uses them directly.
    stored_row = {
        "trial": 0,
        "fault": None,
        "reflection": {"real_recoveries": 0, "false_alarm_retries": 2},
        "checks": [],
    }
    assert rm.row_recovery_counts(stored_row) == (0, 2)

    # Row with top-level counts uses them directly.
    top_level_row = {"trial": 1, "real_recoveries": 1, "false_alarm_retries": 3, "checks": []}
    assert rm.row_recovery_counts(top_level_row) == (1, 3)

    # Nominal row without stored split derives false-alarm retry from checks.
    derived_nominal = {
        "trial": 2,
        "fault": None,
        "reflection": {"recoveries": 1},
        "checks": [
            _check(0, "pick_tip", attempt=0, passed=True),
            _check(2, "aspirate", attempt=0, passed=False, reasons=["tip is empty after aspirate"]),
            _check(2, "aspirate", attempt=1, passed=True),
        ],
    }
    assert rm.row_recovery_counts(derived_nominal) == (0, 1)

    # Fault row without stored split separates real fault recovery from non-fault false alarm.
    derived_fault = {
        "trial": 0,
        "fault": {"kind": "tip_miss", "step": 0},
        "reflection": {"recoveries": 2},
        "checks": [
            _check(0, "pick_tip", attempt=0, passed=False, reasons=["no tip on the pipette"]),
            _check(0, "pick_tip", attempt=1, passed=True),
            _check(2, "aspirate", attempt=0, passed=False, reasons=["tip is empty after aspirate"]),
            _check(2, "aspirate", attempt=1, passed=True),
        ],
    }
    assert rm.row_recovery_counts(derived_fault) == (1, 1)

    # Fault row that halts after exhausting retries counts 0 recoveries.
    halted_fault = {
        "trial": 1,
        "fault": {"kind": "dry_aspirate", "step": 2},
        "reflection": {"halts": 1},
        "checks": [
            _check(2, "aspirate", attempt=0, passed=False, reasons=["tip is empty after aspirate"]),
            _check(2, "aspirate", attempt=1, passed=False, reasons=["tip is empty after aspirate"]),
            _check(2, "aspirate", attempt=2, passed=False, reasons=["tip is empty after aspirate"]),
        ],
    }
    assert rm.row_recovery_counts(halted_fault) == (0, 0)


def test_stub_checks_live_only_rates_and_model_tiers():
    nominal_rows = [
        {
            "trial": 0,
            "fault": None,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "peak_force_n": 3.2,
            "vlm_error_mm": {"plate": 0.6},
            "wells_read": [6, 6],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 0, "halts": 0},
            "checks": [
                _check(0, "pick_tip", model="gemini-3.5-flash-lite"),
                _check(4, "dispense", model="gemini-3.5-flash-lite"),
            ],
        },
        {
            "trial": 1,
            "fault": None,
            "trial_success": False,
            "correct_steps": 2,
            "total_steps": 17,
            "collisions": 0,
            "peak_force_n": 3.5,
            "vlm_error_mm": {"plate": 0.8},
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 0, "halts": 1},
            "checks": [
                _check(0, "pick_tip", model="gemini-3.6-flash"),
                _check(2, "aspirate", attempt=0, passed=False, reasons=["no tip on the pipette"], model="gemini-3.6-flash"),
            ],
        },
        {
            "trial": 2,
            "fault": None,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "peak_force_n": 3.1,
            "vlm_error_mm": {"plate": 1.0},
            "wells_read": [6, 6],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 0, "halts": 0},
            "checks": [
                _check(0, "pick_tip", model="gemini-flash-lite-latest"),
                _check(
                    4,
                    "dispense",
                    model="offline-stub (fallback)",
                    fallback=True,
                    wells_source="vlm-discs",  # legacy mislabelling
                ),
            ],
        },
    ]

    nom = rm.summarise_nominal(nominal_rows)
    assert nom["trials"]["k"] == 2 and nom["trials"]["n"] == 3
    assert nom["trials_live_only"]["k"] == 1 and nom["trials_live_only"]["n"] == 2
    assert nom["stub_trial_indices"] == [2]
    assert nom["checks"] == 6
    assert nom["live_checks"] == 5
    assert nom["stub_checks"] == 1
    assert nom["false_alarm_checks"]["k"] == 1 and nom["false_alarm_checks"]["n"] == 6
    assert nom["false_alarm_checks_live_only"]["k"] == 1 and nom["false_alarm_checks_live_only"]["n"] == 5
    assert nom["false_alarm_checks_live_only_trials"]["k"] == 1 and nom["false_alarm_checks_live_only_trials"]["n"] == 4
    assert nom["checks_by_tier"] == {"flash": 2, "flash-lite": 3, "offline-stub": 1}
    assert nom["checks_by_model"]["gemini-3.6-flash"] == 2
    assert nom["checks_by_model"]["offline-stub (fallback)"] == 1


def test_caught_with_matching_reason_per_fault_kind_and_total():
    fault_rows = [
        # tip_miss caught with right reason
        {
            "trial": 0,
            "fault": {"kind": "tip_miss", "step": 0},
            "fault_caught": True,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 0,
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 1, "false_alarm_retries": 0, "retries": 1, "halts": 0},
            "checks": [
                _check(0, "pick_tip", attempt=0, passed=False, reasons=["no tip on the pipette"]),
                _check(0, "pick_tip", attempt=1, passed=True),
            ],
        },
        # dry_aspirate caught with right reason
        {
            "trial": 1,
            "fault": {"kind": "dry_aspirate", "step": 2},
            "fault_caught": True,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 0,
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 1, "false_alarm_retries": 0, "retries": 1, "halts": 0},
            "checks": [
                _check(2, "aspirate", attempt=0, passed=False, reasons=["tip is empty after aspirate"]),
                _check(2, "aspirate", attempt=1, passed=True),
            ],
        },
        # dry_aspirate caught for WRONG reason ("no tip on the pipette")
        {
            "trial": 2,
            "fault": {"kind": "dry_aspirate", "step": 2},
            "fault_caught": True,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 1,
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 1, "false_alarm_retries": 1, "retries": 2, "halts": 0},
            "checks": [
                _check(2, "aspirate", attempt=0, passed=False, reasons=["no tip on the pipette"]),
                _check(2, "aspirate", attempt=1, passed=True),
            ],
        },
        # dry_aspirate missed
        {
            "trial": 3,
            "fault": {"kind": "dry_aspirate", "step": 2},
            "fault_caught": False,
            "trial_success": False,
            "correct_steps": 16,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 0,
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 0, "retries": 0, "halts": 0},
            "checks": [_check(2, "aspirate", attempt=0, passed=True)],
        },
        # dispense_high caught via well empty reason (valid matching reason)
        {
            "trial": 4,
            "fault": {"kind": "dispense_high", "step": 4},
            "fault_caught": True,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 0,
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 1, "false_alarm_retries": 0, "retries": 1, "halts": 0},
            "checks": [
                _check(4, "dispense", attempt=0, passed=False, reasons=["well A1 shows no liquid"]),
                _check(4, "dispense", attempt=1, passed=True),
            ],
        },
        # dispense_high caught for wrong reason
        {
            "trial": 5,
            "fault": {"kind": "dispense_high", "step": 4},
            "fault_caught": True,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 0,
            "wells_read": [0, 0],
            "reflection": {"real_recoveries": 1, "false_alarm_retries": 0, "retries": 1, "halts": 0},
            "checks": [
                _check(4, "dispense", attempt=0, passed=False, reasons=["no tip on the pipette"]),
                _check(4, "dispense", attempt=1, passed=True),
            ],
        },
    ]

    flt = rm.summarise_faults(fault_rows)
    assert flt["caught_first_check"]["k"] == 5 and flt["caught_first_check"]["n"] == 6
    assert flt["caught_with_matching_reason"]["k"] == 3 and flt["caught_with_matching_reason"]["n"] == 6
    assert flt["by_kind"]["tip_miss"]["caught"]["k"] == 1
    assert flt["by_kind"]["tip_miss"]["caught_with_matching_reason"]["k"] == 1
    assert flt["by_kind"]["dry_aspirate"]["caught"]["k"] == 2
    assert flt["by_kind"]["dry_aspirate"]["caught_with_matching_reason"]["k"] == 1
    assert flt["by_kind"]["dispense_high"]["caught"]["k"] == 2
    assert flt["by_kind"]["dispense_high"]["caught_with_matching_reason"]["k"] == 1
    assert flt["real_recoveries"] == 5
    assert flt["false_alarm_retries"] == 1


def test_well_reads_split_by_source_and_clustered_ci_handling():
    rows = [
        # Legacy row: stub mislabeled as vlm-discs, colour cross-check has verbose label, all wells right
        {
            "trial": 0,
            "fault": None,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "peak_force_n": 3.0,
            "wells_read": [18, 18],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 0, "halts": 0},
            "checks": [
                _check(4, "dispense", wells_source="vlm-discs"),
                _check(7, "dispense", wells_source="wrist-colour-crosscheck (no VLM disc on a well)"),
                _check(10, "dispense", model="offline-stub (fallback)", fallback=True, wells_source="vlm-discs"),
            ],
        },
        # Future-format row with explicit per-check wells_read (including 1 wrong well on vlm-discs)
        {
            "trial": 1,
            "fault": None,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "peak_force_n": 3.0,
            "wells_read": [11, 12],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 0, "halts": 0},
            "checks": [
                _check(4, "dispense", wells_source="vlm-discs", wells_read=[5, 6]),
                _check(7, "dispense", wells_source="wrist-colour-crosscheck (no VLM disc on a well)", wells_read=[6, 6]),
            ],
        },
    ]

    wells = rm.summarise_well_reads(rows)
    assert wells["total_dispense_checks"] == 5
    assert wells["total_well_reads"]["k"] == 29 and wells["total_well_reads"]["n"] == 30
    assert wells["total_well_reads"]["ci95"] is None
    assert wells["total_well_reads"]["independent"] is False

    by_src = wells["by_source"]
    assert by_src["vlm-discs"]["dispense_checks"] == 2
    assert by_src["vlm-discs"]["well_reads"]["k"] == 11 and by_src["vlm-discs"]["well_reads"]["n"] == 12
    assert by_src["wrist-colour-crosscheck"]["dispense_checks"] == 2
    assert by_src["wrist-colour-crosscheck"]["well_reads"]["k"] == 12 and by_src["wrist-colour-crosscheck"]["well_reads"]["n"] == 12
    assert by_src["offline-stub"]["dispense_checks"] == 1
    assert by_src["offline-stub"]["well_reads"]["k"] == 6 and by_src["offline-stub"]["well_reads"]["n"] == 6
    assert wells["non_vlm_dispense_checks"] == 3
    assert wells["non_vlm_dispense_share"] == pytest.approx(0.6)

    nom = rm.summarise_nominal(rows)
    # Per-trial rate comes first and carries an exact binomial CI; clustered step rate omits CI.
    assert list(nom.keys())[0] == "trials"
    assert nom["trials"]["ci95"] is not None
    assert nom["steps"]["ci95"] is None
    assert nom["steps"]["independent"] is False
    assert "not independent" in nom["steps"]["note"]


def test_provenance_from_file_from_run_logs_and_unknown_fallback(tmp_path):
    # 1) Present directly in source JSON
    prov_in_file = rm.detect_provenance(
        {"git_sha": "abc1234", "started_at": "2026-12-14T10:00:00Z", "finished_at": "2026-12-14T10:10:00Z"},
        rebuilt_at="2026-12-14T12:00:00Z",
    )
    assert prov_in_file["git_sha"] == "abc1234"
    assert prov_in_file["started_at"] == "2026-12-14T10:00:00Z"
    assert prov_in_file["finished_at"] == "2026-12-14T10:10:00Z"
    assert prov_in_file["rebuilt_at"] == "2026-12-14T12:00:00Z"

    # 2) Inferred from sibling run.log and run_12dec.out
    src = tmp_path / "reflect_eval.json"
    src.write_text("{}", encoding="utf-8")
    (tmp_path / "run.log").write_text(
        "commit 1760512\n"
        "[2026-12-11 09:52:13 CET] step 4: live reflection eval (20 nominal + 12 induced failures)\n"
        "[2026-12-11 10:38:00 CET]   exit 1\n",
        encoding="utf-8",
    )
    (tmp_path / "run_12dec.out").write_text(
        "commit 1760512\n"
        "[2026-12-12 19:39:14 CET] step 4: live reflection eval (20 nominal + 12 induced failures)\n"
        "[2026-12-12 20:03:07 CET]   exit 0\n",
        encoding="utf-8",
    )
    prov_log = rm.detect_provenance({}, source_path=src, rebuilt_at="2026-12-14T12:00:00Z")
    assert prov_log["git_sha"] == "1760512 (from run log)"
    assert prov_log["started_at"] == "2026-12-11 09:52:13 CET (from run.log)"
    assert prov_log["finished_at"] == "2026-12-12 20:03:07 CET (from run_12dec.out)"
    assert len(prov_log["run_segments"]) == 2
    assert prov_log["rebuilt_at"] == "2026-12-14T12:00:00Z"

    # 3) Unknown when absent from file and no logs exist
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    src_empty = empty_dir / "reflect_eval.json"
    src_empty.write_text("{}", encoding="utf-8")
    prov_unknown = rm.detect_provenance({}, source_path=src_empty, rebuilt_at="2026-12-14T12:00:00Z")
    assert prov_unknown["git_sha"] == "unknown"
    assert prov_unknown["started_at"] is None
    assert prov_unknown["finished_at"] is None


def test_cli_rebuilds_json_and_md_without_modifying_input(tmp_path):
    payload = {
        "mode": "live",
        "llm": {"provider": "ollama", "model": "deepseek-v4-pro:cloud"},
        "vlm": {"provider": "gemini", "chain": ["gemini-3.5-flash-lite"], "calls_by_model": {}, "retries": 0},
        "seed": 0,
        "position_noise_half_width_m": 0.012,
        "max_retries": 2,
        "wall_s": 12.3,
        "nominal_rows": [
            {
                "trial": 0,
                "fault": None,
                "trial_success": True,
                "correct_steps": 17,
                "total_steps": 17,
                "collisions": 0,
                "peak_force_n": 3.4,
                "vlm_error_mm": {"plate": 0.7},
                "wells_read": [6, 6],
                "reflection": {"real_recoveries": 0, "false_alarm_retries": 1, "halts": 0},
                "checks": [
                    _check(2, "aspirate", attempt=0, passed=False, reasons=["tip is empty after aspirate"]),
                    _check(2, "aspirate", attempt=1, passed=True),
                    _check(4, "dispense", wells_source="vlm-discs"),
                ],
            }
        ],
        "fault_rows": [
            {
                "trial": 0,
                "fault": {"kind": "dry_aspirate", "step": 2},
                "fault_caught": True,
                "trial_success": True,
                "correct_steps": 17,
                "total_steps": 17,
                "collisions": 0,
                "false_alarms": 0,
                "wells_read": [6, 6],
                "reflection": {"real_recoveries": 1, "false_alarm_retries": 0, "retries": 1, "halts": 0},
                "checks": [
                    _check(2, "aspirate", attempt=0, passed=False, reasons=["no tip on the pipette"]),
                    _check(2, "aspirate", attempt=1, passed=True),
                    _check(4, "dispense", wells_source="wrist-colour-crosscheck (no VLM disc on a well)"),
                ],
            }
        ],
    }
    in_path = tmp_path / "reflect_eval.json"
    raw_before = json.dumps(payload, indent=2)
    in_path.write_text(raw_before, encoding="utf-8")

    json_out = tmp_path / "out" / "metrics.json"
    md_out = tmp_path / "out" / "metrics.md"
    rc = rm.main(["--input", str(in_path), "--json-out", str(json_out), "--md-out", str(md_out)])
    assert rc == 0
    assert in_path.read_text(encoding="utf-8") == raw_before

    metrics = json.loads(json_out.read_text(encoding="utf-8"))
    assert metrics["nominal"]["real_recoveries"] == 0
    assert metrics["nominal"]["false_alarm_retries"] == 1
    assert metrics["faults"]["caught_first_check"]["k"] == 1
    assert metrics["faults"]["caught_with_matching_reason"]["k"] == 0

    md_text = md_out.read_text(encoding="utf-8")
    assert "Caught with matching reason" in md_text
    assert "Well Reads by Source" in md_text
    assert "not independent" in md_text


def test_reflect_eval_summarise_emits_v2_fields():
    provider = SimpleNamespace(name="ollama", model="test-llm")
    vlm = SimpleNamespace(name="gemini", models=["gemini-3.5-flash-lite"], calls={"gemini-3.5-flash-lite": 5}, retries=1)
    nominal_rows = [
        {
            "trial": 0,
            "fault": None,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "peak_force_n": 3.1,
            "vlm_error_mm": {"plate": 0.5},
            "wells_read": [6, 6],
            "reflection": {"real_recoveries": 0, "false_alarm_retries": 1, "halts": 0},
            "checks": [
                _check(2, "aspirate", attempt=0, passed=False, reasons=["tip is empty after aspirate"]),
                _check(2, "aspirate", attempt=1, passed=True),
                _check(4, "dispense", wells_source="vlm-discs", wells_read=[6, 6]),
            ],
        }
    ]
    fault_rows = [
        {
            "trial": 0,
            "fault": {"kind": "tip_miss", "step": 0},
            "fault_caught": True,
            "fault_caught_with_matching_reason": True,
            "trial_success": True,
            "correct_steps": 17,
            "total_steps": 17,
            "collisions": 0,
            "false_alarms": 0,
            "wells_read": [6, 6],
            "reflection": {"real_recoveries": 1, "false_alarm_retries": 0, "retries": 1, "halts": 0},
            "checks": [
                _check(0, "pick_tip", attempt=0, passed=False, reasons=["no tip on the pipette"]),
                _check(0, "pick_tip", attempt=1, passed=True),
                _check(4, "dispense", wells_source="offline-stub", fallback=True, model="offline-stub (fallback)", wells_read=[6, 6]),
            ],
        }
    ]
    report = reflect_eval._summarise(
        nominal_rows,
        fault_rows,
        provider,
        vlm,
        seed=0,
        amplitude_m=0.012,
        max_retries=2,
        wall_s=10.0,
        git_sha="deadbee",
        started_at="2026-12-14T10:00:00Z",
        finished_at="2026-12-14T10:05:00Z",
        resume_history=[{"git_sha": "deadbee", "started_at": "2026-12-14T10:00:00Z", "finished_at": "2026-12-14T10:05:00Z"}],
    )
    assert report["git_sha"] == "deadbee"
    assert report["started_at"] == "2026-12-14T10:00:00Z"
    assert report["finished_at"] == "2026-12-14T10:05:00Z"
    assert "recoveries_by_reflection" not in report["nominal"]
    assert "recoveries_by_reflection" not in report["faults"]
    assert report["nominal"]["real_recoveries"] == 0
    assert report["nominal"]["false_alarm_retries"] == 1
    assert report["nominal"]["steps"]["independent"] is False
    assert report["faults"]["real_recoveries"] == 1
    assert report["faults"]["caught_with_matching_reason"]["k"] == 1
    assert report["faults"]["by_kind"]["tip_miss"]["caught_with_matching_reason"]["k"] == 1
    assert report["wrist_checks"]["stub_checks"] == 1
    assert report["well_reads_combined"]["by_source"]["offline-stub"]["dispense_checks"] == 1
