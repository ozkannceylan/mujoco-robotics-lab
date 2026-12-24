"""Rebuild honest v2 reflection-eval metrics from existing trial rows (no API calls).

Shared aggregation helpers are also imported by ``rfe_pipette.reflect_eval`` so future
eval runs emit the same fields directly:

* F: real recoveries vs false-alarm retries (nominal and fault blocks separately)
* G: offline-stub fallback checks counted separately, live-only trial/check rates,
     and per-model / per-tier (flash vs flash-lite vs stub) check counts
* H: ``caught_with_matching_reason`` per fault kind and total alongside plain caught
* I: well reads split by ``wells_source`` (``vlm-discs``, ``wrist-colour-crosscheck``,
     ``offline-stub`` detected via ``fallback`` on legacy rows); per-trial rates first;
     clustered sub-trial CIs omitted and labelled not independent
* J: provenance (``git_sha``, run timestamps / log segments, and rebuild timestamp)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from rfe_pipette.stats import rate

FAULT_KINDS: tuple[str, ...] = ("tip_miss", "dry_aspirate", "dispense_high")
CANONICAL_WELL_SOURCES: tuple[str, ...] = (
    "vlm-discs",
    "wrist-colour-crosscheck",
    "offline-stub",
)

_COMMIT_RE = re.compile(r"^commit\s+([0-9a-f]{7,40})\b", re.IGNORECASE)
_STEP_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(.*)$")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def current_git_sha(cwd: Path | None = None) -> str:
    """Return short HEAD git SHA, or ``'unknown'`` when unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = (proc.stdout or "").strip()
    if proc.returncode == 0 and sha:
        return sha
    return "unknown"


def is_stub_check(check: dict) -> bool:
    """Return True if a wrist-check record came from the offline-stub fallback."""
    if bool(check.get("fallback")):
        return True
    model = str(check.get("model") or "").lower()
    return "offline-stub" in model or "(fallback)" in model


def trial_used_stub(row: dict) -> bool:
    """Return True if any wrist check in ``row`` used the offline-stub fallback."""
    checks = row.get("checks") or []
    if checks:
        return any(is_stub_check(c) for c in checks)
    refl = row.get("reflection") or {}
    if int(refl.get("fallback_checks", 0)) > 0:
        return True
    for name, count in (refl.get("models") or {}).items():
        if int(count) > 0 and ("offline-stub" in str(name).lower() or "(fallback)" in str(name).lower()):
            return True
    return False


def model_tier(model_name: str, *, fallback: bool = False) -> str:
    """Bucket a wrist-check model name into ``flash``, ``flash-lite``, ``offline-stub``, etc."""
    low = str(model_name or "").lower()
    if fallback or "offline-stub" in low or "(fallback)" in low or low == "stub":
        return "offline-stub"
    if "flash-lite" in low:
        return "flash-lite"
    if "flash" in low:
        return "flash"
    if "pro" in low:
        return "pro"
    return "other"


def canonical_wells_source(check: dict) -> str:
    """Normalize ``wells_source`` into ``vlm-discs``, ``wrist-colour-crosscheck``, or ``offline-stub``.

    Legacy rows stamped ``wells_source="vlm-discs"`` even on offline-stub fallbacks;
    ``is_stub_check(check)`` takes precedence so those are counted under ``offline-stub``.
    """
    if is_stub_check(check):
        return "offline-stub"
    raw = str(check.get("wells_source") or "").strip().lower()
    if raw.startswith("offline-stub") or "stub" in raw:
        return "offline-stub"
    if raw.startswith("wrist-colour-crosscheck") or "colour" in raw or "color" in raw:
        return "wrist-colour-crosscheck"
    if raw.startswith("vlm-discs") or raw == "vlm":
        return "vlm-discs"
    return raw or "unknown"


def reason_matches_fault(fault_kind: str, reasons: Iterable[str]) -> bool:
    """Return True when at least one failure reason matches the injected ``fault_kind``."""
    lowered = [str(r).strip().lower() for r in reasons]
    if fault_kind == "tip_miss":
        return any("no tip on the pipette" in r for r in lowered)
    if fault_kind == "dry_aspirate":
        return any("tip is empty after aspirate" in r for r in lowered)
    if fault_kind == "dispense_high":
        return any(
            ("tip still holds liquid after dispense" in r)
            or (r.startswith("well ") and "shows no liquid" in r)
            for r in lowered
        )
    return False


def fault_caught_with_matching_reason(row: dict) -> bool:
    """Return True if the injected fault was caught on attempt 0 for a matching reason."""
    fault = row.get("fault")
    if not isinstance(fault, dict):
        return False
    kind = fault.get("kind")
    step = fault.get("step")
    checks = row.get("checks") or []
    if kind and step is not None and checks:
        first = next((c for c in checks if c.get("step") == step and c.get("attempt", 0) == 0), None)
        if first is None or bool(first.get("passed")):
            return False
        return reason_matches_fault(str(kind), first.get("reasons") or [])
    return bool(row.get("fault_caught_with_matching_reason", False))


def row_recovery_counts(row: dict) -> tuple[int, int]:
    """Return ``(real_recoveries, false_alarm_retries)`` for a trial row.

    Prefers stored ``real_recoveries`` and ``false_alarm_retries`` (on the row or inside
    ``row["reflection"]``) and derives them from ``row["checks"]`` when absent.
    """
    if "real_recoveries" in row and "false_alarm_retries" in row:
        return int(row["real_recoveries"]), int(row["false_alarm_retries"])
    refl = row.get("reflection") or {}
    if "real_recoveries" in refl and "false_alarm_retries" in refl:
        return int(refl["real_recoveries"]), int(refl["false_alarm_retries"])

    fault = row.get("fault")
    fault_step = fault.get("step") if isinstance(fault, dict) else None
    real = 0
    false_alarm = 0
    open_step = None
    open_real = False
    for check in row.get("checks") or []:
        step = check.get("step")
        passed = bool(check.get("passed"))
        if passed:
            if open_step == step:
                if open_real:
                    real += 1
                else:
                    false_alarm += 1
                open_step = None
                open_real = False
        else:
            is_real_fault_check = fault_step is not None and step == fault_step and check.get("attempt", 0) == 0
            if open_step != step:
                open_step = step
                open_real = is_real_fault_check
            elif is_real_fault_check:
                open_real = True
    return real, false_alarm


def clustered_rate(successes: int, total: int, *, unit: str, cluster_unit: str = "trial") -> dict:
    """Rate dict for sub-trial observations clustered within trials (binomial CI omitted)."""
    return {
        "k": int(successes),
        "n": int(total),
        "rate": round(successes / total, 4) if total else 0.0,
        "ci95": None,
        "independent": False,
        "note": f"{unit} are clustered within {cluster_unit}s (not independent); binomial CI omitted",
    }


def summarise_models_and_stubs(rows: list[dict]) -> dict:
    """Count wrist checks by exact model, model tier (flash / flash-lite / stub), and stub usage."""
    by_model: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    live_checks = 0
    stub_checks = 0
    stub_trial_indices: list[int] = []

    for row in rows:
        if trial_used_stub(row):
            stub_trial_indices.append(row.get("trial"))
        checks = row.get("checks") or []
        if checks:
            for check in checks:
                stub = is_stub_check(check)
                name = str(check.get("model") or ("offline-stub (fallback)" if stub else "unknown"))
                by_model[name] = by_model.get(name, 0) + 1
                tier = model_tier(name, fallback=stub)
                by_tier[tier] = by_tier.get(tier, 0) + 1
                if stub:
                    stub_checks += 1
                else:
                    live_checks += 1
        else:
            refl = row.get("reflection") or {}
            models_map = refl.get("models") or {}
            stub_from_models = 0
            for name, raw_count in models_map.items():
                count = int(raw_count)
                if count <= 0:
                    continue
                by_model[name] = by_model.get(name, 0) + count
                stub = "offline-stub" in str(name).lower() or "(fallback)" in str(name).lower()
                tier = model_tier(str(name), fallback=stub)
                by_tier[tier] = by_tier.get(tier, 0) + count
                if stub:
                    stub_checks += count
                    stub_from_models += count
                else:
                    live_checks += count
            extra_stub = max(0, int(refl.get("fallback_checks", 0)) - stub_from_models)
            if extra_stub > 0:
                by_model["offline-stub (fallback)"] = by_model.get("offline-stub (fallback)", 0) + extra_stub
                by_tier["offline-stub"] = by_tier.get("offline-stub", 0) + extra_stub
                stub_checks += extra_stub

    total_checks = live_checks + stub_checks
    ordered_models = dict(sorted(by_model.items(), key=lambda kv: (-kv[1], kv[0])))
    tier_order = ("flash", "flash-lite", "offline-stub", "pro", "other")
    ordered_tiers = {t: by_tier[t] for t in tier_order if by_tier.get(t, 0) > 0}
    live_share_by_tier = {
        t: round(by_tier[t] / live_checks, 4)
        for t in ("flash", "flash-lite", "pro", "other")
        if live_checks and by_tier.get(t, 0) > 0
    }
    return {
        "total_checks": total_checks,
        "live_checks": live_checks,
        "stub_checks": stub_checks,
        "by_model": ordered_models,
        "by_tier": ordered_tiers,
        "live_share_by_tier": live_share_by_tier,
        "total_trials": len(rows),
        "live_only_trials": len(rows) - len(stub_trial_indices),
        "stub_trials": len(stub_trial_indices),
        "stub_trial_indices": stub_trial_indices,
    }


def _row_wells_read_pair(row: dict) -> tuple[int, int]:
    raw = row.get("wells_read")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return int(raw[0]), int(raw[1])
    return 0, 0


def summarise_well_reads(rows: list[dict]) -> dict:
    """Split dispense-check well reads by canonical ``wells_source``."""
    disp_counts: dict[str, int] = {src: 0 for src in CANONICAL_WELL_SOURCES}
    well_ok: dict[str, int] = {src: 0 for src in CANONICAL_WELL_SOURCES}
    well_n: dict[str, int] = {src: 0 for src in CANONICAL_WELL_SOURCES}
    exact_well_counts = True
    total_ok = 0
    total_n = 0

    def _ensure(src: str) -> None:
        if src not in disp_counts:
            disp_counts[src] = 0
            well_ok[src] = 0
            well_n[src] = 0

    for row in rows:
        disp = [c for c in (row.get("checks") or []) if c.get("op") == "dispense"]
        row_ok, row_n = _row_wells_read_pair(row)

        if disp and all(
            isinstance(c.get("wells_read"), (list, tuple)) and len(c["wells_read"]) == 2
            for c in disp
        ):
            for c in disp:
                src = canonical_wells_source(c)
                _ensure(src)
                c_ok, c_n = int(c["wells_read"][0]), int(c["wells_read"][1])
                disp_counts[src] += 1
                well_ok[src] += c_ok
                well_n[src] += c_n
                total_ok += c_ok
                total_n += c_n
            continue

        total_ok += row_ok
        total_n += row_n
        if not disp:
            if row_n > 0:
                _ensure("unknown")
                well_ok["unknown"] += row_ok
                well_n["unknown"] += row_n
            continue

        sources = [canonical_wells_source(c) for c in disp]
        for src in sources:
            _ensure(src)
            disp_counts[src] += 1

        unique_sources = set(sources)
        if len(unique_sources) == 1:
            src = next(iter(unique_sources))
            well_ok[src] += row_ok
            well_n[src] += row_n
        elif row_n == 0:
            pass
        elif row_n % len(disp) == 0:
            per_check = row_n // len(disp)
            if row_ok == row_n:
                for src in sources:
                    well_ok[src] += per_check
                    well_n[src] += per_check
            else:
                per_check_errs = [
                    sum(1 for r in (c.get("reasons") or []) if str(r).strip().lower().startswith("well "))
                    for c in disp
                ]
                if sum(per_check_errs) == (row_n - row_ok) and all(e <= per_check for e in per_check_errs):
                    for src, err in zip(sources, per_check_errs):
                        well_ok[src] += per_check - err
                        well_n[src] += per_check
                else:
                    exact_well_counts = False
        else:
            exact_well_counts = False

    total_disp = sum(disp_counts.values())
    by_source: dict[str, dict] = {}
    for src, d_cnt in disp_counts.items():
        if src not in CANONICAL_WELL_SOURCES and d_cnt == 0 and well_n[src] == 0:
            continue
        by_source[src] = {
            "dispense_checks": d_cnt,
            "dispense_check_share": round(d_cnt / total_disp, 4) if total_disp else 0.0,
            "well_reads": (
                clustered_rate(well_ok[src], well_n[src], unit="well reads")
                if exact_well_counts
                else None
            ),
        }

    vlm_disp = disp_counts.get("vlm-discs", 0)
    non_vlm_disp = total_disp - vlm_disp
    return {
        "total_dispense_checks": total_disp,
        "total_well_reads": clustered_rate(total_ok, total_n, unit="well reads"),
        "non_vlm_dispense_checks": non_vlm_disp,
        "non_vlm_dispense_share": round(non_vlm_disp / total_disp, 4) if total_disp else 0.0,
        "by_source": by_source,
    }


def _row_false_alarm_check_counts(row: dict) -> tuple[int, int, int, int]:
    """Return ``(fa_all, checks_all, fa_live, checks_live)`` for a nominal trial row."""
    checks = row.get("checks") or []
    if checks:
        fa_all = sum(1 for c in checks if not bool(c.get("passed")))
        live = [c for c in checks if not is_stub_check(c)]
        fa_live = sum(1 for c in live if not bool(c.get("passed")))
        return fa_all, len(checks), fa_live, len(live)
    refl = row.get("reflection") or {}
    checks_all = int(refl.get("checks", 0))
    fa_all = int(refl.get("check_failures", 0))
    stub_n = int(refl.get("fallback_checks", 0))
    checks_live = max(0, checks_all - stub_n)
    return fa_all, checks_all, min(fa_all, checks_live), checks_live


def summarise_nominal(nominal_rows: list[dict]) -> dict:
    """Summarise the nominal trial block with per-trial rates first."""
    live_rows = [r for r in nominal_rows if not trial_used_stub(r)]
    models_info = summarise_models_and_stubs(nominal_rows)
    wells_info = summarise_well_reads(nominal_rows)

    all_ok_k = sum(1 for r in nominal_rows if bool(r.get("trial_success")))
    live_ok_k = sum(1 for r in live_rows if bool(r.get("trial_success")))
    halted_k = sum(1 for r in nominal_rows if int((r.get("reflection") or {}).get("halts", 0)) > 0)
    halted_live_k = sum(1 for r in live_rows if int((r.get("reflection") or {}).get("halts", 0)) > 0)

    fa_all = checks_all = fa_live = checks_live = 0
    fa_trials = 0
    for r in nominal_rows:
        r_fa, r_c, r_fa_l, r_c_l = _row_false_alarm_check_counts(r)
        fa_all += r_fa
        checks_all += r_c
        fa_live += r_fa_l
        checks_live += r_c_l
        if r_fa > 0:
            fa_trials += 1

    fa_live_trials_checks = live_trials_checks_n = fa_live_trials_n = 0
    for r in live_rows:
        r_fa, r_c, _, _ = _row_false_alarm_check_counts(r)
        fa_live_trials_checks += r_fa
        live_trials_checks_n += r_c
        if r_fa > 0:
            fa_live_trials_n += 1

    real_rec = 0
    fa_ret = 0
    for r in nominal_rows:
        rr, far = row_recovery_counts(r)
        real_rec += rr
        fa_ret += far

    steps_k = sum(int(r.get("correct_steps", 0)) for r in nominal_rows)
    steps_n = sum(int(r.get("total_steps", 0)) for r in nominal_rows)
    live_steps_k = sum(int(r.get("correct_steps", 0)) for r in live_rows)
    live_steps_n = sum(int(r.get("total_steps", 0)) for r in live_rows)

    plate_errs = [
        float(r["vlm_error_mm"]["plate"])
        for r in nominal_rows
        if isinstance(r.get("vlm_error_mm"), dict) and "plate" in r["vlm_error_mm"]
    ]

    return {
        # Per-trial rates first (independent trials -> exact Clopper-Pearson 95% CIs)
        "trials": rate(all_ok_k, len(nominal_rows)),
        "trials_live_only": rate(live_ok_k, len(live_rows)),
        "trials_halted": rate(halted_k, len(nominal_rows)),
        "trials_halted_live_only": rate(halted_live_k, len(live_rows)),
        "trials_with_false_alarm": rate(fa_trials, len(nominal_rows)),
        "trials_with_false_alarm_live_only": rate(fa_live_trials_n, len(live_rows)),
        # Honest recovery split (Fix F)
        "real_recoveries": real_rec,
        "false_alarm_retries": fa_ret,
        "halts": sum(int((r.get("reflection") or {}).get("halts", 0)) for r in nominal_rows),
        # Checks, stubs, and models (Fix G)
        "checks": checks_all,
        "live_checks": checks_live,
        "stub_checks": models_info["stub_checks"],
        "stub_trial_indices": models_info["stub_trial_indices"],
        "false_alarm_checks": clustered_rate(fa_all, checks_all, unit="checks"),
        "false_alarm_checks_live_only": clustered_rate(fa_live, checks_live, unit="live checks"),
        "false_alarm_checks_live_only_trials": clustered_rate(
            fa_live_trials_checks, live_trials_checks_n, unit="checks in live-only trials"
        ),
        "checks_by_model": models_info["by_model"],
        "checks_by_tier": models_info["by_tier"],
        # Clustered step rates (Fix I)
        "steps": clustered_rate(steps_k, steps_n, unit="steps"),
        "steps_live_only_trials": clustered_rate(live_steps_k, live_steps_n, unit="steps"),
        # Well reads split by source (Fix I)
        "well_reads": wells_info,
        "collisions": sum(int(r.get("collisions", 0)) for r in nominal_rows),
        "peak_force_n": max((float(r.get("peak_force_n", 0.0)) for r in nominal_rows), default=0.0),
        "vlm_plate_error_mm_mean": round(sum(plate_errs) / len(plate_errs), 2) if plate_errs else None,
    }


def summarise_faults(fault_rows: list[dict], *, fault_kinds: Iterable[str] = FAULT_KINDS) -> dict:
    """Summarise the induced-fault block with per-trial rates and matching-reason catch rate."""
    live_rows = [r for r in fault_rows if not trial_used_stub(r)]
    models_info = summarise_models_and_stubs(fault_rows)
    wells_info = summarise_well_reads(fault_rows)

    caught_k = sum(1 for r in fault_rows if bool(r.get("fault_caught")))
    caught_match_k = sum(1 for r in fault_rows if fault_caught_with_matching_reason(r))
    recovered_k = sum(1 for r in fault_rows if bool(r.get("trial_success")))

    caught_live_k = sum(1 for r in live_rows if bool(r.get("fault_caught")))
    caught_match_live_k = sum(1 for r in live_rows if fault_caught_with_matching_reason(r))
    recovered_live_k = sum(1 for r in live_rows if bool(r.get("trial_success")))

    ordered_kinds = list(fault_kinds)
    for r in fault_rows:
        kind = (r.get("fault") or {}).get("kind") if isinstance(r.get("fault"), dict) else None
        if kind and kind not in ordered_kinds:
            ordered_kinds.append(kind)

    by_kind: dict[str, dict] = {}
    for kind in ordered_kinds:
        rows = [
            r
            for r in fault_rows
            if isinstance(r.get("fault"), dict) and r["fault"].get("kind") == kind
        ]
        by_kind[kind] = {
            "caught": rate(sum(1 for r in rows if bool(r.get("fault_caught"))), len(rows)),
            "caught_with_matching_reason": rate(
                sum(1 for r in rows if fault_caught_with_matching_reason(r)), len(rows)
            ),
            "recovered": rate(sum(1 for r in rows if bool(r.get("trial_success"))), len(rows)),
        }

    real_rec = 0
    fa_ret = 0
    for r in fault_rows:
        rr, far = row_recovery_counts(r)
        real_rec += rr
        fa_ret += far

    fault_steps_k = sum(int(r.get("correct_steps", 0)) for r in fault_rows)
    fault_steps_n = sum(int(r.get("total_steps", 0)) for r in fault_rows)

    return {
        "injected": len(fault_rows),
        "injected_live_only": len(live_rows),
        # Per-trial rates first (independent trials -> exact Clopper-Pearson 95% CIs)
        "caught_first_check": rate(caught_k, len(fault_rows)),
        "caught_with_matching_reason": rate(caught_match_k, len(fault_rows)),
        "recovered_trials": rate(recovered_k, len(fault_rows)),
        "caught_first_check_live_only": rate(caught_live_k, len(live_rows)),
        "caught_with_matching_reason_live_only": rate(caught_match_live_k, len(live_rows)),
        "recovered_trials_live_only": rate(recovered_live_k, len(live_rows)),
        "by_kind": by_kind,
        # Honest recovery split (Fix F)
        "real_recoveries": real_rec,
        "false_alarm_retries": fa_ret,
        "retries": sum(int((r.get("reflection") or {}).get("retries", 0)) for r in fault_rows),
        "halts": sum(int((r.get("reflection") or {}).get("halts", 0)) for r in fault_rows),
        "false_alarms_in_fault_trials": sum(int(r.get("false_alarms", 0)) for r in fault_rows),
        # Checks, stubs, and models (Fix G)
        "checks": models_info["total_checks"],
        "live_checks": models_info["live_checks"],
        "stub_checks": models_info["stub_checks"],
        "stub_trial_indices": models_info["stub_trial_indices"],
        "checks_by_model": models_info["by_model"],
        "checks_by_tier": models_info["by_tier"],
        # Clustered step rate (Fix I)
        "steps": clustered_rate(fault_steps_k, fault_steps_n, unit="steps"),
        # Well reads split by source (Fix I)
        "well_reads": wells_info,
        "collisions": sum(int(r.get("collisions", 0)) for r in fault_rows),
    }


def _parse_run_log(log_path: Path) -> dict | None:
    """Extract commit SHA and step-4 reflection-eval timestamps from a run log."""
    if not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    commit_sha: str | None = None
    eval_start: str | None = None
    eval_end: str | None = None
    eval_exit: int | None = None

    lines = text.splitlines()
    for idx, line in enumerate(lines):
        m_commit = _COMMIT_RE.match(line.strip())
        if m_commit and commit_sha is None:
            commit_sha = m_commit.group(1)
        m_step = _STEP_LINE_RE.match(line.strip())
        if m_step and "live reflection eval" in m_step.group(2).lower():
            eval_start = m_step.group(1).strip()
            for nxt in lines[idx + 1 : idx + 4]:
                m_nxt = _STEP_LINE_RE.match(nxt.strip())
                if m_nxt and m_nxt.group(2).strip().startswith("exit "):
                    eval_end = m_nxt.group(1).strip()
                    try:
                        eval_exit = int(m_nxt.group(2).strip().split()[1])
                    except (IndexError, ValueError):
                        eval_exit = None
                    break

    if commit_sha is None and eval_start is None:
        return None
    return {
        "log": log_path.name,
        "git_sha": commit_sha,
        "started_at": eval_start,
        "finished_at": eval_end,
        "exit": eval_exit,
    }


def detect_provenance(
    source_data: dict,
    *,
    source_path: Path | None = None,
    rebuilt_at: str | None = None,
) -> dict:
    """Resolve ``git_sha``, run timestamps, log segments, and rebuild timestamp (Fix J)."""
    rebuilt_ts = rebuilt_at or utc_now_iso()
    git_sha = source_data.get("git_sha") or (source_data.get("provenance") or {}).get("git_sha")
    started_at = source_data.get("started_at")
    finished_at = source_data.get("finished_at")
    run_segments: list[dict] = list(source_data.get("resume_history") or [])
    source_mtime_utc: str | None = None

    if source_path is not None and source_path.is_file():
        source_mtime_utc = datetime.fromtimestamp(
            source_path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    if source_path is not None:
        parent = source_path.parent
        # Check run logs in chronological order; reflect_eval.log is also checked if present.
        log_candidates = [parent / "run.log", parent / "run_12dec.out", parent / "reflect_eval.log"]
        parsed_logs: list[dict] = []
        for candidate in log_candidates:
            parsed = _parse_run_log(candidate)
            if parsed is not None:
                parsed_logs.append(parsed)

        if not git_sha:
            # Prefer run_12dec.out / reflect_eval.log, then run.log
            preferred = [p for p in parsed_logs if p["log"] in ("run_12dec.out", "reflect_eval.log") and p["git_sha"]]
            fallback_logs = [p for p in parsed_logs if p["git_sha"]]
            chosen = (preferred or fallback_logs)
            if chosen:
                git_sha = f"{chosen[0]['git_sha']} (from run log)"

        if not run_segments:
            run_segments = [p for p in parsed_logs if p.get("started_at") or p.get("finished_at")]
        if not started_at and run_segments:
            first_seg = next((s for s in run_segments if s.get("started_at")), None)
            if first_seg is not None:
                started_at = f"{first_seg['started_at']} (from {first_seg['log']})"
        if not finished_at and run_segments:
            last_seg = next((s for s in reversed(run_segments) if s.get("finished_at")), None)
            if last_seg is not None:
                finished_at = f"{last_seg['finished_at']} (from {last_seg['log']})"

    if not git_sha:
        git_sha = "unknown"

    return {
        "git_sha": str(git_sha),
        "source_file": str(source_path) if source_path is not None else None,
        "source_file_mtime_utc": source_mtime_utc,
        "started_at": started_at,
        "finished_at": finished_at,
        "run_segments": run_segments,
        "rebuilt_at": rebuilt_ts,
    }


def rebuild_metrics(
    source_data: dict,
    *,
    source_path: Path | None = None,
    rebuilt_at: str | None = None,
) -> dict:
    """Build the complete v2 metrics summary from an existing ``reflect_eval.json`` payload."""
    nominal_rows = list(source_data.get("nominal_rows") or [])
    fault_rows = list(source_data.get("fault_rows") or [])
    all_rows = nominal_rows + fault_rows

    return {
        "provenance": detect_provenance(source_data, source_path=source_path, rebuilt_at=rebuilt_at),
        "mode": source_data.get("mode", "live"),
        "llm": source_data.get("llm", {}),
        "vlm": source_data.get("vlm", {}),
        "seed": source_data.get("seed"),
        "position_noise_half_width_m": source_data.get("position_noise_half_width_m"),
        "max_retries": source_data.get("max_retries"),
        "wall_s_reported": source_data.get("wall_s"),
        "wrist_checks": summarise_models_and_stubs(all_rows),
        "well_reads_combined": summarise_well_reads(all_rows),
        "nominal": summarise_nominal(nominal_rows),
        "faults": summarise_faults(fault_rows),
    }


def _fmt_rate(r: dict) -> str:
    pct = f"{r['rate'] * 100:.1f}%"
    ci = r.get("ci95")
    if ci is not None:
        return f"{r['k']}/{r['n']} ({pct}, 95% CI [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%])"
    return f"{r['k']}/{r['n']} ({pct}; not independent, CI omitted)"


def _plural(n: int, singular: str, plural: str | None = None) -> str:
    word = singular if n == 1 else (plural or f"{singular}s")
    return f"{n} {word}"


def render_markdown(metrics: dict) -> str:
    """Render a concise Markdown report from ``rebuild_metrics()`` output."""
    prov = metrics["provenance"]
    nom = metrics["nominal"]
    flt = metrics["faults"]
    wc = metrics["wrist_checks"]
    w_comb = metrics["well_reads_combined"]
    llm = metrics.get("llm") or {}
    vlm = metrics.get("vlm") or {}

    lines = [
        "# Reflection Eval v2 Metrics (Rebuilt from Existing Trial Rows)",
        "",
        "## Provenance",
        "",
        f"- **Code `git_sha`:** `{prov['git_sha']}`",
        f"- **Source file:** `{prov['source_file'] or 'in-memory'}` (unchanged)",
        f"- **Started:** `{prov['started_at'] or 'unknown'}`",
        f"- **Finished:** `{prov['finished_at'] or 'unknown'}`",
        f"- **Source mtime (UTC):** `{prov['source_file_mtime_utc'] or 'unknown'}`",
        f"- **Rebuilt at (UTC):** `{prov['rebuilt_at']}`",
        f"- **LLM:** `{llm.get('provider', '?')}` / `{llm.get('model', '?')}`",
        f"- **VLM provider:** `{vlm.get('provider', '?')}`",
    ]
    if prov.get("run_segments"):
        lines.append("- **Run segments:**")
        for seg in prov["run_segments"]:
            lines.append(
                f"  - `{seg.get('log', '?')}` (commit `{seg.get('git_sha') or '?'}`): "
                f"`{seg.get('started_at') or '?'}` → `{seg.get('finished_at') or '?'}` "
                f"(exit `{seg.get('exit')}`)"
            )

    lines += [
        "",
        "> Note: Per-trial rates are listed first with exact Clopper-Pearson 95% CIs. "
        "Step-level, check-level, and well-level observations are clustered within trials "
        "(not independent), so binomial CIs are omitted.",
        "",
        "## Nominal Block (Per-Trial Rates First)",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Trials succeeded (all) | {_fmt_rate(nom['trials'])} |",
        f"| Trials succeeded (live-only, excl. stub trials {nom['stub_trial_indices']}) | {_fmt_rate(nom['trials_live_only'])} |",
        f"| Trials halted | {_fmt_rate(nom['trials_halted'])} |",
        f"| Trials with ≥1 false alarm | {_fmt_rate(nom['trials_with_false_alarm'])} |",
        f"| Real recoveries vs false-alarm retries | {nom['real_recoveries']} real / {nom['false_alarm_retries']} false-alarm retries ({_plural(nom['halts'], 'halt')}) |",
        f"| Wrist checks (live / offline-stub) | {nom['checks']} total ({nom['live_checks']} live, {nom['stub_checks']} stub) |",
        f"| False-alarm checks (all checks) | {_fmt_rate(nom['false_alarm_checks'])} |",
        f"| False-alarm checks (live checks only) | {_fmt_rate(nom['false_alarm_checks_live_only'])} |",
        f"| False-alarm checks (live-only trials) | {_fmt_rate(nom['false_alarm_checks_live_only_trials'])} |",
        f"| Steps completed (all trials) | {_fmt_rate(nom['steps'])} |",
        f"| Steps completed (live-only trials) | {_fmt_rate(nom['steps_live_only_trials'])} |",
        f"| Collisions / peak force | {nom['collisions']} / {nom['peak_force_n']} N |",
        f"| Mean VLM plate error | {nom['vlm_plate_error_mm_mean']} mm |",
        "",
        "## Induced-Fault Block (Per-Trial Rates First)",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Faults injected (live-only) | {flt['injected']} ({flt['injected_live_only']} live-only, {flt['stub_checks']} stub checks) |",
        f"| Caught on first check (any reason) | {_fmt_rate(flt['caught_first_check'])} |",
        f"| Caught with matching reason | {_fmt_rate(flt['caught_with_matching_reason'])} |",
        f"| Recovered trials | {_fmt_rate(flt['recovered_trials'])} |",
        f"| Real recoveries vs false-alarm retries | {flt['real_recoveries']} real / {flt['false_alarm_retries']} false-alarm retries ({_plural(flt['retries'], 'retry', 'retries')}, {_plural(flt['halts'], 'halt')}, {_plural(flt['false_alarms_in_fault_trials'], 'false alarm')}) |",
        f"| Steps completed | {_fmt_rate(flt['steps'])} |",
        f"| Collisions | {flt['collisions']} |",
        "",
        "### By Fault Kind",
        "",
        "| Fault Kind | Caught (any reason) | Caught (matching reason) | Recovered |",
        "|---|---|---|---|",
    ]
    for kind, stats in flt["by_kind"].items():
        lines.append(
            f"| `{kind}` | {_fmt_rate(stats['caught'])} | "
            f"{_fmt_rate(stats['caught_with_matching_reason'])} | {_fmt_rate(stats['recovered'])} |"
        )

    lines += [
        "",
        "## Wrist-Check Models & Stub Breakdown",
        "",
        f"Combined checks: **{wc['total_checks']}** (**{wc['live_checks']}** live, **{wc['stub_checks']}** offline-stub fallback across trials {wc['stub_trial_indices']}).",
        "",
        "| Tier | Combined | Share of Live | Nominal | Faults |",
        "|---|---:|---:|---:|---:|",
    ]
    for tier in ("flash", "flash-lite", "offline-stub", "pro", "other"):
        comb_n = wc["by_tier"].get(tier, 0)
        if comb_n == 0:
            continue
        live_share = wc["live_share_by_tier"].get(tier)
        share_str = f"{live_share * 100:.1f}%" if live_share is not None else "—"
        lines.append(
            f"| `{tier}` | {comb_n} | {share_str} | "
            f"{nom['checks_by_tier'].get(tier, 0)} | {flt['checks_by_tier'].get(tier, 0)} |"
        )

    lines += [
        "",
        "| Model | Combined | Nominal | Faults |",
        "|---|---:|---:|---:|",
    ]
    for model_name, count in wc["by_model"].items():
        lines.append(
            f"| `{model_name}` | {count} | "
            f"{nom['checks_by_model'].get(model_name, 0)} | {flt['checks_by_model'].get(model_name, 0)} |"
        )

    lines += [
        "",
        "## Well Reads by Source (`wells_source`)",
        "",
        "Legacy rows labeled offline-stub dispense checks as `vlm-discs`; those are re-classified under `offline-stub` via `fallback=true`.",
        "",
        "| Block | Source | Dispense Checks | Share | Well Reads (not independent) |",
        "|---|---|---:|---:|---|",
    ]
    for label, block_w in (("Nominal", nom["well_reads"]), ("Faults", flt["well_reads"]), ("Combined", w_comb)):
        for src, info in block_w["by_source"].items():
            wr = info["well_reads"]
            if wr is None:
                wr_str = "n/a"
            elif wr["n"] == 0:
                wr_str = "0/0 (—)"
            else:
                wr_str = f"{wr['k']}/{wr['n']} ({wr['rate'] * 100:.1f}%)"
            lines.append(
                f"| {label} | `{src}` | {info['dispense_checks']} | "
                f"{info['dispense_check_share'] * 100:.1f}% | {wr_str} |"
            )
        tot = block_w["total_well_reads"]
        lines.append(
            f"| **{label} total** | — | **{block_w['total_dispense_checks']}** | "
            f"**100.0%** | **{tot['k']}/{tot['n']} ({tot['rate'] * 100:.1f}%)** |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild v2 reflection-eval metrics JSON and Markdown from existing rows (offline)."
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        default=Path("results/brain_v2/reflect_eval.json"),
        help="Read-only path to existing reflect_eval.json",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("rfe_pipette/reports/reflect_eval_v2_metrics.json"),
        help="Destination path for rebuilt metrics JSON",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("rfe_pipette/reports/reflect_eval_v2_metrics.md"),
        help="Destination path for rebuilt metrics Markdown report",
    )
    args = parser.parse_args(argv)

    source_data = json.loads(args.input_path.read_text(encoding="utf-8"))
    metrics = rebuild_metrics(source_data, source_path=args.input_path)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(render_markdown(metrics), encoding="utf-8")

    print(f"wrote {args.json_out} and {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
