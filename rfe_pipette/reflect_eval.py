"""Live evaluation of the reflection loop, with Clopper-Pearson 95% intervals.

Two blocks, both with the live VLM looking at the Basler wrist camera:

* ``nominal``: N trials, labware moved by up to +-12 mm, live LLM plan and live VLM
  perception, the reflection loop on, no induced failure. Any failed check here is a
  false alarm.
* ``faults``: M trials, each with one induced failure (missed tip pick, aspirate with the
  tip out of the liquid, dispense held above the well), on one live LLM plan that the
  checker accepted. A fault is *caught* when the first check after it fails, and
  *recovered* when the run still ends with all steps and all volumes right.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from rfe_pipette.brain import _volumes_ok, perception_error_m, plan_with_retries
from rfe_pipette.checker import check_plan
from rfe_pipette.executor import FAULTS, run_trial
from rfe_pipette.protocol import load_protocol_text
from rfe_pipette.providers import select_provider
from rfe_pipette.reflection import Reflector
from rfe_pipette.rebuild_metrics import (
    current_git_sha,
    reason_matches_fault,
    summarise_faults,
    summarise_models_and_stubs,
    summarise_nominal,
    summarise_well_reads,
    utc_now_iso,
)
from rfe_pipette.scene import load_scene, randomize_labware, set_liquids, set_tip_visible
from rfe_pipette.vlm import origins_from_perception, perceive, select_vlm, sites_from_perception
from rfe_pipette.volumes import initial_state


def _prepare(model, data, vlm, seed, index, amplitude_m):
    rng = np.random.default_rng(seed + index * 1009)
    mujoco.mj_resetData(model, data)
    randomize_labware(model, rng, amplitude_m)
    set_tip_visible(model, False)
    set_liquids(model, initial_state()["wells"])
    mujoco.mj_forward(model, data)
    perception, _ = perceive(model, data, vlm, read_wells=False)
    return perception, perception_error_m(perception, model), rng


def _event_well_reading_score(event) -> tuple[int, int]:
    """Count ``(ok, total)`` non-hidden well reads for a single dispense check event."""
    ok = total = 0
    for name, seen in event.wells.items():
        if seen == "unseen":
            continue
        total += 1
        ok += int((seen == "filled") == (name in event.expected_filled))
    return ok, total


def _well_reading_score(reflector: Reflector) -> tuple[int, int]:
    """Wells read on dispense checks (not hidden) versus the plan's expected fill."""
    ok = total = 0
    for event in reflector.events:
        if event.op != "dispense":
            continue
        e_ok, e_total = _event_well_reading_score(event)
        ok += e_ok
        total += e_total
    return ok, total


def _check_record(event) -> dict:
    rec = {
        "step": event.index,
        "op": event.op,
        "attempt": event.attempt,
        "passed": event.passed,
        "reasons": event.reasons,
        "model": event.model,
        "fallback": event.fallback,
        "wells_source": event.wells_source,
        "second_look": event.confirmed_by_second_look,
    }
    if event.op == "dispense":
        rec["wells_read"] = list(_event_well_reading_score(event))
    return rec


def _trial_row(index, perception, errors, plan_attempt, trial, reflector, fault=None):
    summary = reflector.summary()
    row = {
        "trial": index,
        "fault": fault,
        "vlm_error_mm": {k: round(v * 1000.0, 2) for k, v in errors.items()},
        "llm_attempts": plan_attempt.attempts,
        "correct_steps": trial.correct_steps,
        "total_steps": trial.total_steps,
        "collisions": trial.collision_count,
        "peak_force_n": round(trial.peak_applied_force_n, 3),
        "volumes_ok": bool(_volumes_ok(trial)),
        "error": trial.error,
        "reflection": summary,
        "trial_success": bool(
            trial.error is None and trial.correct_steps == trial.total_steps and _volumes_ok(trial) and trial.collision_count == 0
        ),
        "checks": [_check_record(e) for e in reflector.events],
    }
    row["wells_read"] = _well_reading_score(reflector)
    return row


def run_reflect_eval(nominal: int = 20, faults: int = 12, seed: int = 0, amplitude_m: float = 0.012, max_retries: int = 2, checkpoint: Path | None = None) -> dict:
    provider = select_provider()
    vlm = select_vlm()
    if not vlm.live or provider.name in {"mock", "scripted"}:
        raise RuntimeError("reflect_eval needs a live LLM and a live VLM; refusing to run on a fallback")
    protocol = load_protocol_text()
    model, data = load_scene()
    started = time.perf_counter()
    git_sha = current_git_sha()
    session_started_at = utc_now_iso()
    started_at = session_started_at
    resume_history: list[dict] = []
    nominal_rows, reference_plan_obj = [], None
    fault_rows_done: list = []
    prior_vlm_calls: dict[str, int] = {}
    prior_vlm_retries = 0
    prior_elapsed_s = 0.0
    if checkpoint is not None and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        nominal_rows = saved.get("nominal_rows", [])
        fault_rows_done = saved.get("fault_rows", [])
        prior_vlm_calls = {str(k): int(v) for k, v in saved.get("vlm_calls", {}).items()}
        prior_vlm_retries = int(saved.get("vlm_retries", 0))
        prior_elapsed_s = float(saved.get("elapsed_s", 0.0))
        started_at = saved.get("started_at") or session_started_at
        resume_history = list(saved.get("resume_history", []))
        print(f"resuming: {len(nominal_rows)} nominal and {len(fault_rows_done)} fault trials already done", flush=True)

    def _merged_vlm_calls() -> dict[str, int]:
        merged = dict(prior_vlm_calls)
        for name, count in getattr(vlm, "calls", {}).items():
            merged[name] = merged.get(name, 0) + int(count)
        return merged

    def _total_vlm_retries() -> int:
        return prior_vlm_retries + int(getattr(vlm, "retries", 0))

    def _total_elapsed_s() -> float:
        return prior_elapsed_s + (time.perf_counter() - started)

    def _save():
        if checkpoint is not None:
            checkpoint.write_text(
                json.dumps(
                    {
                        "git_sha": git_sha,
                        "started_at": started_at,
                        "updated_at": utc_now_iso(),
                        "resume_history": resume_history,
                        "nominal_rows": nominal_rows,
                        "fault_rows": fault_rows_done,
                        "vlm_calls": _merged_vlm_calls(),
                        "vlm_retries": _total_vlm_retries(),
                        "elapsed_s": round(_total_elapsed_s(), 3),
                    },
                    indent=1,
                    default=list,
                )
            )

    for index in range(len(nominal_rows), nominal):
        perception, errors, _ = _prepare(model, data, vlm, seed, index, amplitude_m)
        sites, origins = sites_from_perception(perception), origins_from_perception(perception)

        def _check(candidate, s=sites, o=origins):
            return check_plan(candidate, model, data, sites=s, origins=o)

        attempt = plan_with_retries(protocol, provider, _check)
        if not attempt.ok or attempt.plan is None:
            nominal_rows.append({"trial": index, "trial_success": False, "error": "plan rejected", "fault": None,
                                 "correct_steps": 0, "total_steps": 0, "collisions": 0, "peak_force_n": 0.0,
                                 "volumes_ok": False, "reflection": {}, "checks": [], "wells_read": (0, 0),
                                 "vlm_error_mm": {k: round(v * 1000.0, 2) for k, v in errors.items()}, "llm_attempts": attempt.attempts})
            _save()
            continue
        reference_plan_obj = reference_plan_obj or attempt.plan
        reflector = Reflector(vlm, lambda p=perception: (p.plate.x_m, p.plate.y_m), max_retries=max_retries)
        trial = run_trial(attempt.plan, seed=seed, trial_index=index, amplitude_m=amplitude_m, model=model, data=data,
                          targets=sites, reflect=reflector, max_retries=max_retries)
        nominal_rows.append(_trial_row(index, perception, errors, attempt, trial, reflector))
        _save()
        print(f"nominal {index}: success={nominal_rows[-1]['trial_success']} checks={len(reflector.events)}", flush=True)

    fault_rows = fault_rows_done
    kinds = list(FAULTS)
    for index in range(len(fault_rows), faults):
        kind = kinds[index % len(kinds)]
        perception, errors, rng = _prepare(model, data, vlm, seed + 7919, index, amplitude_m)
        sites, origins = sites_from_perception(perception), origins_from_perception(perception)

        def _check(candidate, s=sites, o=origins):
            return check_plan(candidate, model, data, sites=s, origins=o)

        attempt = plan_with_retries(protocol, provider, _check)
        if not attempt.ok or attempt.plan is None:
            fault_rows.append({
                "trial": index, "trial_success": False, "error": "plan rejected",
                "fault": {"kind": kind, "step": None}, "fault_caught": False,
                "fault_caught_with_matching_reason": False, "false_alarms": 0,
                "correct_steps": 0, "total_steps": 0, "collisions": 0, "peak_force_n": 0.0,
                "volumes_ok": False, "reflection": {}, "checks": [], "wells_read": (0, 0),
                "vlm_error_mm": {k: round(v * 1000.0, 2) for k, v in errors.items()},
                "llm_attempts": attempt.attempts,
            })
            _save()
            print(f"fault {index} {kind}: plan rejected", flush=True)
            continue
        steps = attempt.plan["steps"]
        ops = FAULTS[kind][0]
        choices = [i for i, st in enumerate(steps) if st["op"] == ops]
        step_index = int(rng.choice(choices))
        reflector = Reflector(vlm, lambda p=perception: (p.plate.x_m, p.plate.y_m), max_retries=max_retries)
        trial = run_trial(attempt.plan, seed=seed + 7919, trial_index=index, amplitude_m=amplitude_m, model=model, data=data,
                          targets=sites, reflect=reflector, faults={step_index: kind}, max_retries=max_retries)
        row = _trial_row(index, perception, errors, attempt, trial, reflector, fault={"kind": kind, "step": step_index})
        first = next((e for e in reflector.events if e.index == step_index and e.attempt == 0), None)
        row["fault_caught"] = bool(first is not None and not first.passed)
        row["fault_caught_with_matching_reason"] = bool(
            first is not None and not first.passed and reason_matches_fault(kind, first.reasons)
        )
        row["false_alarms"] = sum(1 for e in reflector.events if not e.passed and e.index != step_index)
        fault_rows.append(row)
        _save()
        print(f"fault {index} {kind}@{step_index}: caught={row['fault_caught']} success={row['trial_success']}", flush=True)

    finished_at = utc_now_iso()
    resume_history.append(
        {"git_sha": git_sha, "started_at": session_started_at, "finished_at": finished_at}
    )
    return _summarise(
        nominal_rows,
        fault_rows,
        provider,
        vlm,
        seed,
        amplitude_m,
        max_retries,
        _total_elapsed_s(),
        vlm_calls=_merged_vlm_calls(),
        vlm_retries=_total_vlm_retries(),
        git_sha=git_sha,
        started_at=started_at,
        finished_at=finished_at,
        resume_history=resume_history,
    )


def _summarise(
    nominal_rows,
    fault_rows,
    provider,
    vlm,
    seed,
    amplitude_m,
    max_retries,
    wall_s,
    *,
    vlm_calls: dict[str, int] | None = None,
    vlm_retries: int | None = None,
    git_sha: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    resume_history: list[dict] | None = None,
) -> dict:
    all_rows = list(nominal_rows) + list(fault_rows)
    wrist_checks = summarise_models_and_stubs(all_rows)
    well_reads_combined = summarise_well_reads(all_rows)
    return {
        "mode": "live",
        "git_sha": git_sha or current_git_sha(),
        "started_at": started_at,
        "finished_at": finished_at,
        "resume_history": list(resume_history or []),
        "llm": {"provider": provider.name, "model": getattr(provider, "model", "")},
        "vlm": {
            "provider": vlm.name,
            "chain": getattr(vlm, "models", []),
            "calls_by_model": dict(getattr(vlm, "calls", {})) if vlm_calls is None else dict(vlm_calls),
            "retries": getattr(vlm, "retries", 0) if vlm_retries is None else int(vlm_retries),
        },
        "wrist_check_models": wrist_checks["by_model"],
        "wrist_checks": wrist_checks,
        "well_reads_combined": well_reads_combined,
        "seed": seed,
        "position_noise_half_width_m": amplitude_m,
        "max_retries": max_retries,
        "wall_s": round(wall_s, 1),
        "nominal": summarise_nominal(nominal_rows),
        "faults": summarise_faults(fault_rows, fault_kinds=tuple(FAULTS)),
        "nominal_rows": nominal_rows,
        "fault_rows": fault_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live reflection-loop evaluation")
    parser.add_argument("--nominal", type=int, default=20)
    parser.add_argument("--faults", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/brain_v2/reflect_eval.json"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="resume file for finished trials")
    args = parser.parse_args(argv)
    report = run_reflect_eval(nominal=args.nominal, faults=args.faults, seed=args.seed, checkpoint=args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=list) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_rows")}, indent=2, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
