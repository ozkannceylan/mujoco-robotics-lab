"""Live evaluation: the LLM compiles the plan and the VLM finds the labware.

Each trial moves the labware by up to ±``amplitude_m`` (same noise as
``evaluate.py``), lets the VLM look at the bench, asks the LLM for the plan,
runs the deterministic checker on the perceived poses, and executes the arm
on those perceived poses. Ground truth is read only afterwards to score the
vision error. Nothing here is cached, mocked, or replayed: with no live
provider the run says so and stops.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mujoco
import numpy as np

from rfe_pipette.brain import (
    _volumes_ok,
    perception_error_m,
    plan_with_retries,
    run_shift_recovery,
    well_accuracy,
    well_truth,
)
from rfe_pipette.checker import check_plan
from rfe_pipette.executor import run_trial
from rfe_pipette.protocol import load_protocol_text
from rfe_pipette.providers import select_provider
from rfe_pipette.scene import load_scene, randomize_labware, set_liquids, set_tip_visible
from rfe_pipette.vlm import origins_from_perception, perceive, select_vlm, sites_from_perception
from rfe_pipette.volumes import initial_state


def run_live_eval(
    trials: int = 20,
    seed: int = 0,
    amplitude_m: float = 0.012,
    provider=None,
    vlm=None,
) -> dict:
    chosen_provider = provider if provider is not None else select_provider()
    chosen_vlm = vlm if vlm is not None else select_vlm()
    if not chosen_vlm.live or chosen_provider.name in {"mock", "scripted"}:
        raise RuntimeError("live_eval needs a live LLM and a live VLM; refusing to run on a fallback")
    protocol = load_protocol_text()
    model, data = load_scene()
    rows = []
    for index in range(trials):
        rng = np.random.default_rng(seed + index * 1009)
        mujoco.mj_resetData(model, data)
        randomize_labware(model, rng, amplitude_m)
        set_tip_visible(model, False)
        set_liquids(model, initial_state()["wells"])
        mujoco.mj_forward(model, data)

        started = time.perf_counter()
        perception, _image = perceive(model, data, chosen_vlm, read_wells=False)
        vlm_s = time.perf_counter() - started
        errors = perception_error_m(perception, model)
        sites = sites_from_perception(perception)
        origins = origins_from_perception(perception)

        def _check(candidate, bound_sites=sites, bound_origins=origins):
            return check_plan(candidate, model, data, sites=bound_sites, origins=bound_origins)

        attempt = plan_with_retries(protocol, chosen_provider, _check)
        row = {
            "trial": index,
            "vlm_error_mm": {name: round(value * 1000.0, 2) for name, value in errors.items()},
            "vlm_model": getattr(chosen_vlm, "last_model", ""),
            "vlm_latency_s": round(vlm_s, 2),
            "llm_attempts": attempt.attempts,
            "llm_rejections": attempt.rejected,
            "llm_latency_s": round(attempt.latency_s, 2),
            "plan_ok": attempt.ok,
        }
        if not attempt.ok or attempt.plan is None:
            row.update(correct_steps=0, total_steps=0, collisions=0, peak_force_n=0.0, volumes_ok=False, error="plan rejected")
            rows.append(row)
            continue
        trial = run_trial(
            attempt.plan,
            seed=seed,
            trial_index=index,
            amplitude_m=amplitude_m,
            model=model,
            data=data,
            targets=sites,
        )
        row.update(
            correct_steps=trial.correct_steps,
            total_steps=trial.total_steps,
            collisions=trial.collision_count,
            peak_force_n=round(trial.peak_applied_force_n, 3),
            volumes_ok=bool(_volumes_ok(trial)),
            error=trial.error,
            failed_steps=[
                {"index": step.index, "label": step.label, "reason": step.reason}
                for step in trial.steps
                if not step.ok
            ],
        )
        rows.append(row)
    return _summarise(rows, chosen_provider, chosen_vlm, trials, seed, amplitude_m)


def _stat(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "max": 0.0}
    return {"mean": round(statistics.fmean(values), 2), "max": round(max(values), 2)}


def _summarise(rows, provider, vlm, trials, seed, amplitude_m) -> dict:
    total = sum(row["total_steps"] for row in rows)
    correct = sum(row["correct_steps"] for row in rows)
    return {
        "mode": "live",
        "llm": {"provider": provider.name, "model": getattr(provider, "model", "")},
        "vlm": {"provider": vlm.name, "models": getattr(vlm, "models", []), "retries": getattr(vlm, "retries", 0)},
        "trials": trials,
        "seed": seed,
        "position_noise_half_width_m": amplitude_m,
        "plans_accepted": sum(1 for row in rows if row["plan_ok"]),
        "llm_first_attempt_pass": sum(1 for row in rows if row["plan_ok"] and row["llm_attempts"] == 1),
        "llm_rejections": [reasons for row in rows for reasons in row["llm_rejections"]],
        "llm_latency_s": _stat([row["llm_latency_s"] for row in rows]),
        "vlm_latency_s": _stat([row["vlm_latency_s"] for row in rows]),
        "vlm_error_mm": {
            name: _stat([row["vlm_error_mm"][name] for row in rows])
            for name in ("plate", "rack", "reservoir")
        },
        "vlm_calls_by_model": dict(getattr(vlm, "calls", {})),
        "correct_steps": correct,
        "total_steps": total,
        "correct_step_share": (correct / total) if total else 0.0,
        "collision_count": sum(row["collisions"] for row in rows),
        "peak_applied_force_n": max((row["peak_force_n"] for row in rows), default=0.0),
        "trials_volumes_ok": sum(1 for row in rows if row["volumes_ok"]),
        "per_trial": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live LLM + VLM evaluation")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--shift-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/brain_live"))
    args = parser.parse_args(argv)
    report = run_live_eval(trials=args.trials, seed=args.seed)
    shifts = []
    for run in range(args.shift_runs):
        shift, _trial = run_shift_recovery(seed=run)
        shifts.append(
            {
                "run": run,
                "detected": shift.detected,
                "recovery_success": shift.recovery_success,
                "steps": f"{shift.trial_correct}/{shift.trial_total}",
                "collisions": shift.collisions,
                "peak_force_n": round(shift.peak_force_n, 3),
                "perceived_shift_cm": round(shift.shift_m * 100.0, 2),
                "vlm_error_before_mm": {k: round(v * 1000.0, 2) for k, v in shift.vlm_error_before_m.items()},
                "vlm_error_after_mm": {k: round(v * 1000.0, 2) for k, v in shift.vlm_error_after_m.items()},
                "vlm_wells_before": f"{well_accuracy(shift.vlm_wells_before, shift.wells_truth_before)}",
                "vlm_wells_after": f"{well_accuracy(shift.vlm_wells_after, shift.wells_truth_after)}",
                "llm_attempts": shift.llm_attempts,
                "llm_rejections": shift.llm_rejections,
                "llm_latency_s": round(shift.llm_latency_s, 2),
                "vlm_latency_s": [round(value, 2) for value in shift.vlm_latency_s],
                "error": shift.error,
            }
        )
    report["plate_shift_runs"] = shifts
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "live_eval.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "per_trial"}
    print(json.dumps(summary, indent=2))
    print(f"Wrote {path}")
    ok = report["collision_count"] == 0 and report["plate_shift_runs"] and all(r["recovery_success"] for r in shifts)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
