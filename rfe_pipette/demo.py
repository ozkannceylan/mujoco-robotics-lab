"""Run one nominal serial-dilution trial and print the ledger."""

from __future__ import annotations

import argparse
import os

from rfe_pipette.evaluate import TARGET_PEAK_FORCE_N, TARGET_STEP_SHARE
from rfe_pipette.executor import run_trial
from rfe_pipette.protocol import EXPECTED_WELLS, load_protocol_text
from rfe_pipette.providers import compile_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nominal serial-dilution demo")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("RFE_SEED", "0")))
    parser.add_argument("--noise", type=float, default=0.0, help="Labware XY half-width in metres")
    args = parser.parse_args(argv)
    plan = compile_plan(load_protocol_text())
    trial = run_trial(plan, seed=args.seed, amplitude_m=args.noise)
    print(f"protocol: {plan['protocol_id']}  steps: {trial.correct_steps}/{trial.total_steps}")
    print(
        f"collisions: {trial.collision_count}  "
        f"peak force: {trial.peak_applied_force_n:.2f} N  "
        f"sim time: {trial.sim_time_s:.1f} s"
    )
    if trial.error:
        print(f"error: {trial.error}")
    print()
    print(f"{'well':<6}{'volume uL':>12}{'expected':>12}{'conc':>10}{'expected':>10}")
    for well, expected in EXPECTED_WELLS.items():
        got = trial.volumes[well]
        print(
            f"{well:<6}{got['volume_ul']:12.2f}{expected['volume_ul']:12.2f}"
            f"{got['concentration']:10.5f}{expected['concentration']:10.5f}"
        )
    failed = [step for step in trial.steps if not step.ok]
    if failed:
        print()
        for step in failed:
            print(f"FAIL {step.index:02d} {step.label}: {step.reason} xy={step.end_xy_mm:.1f} mm")
    ok = (
        trial.correct_step_share >= TARGET_STEP_SHARE
        and trial.collision_count == 0
        and trial.peak_applied_force_n < TARGET_PEAK_FORCE_N
        and not trial.error
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
