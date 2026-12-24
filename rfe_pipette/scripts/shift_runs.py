"""Live plate-shift runs with the reflection loop on. Usage: shift_runs.py OUT.json N"""

import json
import sys
from pathlib import Path

from rfe_pipette.brain import run_shift_recovery, well_accuracy
from rfe_pipette.providers import select_provider
from rfe_pipette.vlm import select_vlm


def main(out: str, runs: int) -> None:
    provider, vlm = select_provider(), select_vlm()
    if not vlm.live or provider.name in {"mock", "scripted"}:
        raise SystemExit("refusing: planner or vision is a fallback")
    rows = []
    if Path(out).is_file():  # resume: keep runs that already finished
        rows = json.loads(Path(out).read_text())
        print(f"resuming after {len(rows)} runs", flush=True)
    for run in range(len(rows), runs):
        s, _ = run_shift_recovery(seed=run, reflect=True)
        rows.append({
            "run": run, "planner": s.planner, "llm_model": s.llm_model, "live_llm": s.live_llm,
            "vlm_models_used": s.vlm_models_used, "live_vlm": s.live_vlm,
            "detected": s.detected, "recovery_success": s.recovery_success,
            "steps": f"{s.trial_correct}/{s.trial_total}", "collisions": s.collisions,
            "peak_force_n": round(s.peak_force_n, 3), "perceived_shift_cm": round(s.shift_m * 100, 2),
            "vlm_error_before_mm": {k: round(x * 1000, 2) for k, x in s.vlm_error_before_m.items()},
            "vlm_error_after_mm": {k: round(x * 1000, 2) for k, x in s.vlm_error_after_m.items()},
            "wrist_wells_before_correct": list(well_accuracy(s.vlm_wells_before, s.wells_truth_before)),
            "wrist_wells_after_correct": list(well_accuracy(s.vlm_wells_after, s.wells_truth_after)),
            "reflection": s.reflection, "log": s.log, "error": s.error,
        })
        print(json.dumps(rows[-1], indent=1), flush=True)
        Path(out).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
