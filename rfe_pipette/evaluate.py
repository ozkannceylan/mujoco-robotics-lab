"""Randomized trials: step success, collisions, peak force, well volumes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from rfe_pipette.executor import TrialResult, run_trial
from rfe_pipette.protocol import EXPECTED_WELLS, load_protocol_text
from rfe_pipette.providers import compile_plan
from rfe_pipette.scene import load_scene
from rfe_pipette.safety import FORCE_CAP_N

TARGET_STEP_SHARE = 0.90
TARGET_COLLISIONS = 0
TARGET_PEAK_FORCE_N = FORCE_CAP_N


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _volume_errors(volumes: dict) -> dict:
    errors = {}
    for well, expected in EXPECTED_WELLS.items():
        got = volumes.get(well, {"volume_ul": 0.0, "concentration": 0.0})
        errors[well] = {
            "volume_ul": got["volume_ul"],
            "expected_ul": expected["volume_ul"],
            "abs_error_ul": abs(got["volume_ul"] - expected["volume_ul"]),
            "concentration": got["concentration"],
            "expected_concentration": expected["concentration"],
            "abs_conc_error": abs(got["concentration"] - expected["concentration"]),
        }
    return errors


def _trial_row(index: int, trial: TrialResult) -> dict:
    return {
        "trial": index,
        "offsets_m": trial.offsets_m,
        "correct_steps": trial.correct_steps,
        "total_steps": trial.total_steps,
        "correct_step_share": trial.correct_step_share,
        "collision_count": trial.collision_count,
        "peak_applied_force_n": trial.peak_applied_force_n,
        "peak_demand_force_n": trial.peak_demand_force_n,
        "min_manipulability": trial.min_manipulability,
        "clamp_events": trial.clamp_events,
        "sim_time_s": trial.sim_time_s,
        "error": trial.error,
        "failed_steps": [
            {"index": step.index, "label": step.label, "reason": step.reason, "end_xy_mm": step.end_xy_mm}
            for step in trial.steps
            if not step.ok
        ],
        "volumes": _volume_errors(trial.volumes),
    }


def run_evaluation(
    trials: int = 20,
    seed: int = 0,
    amplitude_m: float = 0.012,
    plan: dict | None = None,
) -> dict:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    protocol = load_protocol_text()
    resolved = compile_plan(protocol) if plan is None else plan
    model, data = load_scene()
    rows = []
    for index in range(trials):
        trial = run_trial(
            resolved,
            seed=seed,
            trial_index=index,
            amplitude_m=amplitude_m,
            model=model,
            data=data,
        )
        rows.append(_trial_row(index, trial))
    # The scene object is only needed while trials run.
    del data
    del model

    total_steps = sum(row["total_steps"] for row in rows)
    correct_steps = sum(row["correct_steps"] for row in rows)
    share = (correct_steps / total_steps) if total_steps else 0.0
    collisions = sum(row["collision_count"] for row in rows)
    peak = max((row["peak_applied_force_n"] for row in rows), default=0.0)
    peak_demand = max((row["peak_demand_force_n"] for row in rows), default=0.0)
    max_vol_err = 0.0
    for row in rows:
        for well in row["volumes"].values():
            max_vol_err = max(max_vol_err, well["abs_error_ul"])
    targets = {
        "correct_step_share_at_least": TARGET_STEP_SHARE,
        "collision_count_at_most": TARGET_COLLISIONS,
        "peak_applied_force_n_below": TARGET_PEAK_FORCE_N,
    }
    met = {
        "correct_step_share": share >= TARGET_STEP_SHARE,
        "collision_count": collisions <= TARGET_COLLISIONS,
        "peak_applied_force_n": peak < TARGET_PEAK_FORCE_N,
    }
    return {
        "protocol_id": resolved["protocol_id"],
        "git_sha": _git_sha(),
        "trials": trials,
        "seed": seed,
        "position_noise_half_width_m": amplitude_m,
        "correct_steps": correct_steps,
        "total_steps": total_steps,
        "correct_step_share": share,
        "collision_count": collisions,
        "peak_applied_force_n": peak,
        "peak_demand_force_n": peak_demand,
        "max_abs_volume_error_ul": max_vol_err,
        "targets": targets,
        "targets_met": met,
        "all_targets_met": all(met.values()),
        "per_trial": rows,
    }


def render_markdown(report: dict) -> str:
    met = report["targets_met"]
    lines = [
        "# Serial dilution evaluation",
        "",
        f"- Trials: {report['trials']} (seed {report['seed']}, "
        f"labware XY noise ±{report['position_noise_half_width_m'] * 1000:.0f} mm)",
        f"- Git: `{report['git_sha']}`",
        "",
        "| Metric | Result | Target | |",
        "|---|---:|---:|:---:|",
        f"| Correct steps | {report['correct_step_share'] * 100:.1f}% "
        f"({report['correct_steps']}/{report['total_steps']}) | ≥ 90% | "
        f"{'pass' if met['correct_step_share'] else 'fail'} |",
        f"| Collisions | {report['collision_count']} | 0 | "
        f"{'pass' if met['collision_count'] else 'fail'} |",
        f"| Peak applied force | {report['peak_applied_force_n']:.2f} N | < 18 N | "
        f"{'pass' if met['peak_applied_force_n'] else 'fail'} |",
        "",
        f"Peak demand before the 18 N clamp: {report['peak_demand_force_n']:.2f} N. "
        f"Largest well-volume error against the protocol table: "
        f"{report['max_abs_volume_error_ul']:.3f} µL.",
        "",
        "## Well volumes",
        "",
        "Per-trial final volumes versus the protocol table. "
        "A missed step leaves the remaining wells at their earlier fill.",
        "",
    ]
    header = "| Trial | " + " | ".join(f"{well} µL" for well in ("A1", "A2", "A3", "A4", "A5", "A6")) + " |"
    rule = "|---:|" + "---:|" * 6
    lines.extend([header, rule])
    for row in report["per_trial"]:
        cells = [str(row["trial"])]
        for well in ("A1", "A2", "A3", "A4", "A5", "A6"):
            cells.append(f"{row['volumes'][well]['volume_ul']:.1f}")
        lines.append("| " + " | ".join(cells) + " |")
    expected = report["per_trial"][0]["volumes"] if report["per_trial"] else {}
    if expected:
        cells = ["expected"]
        for well in ("A1", "A2", "A3", "A4", "A5", "A6"):
            cells.append(f"{expected[well]['expected_ul']:.1f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    failed = [
        (row["trial"], step)
        for row in report["per_trial"]
        for step in row["failed_steps"]
    ]
    if failed:
        lines.append("## Failed steps")
        lines.append("")
        for trial_index, step in failed:
            lines.append(
                f"- Trial {trial_index}, step {step['index']} `{step['label']}`: "
                f"{step['reason']} (XY error {step['end_xy_mm']:.1f} mm)"
            )
        lines.append("")
    else:
        lines.append("Every scored step reached its pose with no collision.")
        lines.append("")
    if report["all_targets_met"]:
        lines.append("All three numeric targets passed.")
    else:
        missed = [name for name, ok in met.items() if not ok]
        lines.append("Targets not met: " + ", ".join(missed) + ".")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Randomized serial-dilution evaluation")
    parser.add_argument("--trials", type=int, default=int(os.environ.get("RFE_TRIALS", "20")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("RFE_SEED", "0")))
    parser.add_argument("--noise", type=float, default=0.012, help="Labware XY half-width in metres")
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("RFE_OUT", "results/rfe_pipette")))
    args = parser.parse_args(argv)
    report = run_evaluation(trials=args.trials, seed=args.seed, amplitude_m=args.noise)
    json_path, md_path = write_report(report, args.out)
    print(render_markdown(report))
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0 if report["all_targets_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
