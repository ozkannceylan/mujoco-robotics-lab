"""LLM plan, checker, and VLM re-check.

The planner sees protocol text and checker reasons. It does not see
simulator body positions. Geometry is the latest :class:`Perception`.
Ground truth is read only by :func:`perception_error_m`, which the eval
uses to score the vision step.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import mujoco

from rfe_pipette.checker import CheckResult, check_plan, stale_reasons
from rfe_pipette.executor import run_trial
from rfe_pipette.protocol import load_protocol_text, reference_plan
from rfe_pipette.providers import MockProvider, PlanProvider, ScriptedProvider, select_provider
from rfe_pipette.schema import PlanValidationError
from rfe_pipette.vlm import (
    Perception,
    origins_from_perception,
    perceive,
    select_vlm,
    sites_from_perception,
)
from rfe_pipette.volumes import WELL_FILLED_UL, initial_state, serial_well_view

log = logging.getLogger("rfe_pipette.brain")

MAX_PLAN_RETRIES = 3
SHIFT_DETECT_M = 0.015
# Fallback step index when no dispense into A1 is found in the plan
# (matches index right after the 200 µL dispense into A1 in the cached plan).
SHIFT_BEFORE_STEP = 5
DEFAULT_SHIFT_XY = (0.03, -0.02)


def shift_step_for_plan(plan: dict, fallback: int = SHIFT_BEFORE_STEP) -> int:
    """Index right after the first dispense into A1, falling back to ``fallback``."""
    for index, step in enumerate(plan.get("steps", [])):
        if step.get("op") == "dispense" and step.get("destination") == "A1":
            return index + 1
    return fallback


@dataclass
class PlanAttempt:
    ok: bool
    plan: dict | None
    attempts: int
    source: str
    live: bool
    log: list[str] = field(default_factory=list)
    rejected: list[list[str]] = field(default_factory=list)
    model: str = ""
    latency_s: float = 0.0
    call_latencies_s: list[float] = field(default_factory=list)


@dataclass
class ShiftReport:
    detected: bool
    recovery_success: bool
    planner: str
    vlm: str
    live_llm: bool
    live_vlm: bool
    vlm_error_before_m: dict
    vlm_error_after_m: dict
    shift_m: float
    log: list[str]
    trial_correct: int
    trial_total: int
    collisions: int
    peak_force_n: float
    shift_time_s: float | None
    error: str | None
    llm_model: str = ""
    vlm_model: str = ""
    llm_attempts: int = 0
    llm_rejections: list[list[str]] = field(default_factory=list)
    llm_latency_s: float = 0.0
    vlm_latency_s: list[float] = field(default_factory=list)
    vlm_models_used: list[str] = field(default_factory=list)
    vlm_wells_before: dict = field(default_factory=dict)
    vlm_wells_after: dict = field(default_factory=dict)
    wells_truth_before: dict = field(default_factory=dict)
    wells_truth_after: dict = field(default_factory=dict)
    perception_before: object = None
    perception_after: object = None
    image_before: object = None
    image_after: object = None
    reflection: dict = field(default_factory=dict)
    check_log: list = field(default_factory=list)
    faults: dict = field(default_factory=dict)
    halted_by_reflection: bool = False


def plan_with_retries(
    protocol_text: str,
    provider: PlanProvider,
    check,
    *,
    max_retries: int = MAX_PLAN_RETRIES,
) -> PlanAttempt:
    """Ask ``provider`` for a plan. On REJECT, send the reasons back, up to ``max_retries``."""
    lines = _source_line(provider)
    rejected: list[list[str]] = []
    prompt = protocol_text
    last_reasons: list[str] = []
    model_name = str(getattr(provider, "model", provider.name))
    latencies: list[float] = []
    for attempt in range(1, max_retries + 1):
        started = time.perf_counter()
        try:
            raw = provider.generate(prompt)
            latencies.append(time.perf_counter() - started)
        except PlanValidationError as exc:
            latencies.append(time.perf_counter() - started)
            last_reasons = list(exc.errors)
            rejected.append(last_reasons)
            lines.append(f"attempt {attempt} REJECT " + "; ".join(last_reasons))
            prompt = _retry_prompt(protocol_text, last_reasons)
            continue
        result: CheckResult = check(raw)
        if result.ok:
            lines.append(f"attempt {attempt} PASS")
            log.info(" ".join(lines))
            return PlanAttempt(
                True, raw, attempt, provider.name, _is_live(provider), lines, rejected,
                model_name, float(sum(latencies)), latencies,
            )
        last_reasons = list(result.reasons)
        rejected.append(last_reasons)
        lines.append(f"attempt {attempt} REJECT " + "; ".join(last_reasons))
        prompt = _retry_prompt(protocol_text, last_reasons)
    lines.append(f"gave up after {max_retries} attempts")
    log.info(" ".join(lines))
    return PlanAttempt(
        False, None, max_retries, provider.name, _is_live(provider), lines, rejected,
        model_name, float(sum(latencies)), latencies,
    )


def perception_error_m(perception: Perception, model) -> dict[str, float]:
    """Metres between a perceived origin and the simulator body. Eval only.

    The planner does not call this. The number exists so a report can say
    how far the vision step was from the bench that was actually simulated.
    """
    errors = {}
    for name, pose in (
        ("plate", perception.plate),
        ("rack", perception.rack),
        ("reservoir", perception.reservoir),
    ):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        truth = model.body_pos[index]
        errors[name] = float(np.hypot(pose.x_m - truth[0], pose.y_m - truth[1]))
    return errors


def run_shift_recovery(
    *,
    shift_xy: tuple[float, float] | None = DEFAULT_SHIFT_XY,
    shift_before_step: int | None = None,
    provider: PlanProvider | None = None,
    vlm=None,
    trace_dt: float = 0.05,
    seed: int = 0,
    reflect: bool = False,
    faults: dict | None = None,
    max_retries: int = 2,
    keep_images: bool = False,
) -> tuple[ShiftReport, object]:
    """Run the protocol, slide the plate, and finish on the new pose.

    Returns the report and the trial. The trial trace carries ``halt`` and
    ``replan`` samples written at the moment the vision step fires.
    """
    from rfe_pipette.scene import load_scene, set_liquids, set_tip_visible
    chosen_provider = provider if provider is not None else select_provider()
    chosen_vlm = vlm if vlm is not None else select_vlm()
    model, data = load_scene()
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    set_tip_visible(model, False)
    set_liquids(model, initial_state()["wells"])
    vlm_latency: list[float] = []
    started = time.perf_counter()
    perception, image_before = perceive(model, data, chosen_vlm)
    vlm_latency.append(time.perf_counter() - started)
    sites = sites_from_perception(perception)
    origins = origins_from_perception(perception)
    error_before = perception_error_m(perception, model)
    protocol = load_protocol_text()

    def _check(candidate, bound_sites=sites, bound_origins=origins, bound_state=None):
        return check_plan(
            candidate,
            model,
            data,
            sites=bound_sites,
            origins=bound_origins,
            state=bound_state,
        )

    attempt = plan_with_retries(protocol, chosen_provider, _check)
    if not attempt.ok or attempt.plan is None:
        report = _empty_report(attempt, chosen_vlm, error_before, "plan rejected")
        report.perception_before = perception
        report.image_before = image_before
        report.vlm_latency_s = vlm_latency
        return report, None

    resolved_shift_step = (
        shift_step_for_plan(attempt.plan) if shift_before_step is None else shift_before_step
    )
    holder = {
        "sites": sites,
        "origins": origins,
        "perception": perception,
        "shifted": False,
        "detected": False,
        "shift_m": 0.0,
        "error_after": dict(error_before),
        "shift_time": None,
        "log": list(attempt.log),
        "stop_reason": None,
        "perception_after": None,
        "image_after": None,
        "wells_truth": {},
    }

    def before_step(index, step, state, data, trace):
        if shift_xy is None or index != resolved_shift_step or holder["shifted"]:
            return None
        holder["shifted"] = True
        plate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
        model.body_pos[plate, 0] += shift_xy[0]
        model.body_pos[plate, 1] += shift_xy[1]
        mujoco.mj_forward(model, data)
        started_after = time.perf_counter()
        perceived, image_after = perceive(model, data, chosen_vlm)
        vlm_latency.append(time.perf_counter() - started_after)
        holder["perception_after"] = perceived
        holder["image_after"] = image_after
        holder["wells_truth"] = well_truth(state)
        new_sites = sites_from_perception(perceived)
        new_origins = origins_from_perception(perceived)
        delta = float(
            np.hypot(
                perceived.plate.x_m - holder["perception"].plate.x_m,
                perceived.plate.y_m - holder["perception"].plate.y_m,
            )
        )
        holder["shift_m"] = delta
        holder["error_after"] = perception_error_m(perceived, model)
        holder["perception"] = perceived
        detected = delta > SHIFT_DETECT_M
        holder["detected"] = detected
        remaining = {
            "protocol_id": attempt.plan["protocol_id"],
            "schema_version": attempt.plan["schema_version"],
            "steps": attempt.plan["steps"][index:],
        }
        stale = stale_reasons(holder["sites"], new_sites, remaining["steps"])
        _append_phase(
            trace,
            data,
            state,
            index,
            "halt",
            "VLM: plate shifted, checker HALT" if detected else "VLM: plate unchanged",
        )
        if not detected:
            holder["stop_reason"] = "vision did not report the plate shift"
            return "stop"
        if not stale:
            holder["stop_reason"] = "checker did not reject the stale binding"
            return "stop"
        holder["log"].append("HALT " + stale[0])
        rebound = check_plan(
            remaining,
            model,
            data,
            sites=new_sites,
            origins=new_origins,
            state=state,
        )
        if not rebound.ok:
            holder["log"].append("replan REJECT " + "; ".join(rebound.reasons))
            holder["stop_reason"] = "replan rejected"
            _append_phase(trace, data, state, index, "replan", "checker REJECT replan")
            return "stop"
        holder["sites"].clear()
        holder["sites"].update(new_sites)
        holder["origins"] = new_origins
        holder["log"].append("replan PASS on the perceived pose")
        holder["shift_time"] = float(data.time)
        _append_phase(trace, data, state, index, "replan", "checker PASS, replan from VLM pose")
        return None

    reflector = None
    if reflect:
        from rfe_pipette.reflection import Reflector

        reflector = Reflector(
            chosen_vlm,
            lambda: (holder["perception"].plate.x_m, holder["perception"].plate.y_m),
            max_retries=max_retries,
            keep_images=keep_images,
        )
    trial = run_trial(
        attempt.plan,
        seed=seed,
        amplitude_m=0.0,
        model=model,
        data=data,
        trace_dt=trace_dt,
        targets=holder["sites"],
        before_step=before_step,
        reflect=reflector,
        faults=faults,
        max_retries=max_retries,
    )
    volumes_ok = _volumes_ok(trial)
    shift_ok = (holder["detected"] and holder["stop_reason"] is None) if shift_xy is not None else True
    recovery = (
        shift_ok
        and trial.error is None
        and trial.collision_count == 0
        and trial.correct_steps == trial.total_steps
        and volumes_ok
        and trial.peak_applied_force_n < 18.0
    )
    report = ShiftReport(
        detected=bool(holder["detected"]),
        recovery_success=bool(recovery),
        planner=attempt.source,
        vlm=chosen_vlm.name,
        live_llm=attempt.live,
        live_vlm=bool(chosen_vlm.live),
        vlm_error_before_m=error_before,
        vlm_error_after_m=holder["error_after"],
        shift_m=float(holder["shift_m"]),
        log=holder["log"],
        trial_correct=trial.correct_steps,
        trial_total=trial.total_steps,
        collisions=trial.collision_count,
        peak_force_n=trial.peak_applied_force_n,
        shift_time_s=holder["shift_time"],
        error=holder["stop_reason"] or trial.error,
        llm_model=attempt.model,
        vlm_model=str(getattr(chosen_vlm, "model", chosen_vlm.name)),
        llm_attempts=attempt.attempts,
        llm_rejections=attempt.rejected,
        llm_latency_s=attempt.latency_s,
        vlm_latency_s=vlm_latency,
        vlm_models_used=sorted(getattr(chosen_vlm, "calls", {})),
        vlm_wells_before=dict(perception.wells),
        vlm_wells_after=dict(holder["perception_after"].wells) if holder["perception_after"] else {},
        wells_truth_before=well_truth(initial_state()),
        wells_truth_after=holder["wells_truth"],
        perception_before=perception,
        perception_after=holder["perception_after"],
        image_before=image_before,
        image_after=holder["image_after"],
        reflection=reflector.summary() if reflector else {},
        check_log=[
            {
                "step": e.index, "op": e.op, "attempt": e.attempt, "passed": e.passed,
                "reasons": e.reasons, "model": e.model, "live": e.live, "fallback": e.fallback,
                "tip_present": e.reading.tip_present, "tip_liquid": e.reading.tip_liquid,
                "wells": e.wells, "latency_s": round(e.reading.latency_s, 2),
            }
            for e in (reflector.events if reflector else [])
        ],
        faults=dict(faults or {}),
        halted_by_reflection=trial.error == "reflection halt",
    )
    return report, trial


def well_truth(state: dict) -> dict[str, str]:
    """Row-A wells as the ledger holds them. Eval only, never given to the planner."""
    wells = state["wells"]
    return {
        f"A{index}": "filled" if float(wells.get(f"A{index}", {}).get("volume_ul", 0.0)) >= WELL_FILLED_UL else "empty"
        for index in range(1, 7)
    }


def well_accuracy(perceived: dict, truth: dict) -> tuple[int, int]:
    """(wells read correctly, wells compared) for row A."""
    names = [name for name in truth if name in perceived]
    return sum(perceived[name] == truth[name] for name in names), len(names)


def demo_rejection() -> CheckResult:
    """A deliberately illegal aspirate, checked with no simulator. For the overlay."""
    bad = reference_plan()
    bad["steps"] = [dict(step) for step in bad["steps"]]
    bad["steps"][2] = dict(bad["steps"][2])
    bad["steps"][2]["volume_ul"] = 1500
    return check_plan(bad, check_motion=False)


def _append_phase(trace, data, state, index: int, phase: str, banner: str) -> None:
    if trace is None:
        return
    trace.samples.append(
        {
            "t": float(data.time),
            "qpos": data.qpos.copy(),
            "step_index": index,
            "label": banner,
            "phase": phase,
            "banner": banner,
            "op": phase,
            "target": "plate",
            "force_n": 0.0,
            "tip": bool(state["has_tip"]),
            "ok_running": True,
            "volumes": serial_well_view(state),
            "reservoir_ul": float(state["reservoir_ul"]),
            "reflection": dict(getattr(trace, "reflection", {})),
            "pipette_ul": float(state["pipette_ul"]),
        }
    )


def _volumes_ok(trial) -> bool:
    from rfe_pipette.protocol import EXPECTED_WELLS

    if not trial.volumes:
        return False
    for well, expected in EXPECTED_WELLS.items():
        got = trial.volumes.get(well)
        if got is None:
            return False
        if abs(got["volume_ul"] - expected["volume_ul"]) > 1e-6:
            return False
        if abs(got["concentration"] - expected["concentration"]) > 1e-6:
            return False
    return True


def _retry_prompt(protocol_text: str, reasons: list[str]) -> str:
    lines = "\n".join(f"- {reason}" for reason in reasons)
    return (
        protocol_text
        + "\n\nThe previous plan was rejected by the checker:\n"
        + lines
        + "\nReturn a corrected JSON plan and nothing else.\n"
    )


def _source_line(provider: PlanProvider) -> list[str]:
    if isinstance(provider, MockProvider) or provider.name == "mock":
        return ["planner: mock (offline fallback, no live model call)"]
    if isinstance(provider, ScriptedProvider) or provider.name == "scripted":
        return ["planner: scripted (offline demo, no live model call)"]
    if not _is_live(provider):
        return [f"planner: {provider.name} (offline fallback)"]
    return [f"planner: {provider.name} {getattr(provider, 'model', '')} (live)".replace("  ", " ")]


def _is_live(provider: PlanProvider) -> bool:
    if provider.name not in {"ollama", "gemini"}:
        return False
    configured = getattr(provider, "configured", None)
    if configured is not None:
        return bool(configured)
    return bool(getattr(provider, "api_key", ""))


def _empty_report(attempt: PlanAttempt, vlm, error_before: dict, error: str) -> ShiftReport:
    return ShiftReport(
        detected=False,
        recovery_success=False,
        planner=attempt.source,
        vlm=vlm.name,
        live_llm=attempt.live,
        live_vlm=bool(getattr(vlm, "live", False)),
        vlm_error_before_m=error_before,
        vlm_error_after_m={},
        shift_m=0.0,
        log=attempt.log,
        trial_correct=0,
        trial_total=0,
        collisions=0,
        peak_force_n=0.0,
        shift_time_s=None,
        error=error,
    )


def main(argv: list[str] | None = None) -> int:
    """One plate-shift recovery. Prints the vision error and whether it recovered."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Plate-shift recovery demo")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report, _trial = run_shift_recovery()
    payload = {
        "detected": report.detected,
        "recovery_success": report.recovery_success,
        "planner": report.planner,
        "vlm": report.vlm,
        "live_llm": report.live_llm,
        "live_vlm": report.live_vlm,
        "vlm_error_before_m": report.vlm_error_before_m,
        "vlm_error_after_m": report.vlm_error_after_m,
        "shift_m": report.shift_m,
        "steps": f"{report.trial_correct}/{report.trial_total}",
        "collisions": report.collisions,
        "peak_force_n": report.peak_force_n,
        "log": report.log,
        "error": report.error,
        "llm_model": report.llm_model,
        "vlm_model": report.vlm_model,
        "llm_attempts": report.llm_attempts,
        "llm_rejections": report.llm_rejections,
        "llm_latency_s": report.llm_latency_s,
        "vlm_latency_s": report.vlm_latency_s,
        "vlm_models_used": report.vlm_models_used,
        "vlm_wells_before": report.vlm_wells_before,
        "vlm_wells_after": report.vlm_wells_after,
        "wells_truth_before": report.wells_truth_before,
        "wells_truth_after": report.wells_truth_after,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"planner: {report.planner}  live_llm: {report.live_llm}")
        print(f"vlm: {report.vlm}  live_vlm: {report.live_vlm}")
        print(f"detected: {report.detected}  recovery: {report.recovery_success}")
        print(
            "vlm plate error before "
            f"{report.vlm_error_before_m.get('plate', 0) * 1000:.1f} mm, after "
            f"{report.vlm_error_after_m.get('plate', 0) * 1000:.1f} mm"
        )
        print(
            f"steps {report.trial_correct}/{report.trial_total}  "
            f"collisions {report.collisions}  peak {report.peak_force_n:.2f} N"
        )
        for line in report.log:
            print(line)
        if report.error:
            print(f"error: {report.error}")
    return 0 if report.recovery_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
