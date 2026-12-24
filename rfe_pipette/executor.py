"""Execute a validated plan on the MuJoCo scene."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import mujoco

from rfe_pipette.controller import CartesianImpedanceController, quintic, solve_ik
from rfe_pipette.policy import DeterministicImpedancePolicy
from rfe_pipette.protocol import step_label
from rfe_pipette.safety import MAX_SPEED_M_S, SafetySupervisor, in_workspace, scale_duration
from rfe_pipette.scene import (
    HOVER_XYZ,
    READY_SEED,
    load_scene,
    pose_above,
    randomize_labware,
    set_liquids,
    set_tip_liquid,
    set_tip_visible,
    site_xyz,
    target_kind,
)
from rfe_pipette.volumes import apply_step, initial_state, serial_well_view

# Action poses (the liquid-handling height) are tighter than travel moves.
_TOL_XY = {"travel": 0.008, "action": 0.004}
_TOL_Z = {"travel": 0.008, "action": 0.006}
_SETTLE_S = 0.70

# Induced failures. The arm really moves to the perturbed pose and the step's liquid
# effect does not happen, as it would not on a real bench. Only the wrist camera can tell.
FAULTS = {
    # kind: (op it applies to, xyz offset of the action pose in metres, human reason)
    "tip_miss": ("pick_tip", (0.008, 0.0, 0.0), "approach 8 mm off the tip post"),
    "dry_aspirate": ("aspirate", (0.0, 0.0, 0.016), "tip held 16 mm above the liquid"),
    "dispense_high": ("dispense", (0.0, 0.0, 0.016), "tip held 16 mm above the well"),
}


def demo_faults_for_plan(plan: dict, kinds: tuple[str, ...] = tuple(FAULTS)) -> dict[int, str]:
    """Map each fault kind to the first matching step index in ``plan``."""
    steps = plan.get("steps", [])
    mapping: dict[int, str] = {}
    for kind in kinds:
        op = FAULTS[kind][0]
        for index, step in enumerate(steps):
            if step.get("op") == op and index not in mapping:
                mapping[index] = kind
                break
    return mapping


@dataclass
class StepResult:
    index: int
    op: str
    label: str
    ok: bool
    reason: str
    peak_applied_force_n: float
    collisions: int
    end_xy_mm: float
    end_z_mm: float


@dataclass
class TrialResult:
    steps: list[StepResult] = field(default_factory=list)
    offsets_m: dict = field(default_factory=dict)
    collision_count: int = 0
    peak_applied_force_n: float = 0.0
    peak_demand_force_n: float = 0.0
    min_manipulability: float = 0.0
    clamp_events: int = 0
    volumes: dict = field(default_factory=dict)
    correct_steps: int = 0
    total_steps: int = 0
    sim_time_s: float = 0.0
    trace: list[dict] | None = None
    error: str | None = None
    reflection: dict = field(default_factory=dict)
    state: dict | None = None

    @property
    def correct_step_share(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return self.correct_steps / self.total_steps


def _step_target(step: dict | None) -> str:
    if not step:
        return ""
    op = step.get("op", "")
    if op == "pick_tip":
        return str(step.get("tip_id", ""))
    if op == "drop_tip":
        return "drop"
    if op == "move_to":
        return str(step.get("target", ""))
    if op == "aspirate":
        return str(step.get("source", ""))
    if op == "dispense":
        return str(step.get("destination", ""))
    return ""


def _banner(step: dict | None, phase: str) -> str:
    """Text for the on-screen status. Liquid verbs only while the tip is at the target."""
    if phase == "ready":
        return "ready"
    if phase == "done":
        return "done"
    if phase == "at_target":
        return step_label(step or {})
    target = _step_target(step)
    if phase == "approach":
        return f"approach {target}".strip()
    if phase == "descend":
        return f"descend {target}".strip()
    if phase == "retract":
        return f"retract {target}".strip()
    return step_label(step or {})


class _Trace:
    def __init__(self, every_s: float):
        self.every_s = every_s
        self.next_t = 0.0
        self.samples: list[dict] = []
        # Updated by the reflection loop; copied into every sample.
        self.reflection: dict = {"status": "", "checks": 0, "retries": 0, "recoveries": 0}
        self.fault: str = ""

    def maybe(
        self,
        data,
        step_index: int,
        label: str,
        force_n: float,
        state: dict,
        ok_running: bool,
        *,
        phase: str,
        step: dict | None,
        op: str,
    ) -> None:
        phase_changed = bool(self.samples) and self.samples[-1]["phase"] != phase
        if self.samples and not phase_changed and data.time + 1e-9 < self.next_t:
            return
        self.next_t = data.time + self.every_s
        self.samples.append(
            {
                "t": float(data.time),
                "qpos": data.qpos.copy(),
                "step_index": step_index,
                "label": label,
                "phase": phase,
                "banner": _banner(step, phase),
                "op": op,
                "target": _step_target(step),
                "force_n": float(force_n),
                "tip": bool(state["has_tip"]),
                "ok_running": ok_running,
                "volumes": serial_well_view(state),
                "reservoir_ul": float(state["reservoir_ul"]),
                "pipette_ul": float(state["pipette_ul"]),
                "reflection": dict(self.reflection),
                "fault": self.fault,
            }
        )


class _LabPolicyWrapper:
    """Wrap the controller policy with a per-tick PLC scan and active hold."""

    def __init__(self, inner, lab_gate) -> None:
        self._inner = inner
        self._lab_gate = lab_gate

    def __getattr__(self, item):
        return getattr(self._inner, item)

    def reset(self, q_posture: np.ndarray) -> None:
        self._inner.reset(q_posture)

    def begin_segment(self) -> None:
        self._inner.begin_segment()

    def tip_pos(self) -> np.ndarray:
        return self._inner.tip_pos()

    def current_manipulability(self) -> float:
        return self._inner.current_manipulability()

    def step(self, x_des: np.ndarray) -> str | None:
        resp = self._lab_gate.scan()
        if not resp.bMotionEnable:
            self._active_hold()
            return "plc_halt"
        return self._inner.step(x_des)

    def _active_hold(self) -> None:
        x_hold = self._inner.tip_pos()
        mujoco.mj_jacSite(
            self._inner.model,
            self._inner.data,
            self._inner.jacp,
            self._inner.jacr,
            self._inner.tip_id,
        )
        entry_speed = float(np.linalg.norm(self._inner.jacp @ self._inner.data.qvel))
        self._inner.integral[:] = 0.0
        max_drift = 0.0
        ticks = max(1, int(self._lab_gate.hold_ticks))
        for _ in range(ticks):
            self._lab_gate.scan()
            self._inner.step(x_hold)
            drift = float(np.linalg.norm(self._inner.tip_pos() - x_hold))
            if drift > max_drift:
                max_drift = drift
        final_drift = float(np.linalg.norm(self._inner.tip_pos() - x_hold))
        self._lab_gate.record_hold(
            max_drift_m=max_drift,
            final_drift_m=final_drift,
            entry_speed_m_s=entry_speed,
            ticks=ticks,
        )


def run_trial(
    plan: dict,
    *,
    seed: int = 0,
    trial_index: int = 0,
    amplitude_m: float = 0.012,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
    trace_dt: float | None = None,
    targets: dict | None = None,
    before_step=None,
    reflect=None,
    faults: dict | None = None,
    max_retries: int = 2,
    lab_gate=None,
    start_index: int = 0,
    initial_ledger: dict | None = None,
    reset_scene: bool = True,
) -> TrialResult:
    """Run one plan. ``amplitude_m`` is the half-width of labware XY noise."""
    if model is None or data is None:
        model, data = load_scene()
    result = TrialResult(total_steps=len(plan["steps"]))
    rng = np.random.default_rng(seed + trial_index * 1009)
    try:
        supervisor = SafetySupervisor()
        # The VLA slot's default implementation. Attribute access falls through
        # to the impedance controller, so the trial loop is unchanged.
        controller = DeterministicImpedancePolicy(
            CartesianImpedanceController(model, data, supervisor)
        )
        if reset_scene:
            mujoco.mj_resetData(model, data)
            result.offsets_m = randomize_labware(model, rng, amplitude_m)
            q, ik_ok = solve_ik(model, data, controller.tip_id, READY_SEED, HOVER_XYZ)
            if not ik_ok:
                result.error = "ready-pose IK did not converge"
                result.volumes = serial_well_view(initial_state())
                return result
            data.qpos[:] = q
            data.qvel[:] = 0.0
            data.time = 0.0
            mujoco.mj_forward(model, data)
            controller.reset(q)
        else:
            mujoco.mj_forward(model, data)
            controller.reset(data.qpos[:6].copy())

        state = copy.deepcopy(initial_ledger) if initial_ledger is not None else initial_state()
        set_tip_visible(model, bool(state["has_tip"]))
        set_tip_liquid(model, float(state["pipette_ul"]))
        set_liquids(model, state["wells"])

        if lab_gate is not None:
            controller = _LabPolicyWrapper(controller, lab_gate)
            lab_gate.ensure_ready()

        trace = _Trace(trace_dt) if trace_dt else None
        if trace:
            trace.maybe(data, -1, "ready", 0.0, state, True, phase="ready", step=None, op="")

        for index in range(start_index, len(plan["steps"])):
            step = plan["steps"][index]
            if before_step is not None:
                decision = before_step(index, step, state, data, trace)
                if decision == "stop":
                    if result.error is None:
                        result.error = "halted"
                    break

            if lab_gate is not None and step["op"] in ("aspirate", "dispense"):
                _max_shift, current_sites = lab_gate.refresh_pose(model, data)
                resp = lab_gate.scan()
                if not resp.bMotionEnable:
                    if result.error is None:
                        result.error = f"plc_halt:fault_{resp.nFaultCode}"
                    break
                from rfe_pipette.checker import check_plan

                remaining_plan = {
                    "protocol_id": plan["protocol_id"],
                    "schema_version": plan["schema_version"],
                    "steps": plan["steps"][index:],
                }
                current_origins = {
                    body: np.array(
                        model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)],
                        dtype=float,
                    ).copy()
                    for body in ("plate", "rack", "reservoir")
                }
                rebound = check_plan(
                    remaining_plan,
                    model,
                    data,
                    sites=current_sites,
                    origins=current_origins,
                    state=state,
                )
                if not rebound.ok:
                    lab_gate.trip_kin_hazard()
                    result.error = "recheck rejected: " + "; ".join(rebound.reasons)
                    break

            attempt = 0
            halted = False
            while True:
                snapshot = copy.deepcopy(state)
                fault = (faults or {}).get(index) if attempt == 0 else None
                if trace is not None:
                    trace.fault = FAULTS[fault][2] if fault else ""
                step_result = _execute_step(
                    model,
                    data,
                    controller,
                    state,
                    step,
                    index,
                    trace,
                    targets,
                    fault=fault,
                    lab_gate=lab_gate,
                )
                verdict = "pass"
                if reflect is not None and step_result.ok and step["op"] in ("pick_tip", "aspirate", "dispense"):
                    verdict = reflect(index, step, attempt, state, model, data, trace, step_result)

                if lab_gate is not None and step["op"] in ("aspirate", "dispense"):
                    # Irreversible liquid commits are never rewound or retried.
                    commit_id = getattr(step_result, "_commit_id", None)
                    if step_result.ok:
                        if verdict == "pass":
                            if commit_id is not None:
                                lab_gate.complete_commit(commit_id, index, step, passed=True)
                        else:
                            if commit_id is not None:
                                lab_gate.complete_commit(
                                    commit_id, index, step, passed=False, reason=f"reflect_{verdict}"
                                )
                            halted = True
                    elif lab_gate.open_commit is not None:
                        cid, s_idx, op_name, tgt_name = lab_gate.open_commit
                        last_resp = lab_gate.last_response
                        if last_resp is not None and last_resp.host_failsafe:
                            lab_gate.journal.record_uncertain(
                                cid, s_idx, op_name, tgt_name, reason=step_result.reason
                            )
                            lab_gate.last_uncertain_commit = lab_gate.open_commit
                            lab_gate.open_commit = None
                        else:
                            lab_gate.complete_commit(
                                cid, s_idx, step, passed=False, reason=step_result.reason
                            )
                    break

                if verdict == "retry" and attempt >= max_retries:
                    verdict = "halt"
                if verdict == "retry":
                    # Replay from the ledger as it was before the step. A false alarm on a
                    # step that did work is therefore undone, not doubled.
                    state.clear()
                    state.update(snapshot)
                    set_tip_visible(model, state["has_tip"])
                    set_tip_liquid(model, float(state["pipette_ul"]))
                    set_liquids(model, state["wells"])
                    attempt += 1
                    continue
                if verdict == "halt":
                    halted = True
                break
            result.steps.append(step_result)
            if step_result.ok and not halted:
                result.correct_steps += 1
            if lab_gate is not None and not step_result.ok:
                if lab_gate.last_response is not None and lab_gate.last_response.bMotionEnable:
                    lab_gate.trip_kin_hazard()
                if result.error is None:
                    result.error = step_result.reason
                break
            if halted:
                result.error = "reflection halt"
                break

        # Settle the last pose into the trace.
        if trace:
            trace.maybe(
                data,
                len(plan["steps"]) - 1,
                "done",
                controller._last_applied_n,
                state,
                True,
                phase="done",
                step=None,
                op="",
            )
            result.trace = trace.samples
        result.collision_count = supervisor.collision_events
        result.peak_applied_force_n = controller.peak_applied_n
        result.peak_demand_force_n = controller.peak_demand_n
        result.min_manipulability = controller.min_manipulability
        result.clamp_events = supervisor.clamp_events
        result.volumes = serial_well_view(state)
        result.state = copy.deepcopy(state)
        result.sim_time_s = float(data.time)
        if trace is not None:
            result.reflection = dict(trace.reflection)
    except Exception as exc:  # a trial must still produce a report row
        result.error = f"{type(exc).__name__}: {exc}"
        if not result.volumes:
            result.volumes = serial_well_view(initial_state())
    return result


def _execute_step(
    model, data, controller, state, step, index, trace, targets=None, fault=None, lab_gate=None
) -> StepResult:
    label = step_label(step)
    controller.begin_segment()
    peak_before = controller.peak_applied_n
    collisions_before = controller.supervisor.collision_events
    points = _waypoints(model, data, step, targets)
    skip_effect = False
    if fault:
        _op, offset, _why = FAULTS[fault]
        if _op != step["op"]:
            raise ValueError(f"fault {fault} does not apply to {step['op']}")
        points = [(xyz + np.array(offset), level) if level == "action" else (xyz, level) for xyz, level in points]
        skip_effect = True
    for xyz, _level in points:
        if not in_workspace(xyz):
            return _finish(index, step, label, False, "workspace", controller, peak_before, collisions_before, xyz)

    manip = controller.current_manipulability()
    if manip < controller.min_manipulability:
        controller.min_manipulability = manip
    from rfe_pipette.safety import MANIPULABILITY_MIN

    if manip < MANIPULABILITY_MIN:
        return _finish(index, step, label, False, "singularity", controller, peak_before, collisions_before, controller.tip_pos())

    effect_done = step["op"] == "move_to"
    end_xyz = controller.tip_pos()
    reason = "ok"
    commit_id: int | None = None
    n_points = len(points)
    for point_index, (xyz, level) in enumerate(points):
        if n_points == 1:
            move_phase = "travel"
        elif point_index == 0:
            move_phase = "approach"
        elif level == "action":
            move_phase = "descend"
        else:
            move_phase = "retract"
        move_reason = _move(
            controller, data, state, xyz, level, index, label, trace, effect_done, move_phase, step,
            lab_gate=lab_gate,
        )
        end_xyz = xyz
        if move_reason:
            reason = move_reason
            break
        if level == "action" and not effect_done:
            if lab_gate is not None and step["op"] in ("aspirate", "dispense"):
                permit, commit_id, resp = lab_gate.request_commit(index)
                if not permit:
                    reason = "plc_failsafe" if resp.host_failsafe else "commit_denied"
                    break
            if skip_effect:
                effect_done = True  # the executor believes it worked; the bench disagrees
                continue
            message = apply_step(state, step)
            if message:
                if lab_gate is not None and commit_id is not None:
                    lab_gate.complete_commit(commit_id, index, step, passed=False, reason="volume")
                reason = "volume"
                break
            if lab_gate is not None and commit_id is not None:
                lab_gate.record_applied(commit_id, index, step)
            effect_done = True
            set_tip_visible(model, state["has_tip"])
            set_tip_liquid(model, float(state["pipette_ul"]))
            set_liquids(model, state["wells"])
            if trace:
                trace.maybe(
                    data,
                    index,
                    label,
                    controller._last_applied_n,
                    state,
                    True,
                    phase="at_target",
                    step=step,
                    op=step["op"],
                )

    if reason == "ok" and not effect_done:
        reason = "not_reached"
    collisions = controller.supervisor.collision_events - collisions_before
    if reason == "ok" and collisions:
        reason = "collision"
    ok = reason == "ok"
    res = _finish(index, step, label, ok, reason if ok else reason, controller, peak_before, collisions_before, end_xyz)
    if commit_id is not None:
        res._commit_id = commit_id
    return res


def _waypoints(model, data, step, targets=None) -> list[tuple[np.ndarray, str]]:
    op = step["op"]
    if op == "pick_tip":
        target = step["tip_id"]
    elif op == "drop_tip":
        target = "drop"
    elif op == "move_to":
        target = step["target"]
    elif op == "aspirate":
        target = step["source"]
    else:
        target = step["destination"]
    if targets is not None and target in targets:
        site = np.asarray(targets[target], dtype=float)
    else:
        site = site_xyz(data, model, target)
    kind = target_kind(target)
    travel = pose_above(site, kind, "travel")
    if op == "move_to":
        return [(travel, "travel")]
    action = pose_above(site, kind, "action")
    return [(travel, "travel"), (action, "action"), (travel, "travel")]


def _sample_phase(move_phase: str, tip_z: float, target_z: float) -> str:
    """Liquid verbs start only once the tip is within 2 cm of the action height."""
    if move_phase == "descend" and tip_z <= target_z + 0.02:
        return "at_target"
    return move_phase


def _move(
    controller, data, state, xyz, level, index, label, trace, effect_done, move_phase, step, lab_gate=None
) -> str | None:
    start = controller.tip_pos()
    distance = float(np.linalg.norm(xyz - start))
    duration = scale_duration(distance, distance / MAX_SPEED_M_S if distance > 1e-6 else 0.0)
    dt = float(controller.model.opt.timestep)
    ticks = max(1, int(round(duration / dt)))
    op = step["op"]
    if lab_gate is None:
        for tick in range(ticks):
            blend = quintic(tick / ticks)
            reason = controller.step(start + (xyz - start) * blend)
            if trace and tick % 10 == 0:
                phase = _sample_phase(move_phase, float(controller.tip_pos()[2]), float(xyz[2]))
                trace.maybe(
                    data,
                    index,
                    label,
                    controller._last_applied_n,
                    state,
                    effect_done or reason is None,
                    phase=phase,
                    step=step,
                    op=op,
                )
            if reason:
                return reason
    else:
        traj_t = 0.0
        duration_eff = max(duration, dt)
        tick = 0
        max_ticks = max(ticks * 20, 20000)
        while traj_t < duration_eff - 1e-12 and tick < max_ticks:
            blend = quintic(traj_t / duration_eff)
            reason = controller.step(start + (xyz - start) * blend)
            if trace and tick % 10 == 0:
                phase = _sample_phase(move_phase, float(controller.tip_pos()[2]), float(xyz[2]))
                trace.maybe(
                    data,
                    index,
                    label,
                    controller._last_applied_n,
                    state,
                    effect_done or reason is None,
                    phase=phase,
                    step=step,
                    op=op,
                )
            if reason:
                return reason
            resp = lab_gate.last_response
            speed_scale = float(resp.fSpeedScale) if resp is not None else 1.0
            if speed_scale <= 0.0:
                return "plc_halt"
            traj_t += dt * speed_scale
            tick += 1
    settle_ticks = int(_SETTLE_S / dt)
    settle_phase = "at_target" if move_phase == "descend" else move_phase
    for tick in range(settle_ticks):
        reason = controller.step(xyz)
        if trace and tick % 10 == 0:
            trace.maybe(
                data,
                index,
                label,
                controller._last_applied_n,
                state,
                True,
                phase=settle_phase,
                step=step,
                op=op,
            )
        if reason:
            return reason
        err = xyz - controller.tip_pos()
        if _reached(err, level) and float(np.linalg.norm(data.qvel)) < 0.08:
            return None
    err = xyz - controller.tip_pos()
    if _reached(err, level):
        return None
    return "tracking"


def _reached(err: np.ndarray, level: str) -> bool:
    return float(np.linalg.norm(err[:2])) <= _TOL_XY[level] and abs(float(err[2])) <= _TOL_Z[level]


def _finish(index, step, label, ok, reason, controller, peak_before, collisions_before, end_xyz) -> StepResult:
    err = np.asarray(end_xyz, dtype=float) - controller.tip_pos()
    return StepResult(
        index=index,
        op=step["op"],
        label=label,
        ok=ok,
        reason="ok" if ok else reason,
        peak_applied_force_n=max(0.0, controller.peak_applied_n),
        collisions=controller.supervisor.collision_events - collisions_before,
        end_xy_mm=float(np.linalg.norm(err[:2]) * 1000.0),
        end_z_mm=float(abs(err[2]) * 1000.0),
    )
