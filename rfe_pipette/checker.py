"""Deterministic checker. A plan does not run until this passes.

Channels, in order: schema, volume and conservation, step order (the liquid
ledger), reachability inside the real joint limits, the 18 N workspace, and
a collision-free vertical approach. Reasons are returned to the planner.

When ``sites`` and ``origins`` are passed, those perceived poses are the
only geometry. The simulator body positions are not read on that path.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import mujoco

from rfe_pipette.controller import solve_ik
from rfe_pipette.plan_model import plan_model_errors
from rfe_pipette.safety import FORCE_CAP_N, in_workspace
from rfe_pipette.scene import READY_SEED, pose_above, site_xyz, target_kind
from rfe_pipette.volumes import simulate

# Half-extents of the labware footprints, metres. From the scene drawing.
_FOOTPRINT = {
    "plate": (0.067, 0.046),
    "rack": (0.058, 0.082),
    "reservoir": (0.058, 0.037),
}
_OWNER = {
    "reservoir": "reservoir",
}


@dataclass
class CheckResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return "PASS"
        return "REJECT " + "; ".join(self.reasons)


def check_plan(
    plan: object,
    model=None,
    data=None,
    *,
    sites: dict | None = None,
    origins: dict | None = None,
    state: dict | None = None,
    check_motion: bool = True,
) -> CheckResult:
    """Validate ``plan``. Motion checks run only when a model is supplied."""
    reasons = plan_model_errors(plan)
    if reasons:
        return CheckResult(False, [f"schema: {reason}" for reason in reasons])
    assert isinstance(plan, dict)
    ledger = copy.deepcopy(state) if state is not None else None
    _final, physical = simulate(plan, ledger)
    if physical:
        return CheckResult(False, [f"volume: {reason}" for reason in physical])
    if not check_motion or model is None or data is None:
        return CheckResult(True, [])
    if sites is None or origins is None:
        sites, origins = _geometry_from_model(model, data, plan)
    reasons.extend(_motion_reasons(plan, model, data, sites, origins))
    return CheckResult(not reasons, reasons)


def stale_reasons(old_sites: dict, new_sites: dict, steps: list[dict], limit_m: float = 0.012) -> list[str]:
    """The locked approach no longer sits on the newly perceived labware."""
    reasons = []
    for step in steps:
        target = _step_target(step)
        if not target or target not in old_sites or target not in new_sites:
            continue
        delta = float(np.linalg.norm(np.asarray(old_sites[target][:2]) - np.asarray(new_sites[target][:2])))
        if delta > limit_m:
            reasons.append(
                f"stale pose: {target} moved {delta * 100:.1f} cm after the plan was locked"
            )
            break
    return reasons


def _geometry_from_model(model, data, plan: dict) -> tuple[dict, dict]:
    """Read the simulator. Used by checker unit tests, not by the VLM planner."""
    mujoco.mj_forward(model, data)
    names = set()
    for step in plan["steps"]:
        target = _step_target(step)
        if target:
            names.add(target)
    sites = {name: site_xyz(data, model, name) for name in names}
    origins = {}
    for body in ("plate", "rack", "reservoir"):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        origins[body] = np.array(model.body_pos[index], dtype=float).copy()
    return sites, origins


def _motion_reasons(plan, model, data, sites: dict, origins: dict) -> list[str]:
    saved_q = data.qpos.copy()
    saved_v = data.qvel.copy()
    saved_ctrl = data.ctrl.copy()
    saved_time = float(data.time)
    reasons: list[str] = []
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    seed = READY_SEED.copy()
    try:
        for index, step in enumerate(plan["steps"]):
            target = _step_target(step)
            if not target:
                continue
            if target not in sites:
                reasons.append(f"reach: step {index} target {target} has no perceived pose")
                break
            site = np.asarray(sites[target], dtype=float)
            kind = target_kind(target)
            points = [pose_above(site, kind, "travel")]
            if step["op"] != "move_to":
                points.append(pose_above(site, kind, "action"))
            for point in points:
                if not in_workspace(point):
                    reasons.append(
                        f"force: step {index} {target} is outside the workspace, "
                        f"so the impedance demand would exceed {FORCE_CAP_N:.0f} N"
                    )
                    return reasons
                _q, ok = solve_ik(model, data, tip, seed, point)
                seed = data.qpos.copy()
                if not ok:
                    reasons.append(
                        f"reach: step {index} {target} has no IK solution inside the joint limits"
                    )
                    return reasons
            owner = _owner(target)
            xy = site[:2]
            for body, (half_x, half_y) in _FOOTPRINT.items():
                if body == owner:
                    continue
                origin = np.asarray(origins[body][:2], dtype=float)
                if abs(float(xy[0] - origin[0])) < half_x and abs(float(xy[1] - origin[1])) < half_y:
                    reasons.append(
                        f"collision: approach to {target} intersects the {body}"
                    )
                    return reasons
    finally:
        data.qpos[:] = saved_q
        data.qvel[:] = saved_v
        data.ctrl[:] = saved_ctrl
        data.time = saved_time
        mujoco.mj_forward(model, data)
    return reasons


def _owner(target: str) -> str:
    if target in _OWNER:
        return _OWNER[target]
    if target == "drop" or (len(target) == 2 and target.startswith("T") and target[1].isdigit()):
        return "rack"
    return "plate"


def _step_target(step: dict) -> str:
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
