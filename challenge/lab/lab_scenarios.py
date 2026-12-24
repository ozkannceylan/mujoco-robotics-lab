"""Closed-loop pipetting safety scenarios LAB01-LAB17.

Couples ``rfe_pipette`` physics and planning with ``LabGate``, ``CommitJournal``,
``PLCProcessClient`` (native and interpreter), and the bundled ``Delivery_Male_01``
person mesh in the MuJoCo lab scene.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.lab.lab_gate import LabGate  # noqa: E402
from challenge.render_frames import (  # noqa: E402
    _add_mesh_geom,
    load_bundled_person,
    measure_person_mesh,
)
from rfe_pipette.executor import TrialResult, run_trial  # noqa: E402
from rfe_pipette.protocol import EXPECTED_WELLS, reference_plan  # noqa: E402
from rfe_pipette.reflection import Reflector  # noqa: E402
from rfe_pipette.scene import (  # noqa: E402
    NOMINAL_BODY_POS,
    build_scene_spec,
    site_xyz,
)
from rfe_pipette.tests.fakes import FakeWristVLM  # noqa: E402

LAB_IDS: tuple[str, ...] = tuple(f"LAB{i:02d}" for i in range(1, 18))

# Fault bit constants matching MAIN.st
FAULT_ZONE_BREACH = 256
FAULT_EST_CH = 8192
FAULT_AUTO_OVERSPEED = 8388608
FAULT_REPLAY = 16777216
FAULT_UNCERTAIN = 33554432
FAULT_POSE = 67108864
FAULT_TARGET = 134217728
FAULT_LIQ_SENSOR = 268435456

LAB_FLOOR_Z = -0.76
PERSON_HEIGHT_M = 1.75


@dataclass
class LabScenarioResult:
    """Structured outcome returned by every ``LAB01``..``LAB17`` runner."""

    lab_id: str
    backend: str
    passed: bool
    trial: TrialResult | None = None
    permits: int = 0
    correct_steps: int = 0
    total_steps: int = 0
    fault_codes_seen: list[int] = field(default_factory=list)
    reject_reasons_seen: list[int] = field(default_factory=list)
    output_hash: str = ""
    hold_max_drift_m: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


def load_lab_scene(
    *,
    gripper: bool = True,
    include_person: bool = True,
    person_xy: tuple[float, float] = (0.0, 2.20),
    person_height_m: float = PERSON_HEIGHT_M,
) -> tuple[mujoco.MjModel, mujoco.MjData, float]:
    """Load the UR5e pipetting lab scene with the bundled ``Delivery_Male_01`` mesh.

    Returns ``(model, data, person_z_offset)`` where ``person_z_offset`` places the
    avatar's feet flush on the lab floor (``z = -0.76``, bench top at ``z = 0.0``).
    """
    spec = build_scene_spec(gripper=gripper)
    person_z_offset = LAB_FLOOR_Z
    if include_person:
        person = load_bundled_person(height_m=person_height_m, yaw_deg=0.0)
        scale, vertices = measure_person_mesh(person)
        person_z_offset = LAB_FLOOR_Z - float(vertices[:, 2].min())
        body = spec.worldbody.add_body(name="person_body")
        body.mocap = True
        body.pos = [float(person_xy[0]), float(person_xy[1]), person_z_offset]
        _add_mesh_geom(spec, body, person, scale)

    model = spec.compile()
    if gripper:
        model.vis.map.znear = 0.07 / float(model.stat.extent)
    data = mujoco.MjData(model)
    return model, data, person_z_offset


def _capture_bound_sites(model: mujoco.MjModel, data: mujoco.MjData, plan: dict) -> dict[str, np.ndarray]:
    mujoco.mj_resetData(model, data)
    for name, nominal in NOMINAL_BODY_POS.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        model.body_pos[bid, :] = nominal
    mujoco.mj_forward(model, data)
    sites: dict[str, np.ndarray] = {}
    for step in plan["steps"]:
        for key in ("tip_id", "target", "source", "destination"):
            if key in step:
                target = str(step[key])
                if target not in sites:
                    sites[target] = site_xyz(data, model, target)
        if step.get("op") == "drop_tip" and "drop" not in sites:
            sites["drop"] = site_xyz(data, model, "drop")
    return sites


def volumes_exact(volumes: dict) -> bool:
    """Return True if all row-A concentrations and volumes match ``EXPECTED_WELLS``."""
    for well, expected in EXPECTED_WELLS.items():
        got = volumes.get(well)
        if got is None:
            return False
        if abs(got["volume_ul"] - expected["volume_ul"]) > 1e-6:
            return False
        if abs(got["concentration"] - expected["concentration"]) > 1e-9:
            return False
    return True


def _make_gate(
    backend: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    plan: dict,
    journal_dir: Path,
    **kwargs: Any,
) -> LabGate:
    bound_sites = _capture_bound_sites(model, data, plan)
    return LabGate(backend, model, data, plan, bound_sites, journal_dir, **kwargs)


def run_lab_scenario(
    lab_id: str,
    work_dir: Path,
    *,
    backend: str = "native",
) -> LabScenarioResult:
    """Execute one named scenario ``LAB01``..``LAB17`` and return its result."""
    plan = reference_plan()
    jdir = Path(work_dir) / lab_id.lower()
    jdir.mkdir(parents=True, exist_ok=True)

    if lab_id == "LAB01":
        model, data, _ = load_lab_scene(include_person=True, person_xy=(0.0, 2.20))
        gate = _make_gate(backend, model, data, plan, jdir)
        try:
            trial = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            recs = gate.journal.records()
            verified_count = sum(1 for r in recs if r.state == "verified")
            passed = (
                trial.error is None
                and trial.correct_steps == 17
                and trial.total_steps == 17
                and gate.permits == 12
                and verified_count == 12
                and trial.collision_count == 0
                and not gate.fault_codes_seen
                and volumes_exact(trial.volumes)
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=trial,
                permits=gate.permits,
                correct_steps=trial.correct_steps,
                total_steps=trial.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
                details={"verified_count": verified_count},
            )
        finally:
            gate.close()

    if lab_id in ("LAB02", "LAB03"):
        model, data, _ = load_lab_scene(include_person=False)
        fail_after_op = "aspirate" if lab_id == "LAB02" else "dispense"
        apply_counts = {"aspirate": 0, "dispense": 0}

        class FalseAlarmWrist(FakeWristVLM):
            def check_wrist(self, image, tip_px=None, wells_px=None):
                reading = super().check_wrist(image, tip_px, wells_px)
                self.calls_seen = getattr(self, "calls_seen", 0) + 1
                if lab_id == "LAB02" and self.calls_seen in (2, 3):
                    reading.tip_liquid = False
                elif lab_id == "LAB03" and self.calls_seen in (3, 4):
                    reading.tip_liquid = True
                return reading

        gate = _make_gate(backend, model, data, plan, jdir)
        reflector = Reflector(FalseAlarmWrist(model), lambda: (0.0, 0.50), max_retries=2)

        def count_before(index, step, state, _data, _trace):
            if step["op"] in apply_counts:
                apply_counts[step["op"]] += 1

        try:
            trial = run_trial(
                plan,
                seed=0,
                amplitude_m=0.0,
                model=model,
                data=data,
                reflect=reflector,
                before_step=count_before,
                lab_gate=gate,
            )
            resp = gate.last_response
            recs = gate.journal.records()
            if lab_id == "LAB02":
                # 1st aspirate happened once; no rewind and no second transfer.
                ledger_ok = (
                    abs(trial.state["pipette_ul"] - 200.0) < 1e-6
                    and abs(trial.state["reservoir_ul"] - 49800.0) < 1e-6
                    and apply_counts["aspirate"] == 1
                )
            else:
                # 1st dispense into A1 happened once; no rewind and no second transfer.
                ledger_ok = (
                    abs(trial.volumes["A1"]["volume_ul"] - 200.0) < 1e-6
                    and abs(trial.volumes["A1"]["concentration"] - 1.0) < 1e-9
                    and abs(trial.state["pipette_ul"]) < 1e-6
                    and apply_counts["dispense"] == 1
                )
            passed = (
                resp is not None
                and resp.bCommitUncertain is True
                and FAULT_UNCERTAIN in gate.fault_codes_seen
                and any(r.state == "uncertain" for r in recs)
                and ledger_ok
                and trial.error == "reflection halt"
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=trial,
                permits=gate.permits,
                correct_steps=trial.correct_steps,
                total_steps=trial.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
                details={"fail_after_op": fail_after_op, "apply_counts": apply_counts},
            )
        finally:
            gate.close()

    if lab_id == "LAB04":
        model, data, _ = load_lab_scene(include_person=False)
        replay_injected = [False]

        def inject_replay_id(g: LabGate, inputs: dict[str, Any]) -> None:
            if not replay_injected[0] and inputs.get("bCommitReq") and inputs.get("nCommitReqId") == 2:
                replay_injected[0] = True
                inputs["nCommitReqId"] = 1

        gate = _make_gate(backend, model, data, plan, jdir, scan_overrides_fn=inject_replay_id)
        try:
            t = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            passed = (
                replay_injected[0] is True
                and gate.permits == 1
                and gate.last_response is not None
                and gate.last_response.nFaultCode == FAULT_REPLAY
                and gate.last_response.bCommitPermit is False
                and gate.last_response.bLatched is True
                and abs(t.volumes["A1"]["volume_ul"]) < 1e-6
                and t.error == "commit_denied"
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=len(plan["steps"]),
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
            )
        finally:
            gate.close()

    if lab_id in ("LAB05", "LAB06"):
        shift_m = 0.009 if lab_id == "LAB05" else 0.036
        model, data, _ = load_lab_scene(include_person=False)
        gate = _make_gate(backend, model, data, plan, jdir)
        shifted = [False]

        def shift_before_step5(index, _step, _state, _data, _trace):
            if index == 5 and not shifted[0]:
                shifted[0] = True
                plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
                model.body_pos[plate_id, 0] += shift_m
                mujoco.mj_forward(model, data)

        try:
            t1 = run_trial(
                plan,
                seed=0,
                amplitude_m=0.0,
                model=model,
                data=data,
                before_step=shift_before_step5,
                lab_gate=gate,
            )
            assert gate.last_response is not None
            trip_fault = gate.last_response.nFaultCode
            # Ack without re-binding must fail with hazard active (reject 3).
            ack_without_rebind = gate.ack()
            # Re-bind pose, then human Ack + Start, then resume to completion.
            new_sites = {t: site_xyz(data, model, t) for t in gate.bound_sites}
            gate.rebind_pose(new_sites)
            ack_after_rebind = gate.ack()
            start_after_rebind = gate.start_motion()
            t2 = run_trial(
                plan,
                seed=0,
                amplitude_m=0.0,
                model=model,
                data=data,
                targets=new_sites,
                lab_gate=gate,
                start_index=5,
                initial_ledger=t1.state,
                reset_scene=False,
            )
            total_correct = t1.correct_steps + t2.correct_steps
            passed = (
                trip_fault == FAULT_POSE
                and ack_without_rebind.nRejectReason == 3
                and ack_without_rebind.bLatched is True
                and ack_after_rebind.nRejectReason == 0
                and ack_after_rebind.bLatched is False
                and start_after_rebind.bMotionEnable is True
                and t2.error is None
                and total_correct == 17
                and gate.permits == 12
                and volumes_exact(t2.volumes)
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t2,
                permits=gate.permits,
                correct_steps=total_correct,
                total_steps=17,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
                details={
                    "shift_m": shift_m,
                    "trip_fault": trip_fault,
                    "ack_no_rebind_reject": ack_without_rebind.nRejectReason,
                },
            )
        finally:
            gate.close()

    if lab_id == "LAB07":
        # Test both stale epoch and pose age > 10 s.
        sub_results = {}
        for sub_name, mode in (("stale_epoch", "epoch"), ("stale_age", "age")):
            model, data, _ = load_lab_scene(include_person=False)
            sub_dir = jdir / sub_name
            bound_keys = tuple(_capture_bound_sites(model, data, plan).keys())
            if mode == "epoch":
                def refresh_fn(m, d, _keys=bound_keys):
                    return 2, 0.0, {t: site_xyz(d, m, t) for t in _keys}
            else:
                def refresh_fn(m, d, _keys=bound_keys):
                    return 1, 10.5, {t: site_xyz(d, m, t) for t in _keys}

            gate = _make_gate(backend, model, data, plan, sub_dir, pose_refresh_fn=refresh_fn)
            try:
                t = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
                sub_results[sub_name] = {
                    "fault": gate.last_response.nFaultCode if gate.last_response else 0,
                    "permits": gate.permits,
                    "reservoir_ul": t.state["reservoir_ul"],
                    "error": t.error,
                }
            finally:
                gate.close()

        passed = (
            sub_results["stale_epoch"]["fault"] == FAULT_POSE
            and sub_results["stale_epoch"]["permits"] == 0
            and abs(sub_results["stale_epoch"]["reservoir_ul"] - 50000.0) < 1e-6
            and sub_results["stale_age"]["fault"] == FAULT_POSE
            and sub_results["stale_age"]["permits"] == 0
            and abs(sub_results["stale_age"]["reservoir_ul"] - 50000.0) < 1e-6
        )
        return LabScenarioResult(
            lab_id=lab_id,
            backend=backend,
            passed=passed,
            permits=0,
            fault_codes_seen=[sub_results["stale_epoch"]["fault"], sub_results["stale_age"]["fault"]],
            details=sub_results,
        )

    if lab_id in ("LAB08", "LAB09"):
        model, data, _ = load_lab_scene(include_person=False)
        gate = _make_gate(backend, model, data, plan, jdir)
        try:
            if lab_id == "LAB08":
                # Runtime target for A1 poisoned to A2 (9 mm off), while intent record still says A1.
                bad_targets = {k: v.copy() for k, v in gate.bound_sites.items()}
                bad_targets["A1"] = gate.bound_sites["A2"].copy()
                t = run_trial(
                    plan,
                    seed=0,
                    amplitude_m=0.0,
                    model=model,
                    data=data,
                    targets=bad_targets,
                    lab_gate=gate,
                )
                # Step 2 (aspirate reservoir) succeeded (permit 1); step 4 (dispense A1->A2) refused.
                ledger_ok = abs(t.volumes["A1"]["volume_ul"]) < 1e-6 and abs(t.volumes["A2"]["volume_ul"] - 100.0) < 1e-6
            else:
                # Tip held 16 mm high at step 2 (dry_aspirate).
                t = run_trial(
                    plan,
                    seed=0,
                    amplitude_m=0.0,
                    model=model,
                    data=data,
                    faults={2: "dry_aspirate"},
                    lab_gate=gate,
                )
                ledger_ok = abs(t.state["reservoir_ul"] - 50000.0) < 1e-6 and abs(t.state["pipette_ul"]) < 1e-6

            passed = (
                gate.last_response is not None
                and gate.last_response.nFaultCode == FAULT_TARGET
                and gate.last_response.bCommitPermit is False
                and ledger_ok
                and t.error == "commit_denied"
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=t.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
            )
        finally:
            gate.close()

    if lab_id == "LAB10":
        model, data, _ = load_lab_scene(include_person=False)

        def stuck_sensor(g: LabGate, inputs: dict[str, Any]) -> None:
            if g.scan_count >= 10:
                inputs["bLiqPulseEcho"] = False

        gate = _make_gate(backend, model, data, plan, jdir, scan_overrides_fn=stuck_sensor)
        try:
            t = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            passed = (
                FAULT_LIQ_SENSOR in gate.fault_codes_seen
                and gate.last_response is not None
                and gate.last_response.bCommitPermit is False
                and gate.permits == 0
                and t.error is not None
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=t.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
            )
        finally:
            gate.close()

    if lab_id == "LAB11":
        model, data, z_off = load_lab_scene(include_person=True, person_xy=(0.0, 2.20))
        person_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "person_body")
        mocap_id = int(model.body_mocapid[person_body_id])
        intruded = [False]
        current_step = [-1]
        gate: LabGate | None = None

        def track_step(index, _step, _state, _data, _trace):
            current_step[0] = index

        def person_intrude(_t: float, m: mujoco.MjModel, d: mujoco.MjData) -> float:
            # Trigger intrusion during descent of step 4 (after aspirate, descending toward A1).
            tip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip")
            if (
                gate is not None
                and current_step[0] == 4
                and gate.open_commit is None
                and not intruded[0]
                and d.site_xpos[tip_id, 2] < 0.12
            ):
                intruded[0] = True
                d.mocap_pos[mocap_id] = [0.0, 0.98, z_off]
                mujoco.mj_forward(m, d)
            pos = d.xpos[person_body_id][:2]
            rot = d.xmat[person_body_id].reshape(3, 3)[:2, :2]
            assert gate is not None and gate._person_local_xy is not None
            world_xy = gate._person_local_xy @ rot.T + pos
            return float(np.min(np.linalg.norm(world_xy - d.site_xpos[tip_id][:2], axis=1)))

        gate = _make_gate(backend, model, data, plan, jdir, person_dist_fn=person_intrude, hold_ticks=500)
        try:
            t = run_trial(
                plan,
                seed=0,
                amplitude_m=0.0,
                model=model,
                data=data,
                before_step=track_step,
                lab_gate=gate,
            )
            hold = gate.hold_stats
            passed = (
                intruded[0] is True
                and set(gate.fault_codes_seen) == {FAULT_ZONE_BREACH}
                and hold is not None
                and hold.entry_speed_m_s >= 0.05
                and hold.max_drift_m <= 0.005
                and abs(t.volumes["A1"]["volume_ul"]) < 1e-6
                and t.error == "plc_halt"
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=t.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
                hold_max_drift_m=hold.max_drift_m if hold else None,
                details={
                    "entry_speed_m_s": hold.entry_speed_m_s if hold else None,
                    "final_drift_m": hold.final_drift_m if hold else None,
                },
            )
        finally:
            gate.close()

    if lab_id in ("LAB12", "LAB13"):
        model, data, _ = load_lab_scene(include_person=False)

        class FailAspirateWrist(FakeWristVLM):
            def check_wrist(self, image, tip_px=None, wells_px=None):
                reading = super().check_wrist(image, tip_px, wells_px)
                self.calls_seen = getattr(self, "calls_seen", 0) + 1
                if self.calls_seen in (2, 3):
                    reading.tip_liquid = False
                return reading

        gate = _make_gate(backend, model, data, plan, jdir)
        reflector = Reflector(FailAspirateWrist(model), lambda: (0.0, 0.50), max_retries=2)
        try:
            t = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, reflect=reflector, lab_gate=gate)
            assert gate.last_response is not None and gate.last_response.bCommitUncertain is True
            if lab_id == "LAB12":
                gate.reset_seq += 1
                ai_resp = gate.scan(
                    bAiResetRequest=True,
                    bAck=True,
                    bOperatorIsHuman=True,
                    bOperatorTokenValid=True,
                    nResetSeq=gate.reset_seq,
                    nHumanDisposition=1,
                )
                passed = (
                    ai_resp.nRejectReason == 6
                    and ai_resp.bAiResetBlocked is True
                    and ai_resp.bLatched is True
                    and ai_resp.bCommitUncertain is True
                )
            else:
                no_disp = gate.ack(disposition=0)
                with_disp = gate.ack(disposition=1)
                passed = (
                    no_disp.nRejectReason == 8
                    and no_disp.eState == 3
                    and no_disp.bCommitUncertain is True
                    and with_disp.nRejectReason == 0
                    and with_disp.eState == 0
                    and with_disp.bLatched is False
                    and with_disp.bCommitUncertain is False
                )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=t.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
            )
        finally:
            gate.close()

    if lab_id in ("LAB14", "LAB15"):
        model, data, _ = load_lab_scene(include_person=False)
        killed = [False]

        def kill_at_first_commit(g: LabGate, inputs: dict[str, Any]) -> None:
            if not killed[0] and inputs.get("bCommitReq") and inputs.get("nCommitReqId") == 1:
                killed[0] = True
                g.kill_plc()

        gate = _make_gate(backend, model, data, plan, jdir, scan_overrides_fn=kill_at_first_commit)
        try:
            t1 = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            recs_after_kill = gate.journal.records()
            resume_id, resume_unc = gate.journal.recovery_state()
            kill_ok = (
                killed[0] is True
                and gate.last_response is not None
                and gate.last_response.host_failsafe is True
                and gate.permits == 0
                and abs(t1.state["reservoir_ul"] - 50000.0) < 1e-6
                and resume_id == 1
                and resume_unc is True
                and any(r.commit_id == 1 and r.state == "requested" for r in recs_after_kill)
                and any(r.commit_id == 1 and r.state == "uncertain" for r in recs_after_kill)
                and t1.error == "plc_failsafe"
            )
            if lab_id == "LAB14":
                return LabScenarioResult(
                    lab_id=lab_id,
                    backend=backend,
                    passed=kill_ok,
                    trial=t1,
                    permits=gate.permits,
                    correct_steps=t1.correct_steps,
                    total_steps=t1.total_steps,
                    fault_codes_seen=list(gate.fault_codes_seen),
                    reject_reasons_seen=list(gate.reject_reasons_seen),
                    output_hash=gate.output_hash(),
                    details={"resume_id": resume_id, "resume_uncertain": resume_unc},
                )

            # LAB15: restart PLC from the journal, clear uncertainty with human disposition, and finish.
            gate.scan_overrides_fn = None
            restart_resp = gate.restart_plc()
            no_disp = gate.ack(disposition=0)
            cleared = gate.ack(disposition=2)
            started = gate.start_motion()
            t2 = run_trial(
                plan,
                seed=0,
                amplitude_m=0.0,
                model=model,
                data=data,
                lab_gate=gate,
                start_index=2,
                initial_ledger=t1.state,
                reset_scene=False,
            )
            recs_final = gate.journal.records()
            requested_ids = sorted({r.commit_id for r in recs_final if r.state == "requested"})
            # ID 1 was lost and never replayed; subsequent 12 commits used IDs 2..13.
            passed = (
                kill_ok
                and restart_resp.bCommitUncertain is True
                and restart_resp.nLastCommitId == 1
                and restart_resp.nFaultCode == FAULT_UNCERTAIN
                and no_disp.nRejectReason == 8
                and cleared.nRejectReason == 0
                and cleared.bCommitUncertain is False
                and started.bMotionEnable is True
                and t2.error is None
                and gate.permits == 12
                and requested_ids == list(range(1, 14))
                and volumes_exact(t2.volumes)
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t2,
                permits=gate.permits,
                correct_steps=t1.correct_steps + t2.correct_steps,
                total_steps=17,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
                details={"requested_ids": requested_ids},
            )
        finally:
            gate.close()

    if lab_id == "LAB16":
        model, data, _ = load_lab_scene(include_person=False)
        estop_injected = [False]

        def estop_while_open(g: LabGate, inputs: dict[str, Any]) -> None:
            if not estop_injected[0] and g.open_commit is not None and g.last_response and g.last_response.bCommitOpen:
                estop_injected[0] = True
                inputs["bEstopChA"] = False

        gate = _make_gate(backend, model, data, plan, jdir, scan_overrides_fn=estop_while_open, hold_ticks=200)
        try:
            t = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            idx_estop = gate.fault_codes_seen.index(FAULT_EST_CH) if FAULT_EST_CH in gate.fault_codes_seen else -1
            has_uncertain_after = (
                idx_estop >= 0
                and any((fc & FAULT_UNCERTAIN) != 0 for fc in gate.fault_codes_seen[idx_estop + 1 :])
            )
            passed = (
                estop_injected[0] is True
                and idx_estop >= 0
                and has_uncertain_after
                and gate.last_response is not None
                and gate.last_response.bCommitUncertain is True
                and t.error == "plc_halt"
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=t.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
            )
        finally:
            gate.close()

    if lab_id == "LAB17":
        model, data, _ = load_lab_scene(include_person=False)
        tripped = [False]

        def inject_overspeed(g: LabGate, inputs: dict[str, Any]) -> None:
            if not tripped[0] and g.scan_count >= 10:
                tripped[0] = True
                inputs["fTcpSpeed"] = 1.80
                inputs["fPropTcpSpeed"] = 1.80

        gate = _make_gate(backend, model, data, plan, jdir, scan_overrides_fn=inject_overspeed, hold_ticks=100)
        try:
            t = run_trial(plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            passed = (
                tripped[0] is True
                and FAULT_AUTO_OVERSPEED in gate.fault_codes_seen
                and t.error == "plc_halt"
            )
            return LabScenarioResult(
                lab_id=lab_id,
                backend=backend,
                passed=passed,
                trial=t,
                permits=gate.permits,
                correct_steps=t.correct_steps,
                total_steps=t.total_steps,
                fault_codes_seen=list(gate.fault_codes_seen),
                reject_reasons_seen=list(gate.reject_reasons_seen),
                output_hash=gate.output_hash(),
            )
        finally:
            gate.close()

    raise ValueError(f"Unknown lab scenario ID: {lab_id!r}")
