"""Closed-loop pipetting safety verification suite: commit journal, LabGate, LAB01-LAB17."""

from __future__ import annotations

from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.lab.commit_journal import CommitJournal  # noqa: E402
from challenge.lab.lab_gate import LabGate  # noqa: E402
from challenge.lab.lab_scenarios import (  # noqa: E402
    LAB_IDS,
    load_lab_scene,
    run_lab_scenario,
    volumes_exact,
)
from rfe_pipette.controller import CartesianImpedanceController, solve_ik  # noqa: E402
from rfe_pipette.executor import run_trial  # noqa: E402
from rfe_pipette.protocol import reference_plan  # noqa: E402
from rfe_pipette.scene import READY_SEED, site_xyz  # noqa: E402


# ---------------------------------------------------------------------------
# 1. CommitJournal unit tests
# ---------------------------------------------------------------------------

def test_commit_journal_lifecycle_and_recovery(tmp_path: Path) -> None:
    journal = CommitJournal(tmp_path)
    assert journal.recovery_state() == (0, False)

    # Normal commit 1: requested -> applied -> verified
    journal.record_requested(1, 2, "aspirate", "reservoir")
    assert journal.recovery_state() == (1, True)
    journal.record_applied(1, 2, "aspirate", "reservoir")
    assert journal.recovery_state() == (1, True)
    journal.record_verified(1, 2, "aspirate", "reservoir")
    assert journal.recovery_state() == (1, False)
    assert journal.next_commit_id() == 2

    # Commit 2: requested, then reply lost -> restart recovers id=2, uncertain=True, next_id=3
    journal.record_requested(2, 4, "dispense", "A1")
    restarted = CommitJournal(tmp_path)
    assert restarted.recovery_state() == (2, True)
    assert restarted.next_commit_id() == 3

    # Human resolves commit 2 -> uncertain clears
    restarted.record_resolved(2, 4, "dispense", "A1", disposition=2)
    assert restarted.recovery_state() == (2, False)
    assert restarted.next_commit_id() == 3


# ---------------------------------------------------------------------------
# 2. Scene & Delivery_Male_01 mesh check + warning slowdown check
# ---------------------------------------------------------------------------

def test_lab_scene_has_bundled_person_mesh_at_bench_scale() -> None:
    model, data, _z_off = load_lab_scene(include_person=True, person_xy=(0.0, 1.00))
    mujoco.mj_forward(model, data)
    assert model.nq == 6 and model.nu == 6

    person_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "person_body")
    assert person_body >= 0
    geoms = [
        g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == person_body
    ]
    assert len(geoms) >= 2
    world_z = []
    for g in geoms:
        assert int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)
        assert int(model.geom_contype[g]) == 0
        assert int(model.geom_conaffinity[g]) == 0
        mid = int(model.geom_dataid[g])
        adr = int(model.mesh_vertadr[mid])
        num = int(model.mesh_vertnum[mid])
        verts = model.mesh_vert[adr : adr + num] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        world_z.append(verts[:, 2])
    all_z = np.concatenate(world_z)
    assert float(all_z.min()) == pytest.approx(-0.76, abs=0.02)
    assert float(all_z.max() - all_z.min()) == pytest.approx(1.75, abs=0.02)


def test_warning_zone_slows_trajectory_execution(tmp_path: Path) -> None:
    plan = reference_plan()
    short_plan = {**plan, "steps": plan["steps"][:2]}

    durations: dict[str, float] = {}
    for label, dist_m in (("clear", 2.50), ("warning", 1.00)):
        model, data, _ = load_lab_scene(include_person=False)
        mujoco.mj_forward(model, data)
        sites = {
            "T1": site_xyz(data, model, "T1"),
            "reservoir": site_xyz(data, model, "reservoir"),
        }
        gate = LabGate(
            "native",
            model,
            data,
            short_plan,
            sites,
            tmp_path / label,
            person_dist_fn=lambda _t, _m, _d, val=dist_m: val,
        )
        try:
            trial = run_trial(short_plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
            assert trial.error is None
            assert trial.correct_steps == 2
            durations[label] = trial.sim_time_s
        finally:
            gate.close()

    assert durations["warning"] > durations["clear"] * 1.8


# ---------------------------------------------------------------------------
# 3. LAB01 native vs interpreter parity (full 17-step closed-loop run)
# ---------------------------------------------------------------------------

def test_lab01_native_vs_interpreter_parity(tmp_path: Path) -> None:
    nat = run_lab_scenario("LAB01", tmp_path / "nat", backend="native")
    itr = run_lab_scenario("LAB01", tmp_path / "itr", backend="interpreter")

    assert nat.passed, f"LAB01 native failed: {nat}"
    assert itr.passed, f"LAB01 interpreter failed: {itr}"
    assert nat.correct_steps == 17 and itr.correct_steps == 17
    assert nat.permits == 12 and itr.permits == 12
    assert volumes_exact(nat.trial.volumes)
    assert volumes_exact(itr.trial.volumes)
    assert nat.output_hash == itr.output_hash


# ---------------------------------------------------------------------------
# 4. LAB01-LAB17 closed-loop scenarios (parametrized per LAB ID)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lab_id", LAB_IDS)
def test_lab_closed_loop_scenario(lab_id: str, tmp_path: Path) -> None:
    res = run_lab_scenario(lab_id, tmp_path, backend="native")
    assert res.passed, f"{lab_id} failed: {res}"
    if lab_id == "LAB11":
        assert res.hold_max_drift_m is not None
        assert res.hold_max_drift_m <= 0.005
        assert res.details["entry_speed_m_s"] is not None
        assert res.details["entry_speed_m_s"] >= 0.05
        assert set(res.fault_codes_seen) == {256}


# ---------------------------------------------------------------------------
# 5. Regression tests for stale pose age (<1 s) and retract non-PLC failure
# ---------------------------------------------------------------------------

def test_refresh_pose_stale_age_early_in_run_trips_pose_fault(tmp_path: Path) -> None:
    plan = reference_plan()
    model, data, _ = load_lab_scene(include_person=False)
    mujoco.mj_forward(model, data)
    sites = {
        s: site_xyz(data, model, s)
        for s in ("T1", "reservoir", "A1", "A2", "A3", "A4", "A5", "A6", "drop")
    }
    seen_ages: list[float] = []

    def capture_commit_age(_g: LabGate, inputs: dict) -> None:
        if inputs.get("bCommitReq"):
            seen_ages.append(float(inputs["fPoseAgeSec"]))

    gate = LabGate(
        "native",
        model,
        data,
        plan,
        sites,
        tmp_path / "stale_age",
        pose_refresh_fn=lambda _m, _d: (1, 10.5, sites),
        scan_overrides_fn=capture_commit_age,
    )
    try:
        gate.boot()
        assert gate.t < 1.0
        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        q_act, ok = solve_ik(model, data, tip_id, READY_SEED, gate.authorised_xyz(2))
        assert ok
        data.qpos[:6] = q_act
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        gate.refresh_pose(model, data)
        assert gate.t < 1.0
        assert gate.pose_timestamp_s < 0.0

        permit, _cid, resp = gate.request_commit(2)
        assert len(seen_ages) == 1
        assert seen_ages[0] >= 10.5
        assert permit is False
        assert resp.bCommitPermit is False
        assert resp.nFaultCode == 67108864
        assert gate.permits == 0
    finally:
        gate.close()


def test_open_commit_non_plc_retract_failure_closes_plc_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = reference_plan()
    short_plan = {**plan, "steps": plan["steps"][:3]}
    model, data, _ = load_lab_scene(include_person=False)
    mujoco.mj_forward(model, data)
    sites = {
        "T1": site_xyz(data, model, "T1"),
        "reservoir": site_xyz(data, model, "reservoir"),
    }
    gate = LabGate("native", model, data, short_plan, sites, tmp_path / "retract_fail")
    orig_step = CartesianImpedanceController.step

    def inject_retract_tracking_fault(self, x_des):
        if gate.open_commit is not None:
            return "tracking"
        return orig_step(self, x_des)

    monkeypatch.setattr(CartesianImpedanceController, "step", inject_retract_tracking_fault)
    try:
        trial = run_trial(short_plan, seed=0, amplitude_m=0.0, model=model, data=data, lab_gate=gate)
        assert trial.error == "tracking"
        assert gate.permits == 1
        assert gate.open_commit is None
        assert gate.last_response is not None
        assert gate.last_response.host_failsafe is False
        assert gate.last_response.bCommitOpen is False
        assert gate.last_response.bCommitUncertain is True
        assert gate.last_response.nFaultCode == 33554432
        assert any(r.state == "uncertain" and r.reason == "tracking" for r in gate.journal.records())
    finally:
        gate.close()


def test_commit_journal_torn_tail_recovers_uncertain_without_id_reuse(tmp_path: Path) -> None:
    """A crash-torn journal tail must fail closed and must not reuse the torn ID."""
    journal = CommitJournal(tmp_path)
    journal.record_requested(1, 2, "aspirate", "reservoir")
    journal.record_applied(1, 2, "aspirate", "reservoir")
    journal.record_verified(1, 2, "aspirate", "reservoir")
    assert journal.recovery_state() == (1, False)

    torn = '{"commit_id":2,"step_index":4,"op":"dispense","target":"A1","state":"requested"'
    with journal.path.open("a", encoding="utf-8") as fh:
        fh.write(torn)
    restarted = CommitJournal(tmp_path)
    resume_id, uncertain = restarted.recovery_state()
    assert resume_id == 2
    assert uncertain is True
    assert restarted.next_commit_id() == 3
    assert all(r.commit_id != 2 for r in restarted.records())


def test_request_commit_remeasures_plate_shift_after_approach(tmp_path: Path) -> None:
    """Pose shift that appears after the step-start refresh must still trip at commit."""
    plan = reference_plan()
    model, data, _ = load_lab_scene(include_person=False)
    mujoco.mj_forward(model, data)
    sites = {
        s: site_xyz(data, model, s)
        for s in ("T1", "reservoir", "A1", "A2", "A3", "A4", "A5", "A6", "drop")
    }
    seen_shifts: list[float] = []

    def capture_commit_shift(_g: LabGate, inputs: dict) -> None:
        if inputs.get("bCommitReq"):
            seen_shifts.append(float(inputs["fPoseShiftM"]))

    gate = LabGate(
        "native",
        model,
        data,
        plan,
        sites,
        tmp_path / "toctou_shift",
        scan_overrides_fn=capture_commit_shift,
    )
    try:
        gate.boot()
        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        q_act, ok = solve_ik(model, data, tip_id, READY_SEED, gate.authorised_xyz(4))
        assert ok
        data.qpos[:6] = q_act
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        gate.refresh_pose(model, data)
        assert gate.pose_shift_m < 0.002

        plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate")
        model.body_pos[plate_id, 0] += 0.009
        mujoco.mj_forward(model, data)

        permit, _cid, resp = gate.request_commit(4)
        assert len(seen_shifts) == 1
        assert seen_shifts[0] >= 0.009 - 1e-9
        assert permit is False
        assert resp.bCommitPermit is False
        assert resp.nFaultCode == 67108864
        assert gate.permits == 0
    finally:
        gate.close()
