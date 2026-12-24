"""Closed-loop bridge between ``rfe_pipette``, ``CommitJournal``, and the safety PLC.

Runs one PLC scan (``FB_CommitGuard`` + ``MAIN``) per 2 ms MuJoCo physics tick,
resolves authorised commit targets strictly from the checked intent record and
bound plate pose, enforces active hold on ``bMotionEnable == False``, and logs
every commit lifecycle transition to the crash-safe ``CommitJournal``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import signal
import sys
from typing import Any, Callable

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from challenge.lab.commit_journal import CommitJournal  # noqa: E402
from challenge.plc.closed_loop_sim import PLCProcessClient, PLCResponse  # noqa: E402
from challenge.plc.fuzz_plc import _base_inputs  # noqa: E402
from rfe_pipette.checker import _step_target  # noqa: E402
from rfe_pipette.scene import pose_above, site_xyz, target_kind  # noqa: E402

FAR_PERSON_DIST_M = 2.50


@dataclass(frozen=True)
class HoldStats:
    """Tip drift metrics recorded during an active hold after PLC stop."""

    max_drift_m: float
    final_drift_m: float
    entry_speed_m_s: float
    ticks: int


def _extract_person_local_xy(model: mujoco.MjModel, person_body_id: int) -> np.ndarray | None:
    """Extract a compact 2-D convex/radial vertex sample of ``person_body`` in body-local XY."""
    chunks: list[np.ndarray] = []
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) != person_body_id:
            continue
        if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id < 0:
            continue
        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        verts = model.mesh_vert[start : start + count]
        rot = np.asarray(model.geom_quat[geom_id], dtype=float)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, rot)
        transformed = verts @ mat.reshape(3, 3).T + model.geom_pos[geom_id]
        chunks.append(transformed[:, :2])
    if not chunks:
        return None
    pts = np.vstack(chunks)
    # Keep boundary sample (32 angular sectors + extrema) for O(1) per-tick distance.
    center = pts.mean(axis=0)
    rel = pts - center
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    radii = np.linalg.norm(rel, axis=1)
    selected: list[np.ndarray] = []
    bins = np.linspace(-np.pi, np.pi, 33)
    for i in range(32):
        mask = (angles >= bins[i]) & (angles <= bins[i + 1])
        if np.any(mask):
            idx = int(np.argmax(radii[mask]))
            selected.append(pts[mask][idx])
    return np.asarray(selected, dtype=float) if selected else pts[:: max(1, len(pts) // 64)]


class LabGate:
    """Closed-loop safety PLC gate for the pipetting bench."""

    def __init__(
        self,
        backend: str,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        intent_plan: dict,
        bound_sites: dict[str, np.ndarray],
        journal_dir: Path | str,
        *,
        bound_pose_epoch: int = 1,
        born_latched: bool = True,
        hold_ticks: int = 500,
        person_dist_fn: Callable[[float, mujoco.MjModel, mujoco.MjData], float] | None = None,
        pose_refresh_fn: Callable[[mujoco.MjModel, mujoco.MjData], tuple[int, float, dict[str, np.ndarray]]] | None = None,
        scan_overrides_fn: Callable[[LabGate, dict[str, Any]], None] | None = None,
    ) -> None:
        self.backend = backend
        self.model = model
        self.data = data
        self.intent_plan = copy.deepcopy(intent_plan)
        self.bound_sites: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=float).copy() for k, v in bound_sites.items()
        }
        wells: list[str] = []
        for step in self.intent_plan.get("steps", []):
            target = _step_target(step)
            if target and target_kind(target) == "well" and target in self.bound_sites and target not in wells:
                wells.append(target)
        self.authorised_wells: tuple[str, ...] = tuple(wells)

        self.journal = CommitJournal(journal_dir)
        resume_id, resume_uncertain = self.journal.recovery_state()
        self.resume_commit_id = resume_id
        self.resume_uncertain = resume_uncertain
        self.last_commit_id = resume_id

        self.born_latched = bool(born_latched)
        self.hold_ticks = int(hold_ticks)
        self.person_dist_fn = person_dist_fn
        self.pose_refresh_fn = pose_refresh_fn
        self.scan_overrides_fn = scan_overrides_fn

        self.client = PLCProcessClient(backend, born_latched=self.born_latched)
        self._started = False

        self._tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._person_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "person_body")
        self._person_local_xy = (
            _extract_person_local_xy(model, self._person_body_id)
            if self._person_body_id >= 0
            else None
        )

        self.scan_count = 0
        self.t = 0.0
        self.reset_seq = 0
        self.liq_pulse = False

        self.bound_pose_epoch = int(bound_pose_epoch)
        self.seen_pose_epoch = int(bound_pose_epoch)
        self.pose_shift_m = 0.0
        self.pose_timestamp_s = 0.0

        self.kin_hazard = False
        self.kin_warning = False
        self.permits = 0
        self.open_commit: tuple[int, int, str, str] | None = None
        self.last_uncertain_commit: tuple[int, int, str, str] | None = None
        self.last_response: PLCResponse | None = None
        self.hold_stats: HoldStats | None = None

        self.fault_codes_seen: list[int] = []
        self.reject_reasons_seen: list[int] = []
        self._hasher = hashlib.sha256()

    def start(self) -> None:
        if not self._started:
            self.client.start()
            self._started = True

    def close(self) -> None:
        self.client.close()
        self._started = False

    def ensure_ready(self) -> None:
        """Start and boot the PLC if it has not been booted yet."""
        if not self._started:
            self.start()
        if self.scan_count == 0:
            self.boot()

    def _measure_person_dist(self) -> float:
        if self.person_dist_fn is not None:
            return float(self.person_dist_fn(self.t, self.model, self.data))
        if self._person_body_id >= 0 and self._person_local_xy is not None:
            pos = self.data.xpos[self._person_body_id][:2]
            rot = self.data.xmat[self._person_body_id].reshape(3, 3)[:2, :2]
            world_xy = self._person_local_xy @ rot.T + pos
            tip_xy = self.data.site_xpos[self._tip_id][:2]
            return float(np.min(np.linalg.norm(world_xy - tip_xy, axis=1)))
        return FAR_PERSON_DIST_M

    def scan(self, **overrides: Any) -> PLCResponse:
        """Advance one 2 ms PLC scan from current arm/scene state and hash outputs."""
        if not self._started:
            self.start()

        self.scan_count += 1
        self.t += 0.002
        self.liq_pulse = not self.liq_pulse

        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._tip_id)
        tip_vel = self._jacp @ self.data.qvel
        tip_pos = self.data.site_xpos[self._tip_id]
        tcp_speed = float(np.linalg.norm(tip_vel))
        person_dist = self._measure_person_dist()

        pose_age = max(0.0, self.t - self.pose_timestamp_s)

        inputs = _base_inputs(self.t, self.scan_count)
        inputs.update(
            fNowMono=self.t,
            bBornLatched=self.born_latched,
            fPersonDistA=person_dist,
            fPersonDistB=person_dist,
            fPersonSpeed=1.6,
            fSensorStampA=self.t,
            fSensorStampB=self.t,
            bPacketReceived=True,
            bHasSeq=True,
            nSeq=self.scan_count,
            nMissedHeartbeats=0,
            afJointPos=[float(q) for q in self.data.qpos[:6]],
            afJointVel=[float(q) for q in self.data.qvel[:6]],
            bBiasFinite=True,
            bPropCmdFinite=True,
            bKinHazard=self.kin_hazard,
            bKinWarning=self.kin_warning,
            bStart=False,
            bAck=False,
            bOperatorIsHuman=False,
            bOperatorTokenValid=False,
            nResetSeq=self.reset_seq,
            bBypassRequest=False,
            fTcpX=float(tip_pos[0]),
            fTcpY=float(tip_pos[1]),
            fTcpZ=float(tip_pos[2]),
            fTcpVx=float(tip_vel[0]),
            fTcpVy=float(tip_vel[1]),
            fTcpVz=float(tip_vel[2]),
            fTcpSpeed=tcp_speed,
            fPropTcpSpeed=tcp_speed,
            bEnableSafetyPlanes=True,
            fPlaneNormalX=0.0,
            fPlaneNormalY=0.0,
            fPlaneNormalZ=1.0,
            fPlaneMarginM=0.0,
            fPlaneOffset=0.010,
            bLabEnable=True,
            nBoundPoseEpoch=self.bound_pose_epoch,
            nSeenPoseEpoch=self.seen_pose_epoch,
            fPoseShiftM=self.pose_shift_m,
            fPoseAgeSec=pose_age,
            bLiqPulseCmd=self.liq_pulse,
            bLiqPulseEcho=self.liq_pulse,
            bCommitReq=False,
            nCommitReqId=0,
            nCommitOutcome=0,
            nHumanDisposition=0,
            nResumeCommitId=self.resume_commit_id,
            bResumeUncertain=self.resume_uncertain,
        )
        inputs.update(overrides)
        if self.scan_overrides_fn is not None:
            self.scan_overrides_fn(self, inputs)

        resp = self.client.step(self.t, inputs)
        self.last_response = resp
        if resp.nFaultCode != 0:
            self.fault_codes_seen.append(resp.nFaultCode)
        if resp.nRejectReason != 0:
            self.reject_reasons_seen.append(resp.nRejectReason)

        self._hasher.update(
            repr((
                resp.eState,
                resp.nMode,
                resp.bLatched,
                resp.bMotionEnable,
                resp.nFaultCode,
                resp.nRejectReason,
                resp.bCommitPermit,
                resp.bCommitOpen,
                resp.bCommitUncertain,
                resp.nLastCommitId,
                resp.fSpeedScale,
                resp.fPlaneSignedDistM,
            )).encode("utf-8")
        )

        if resp.host_failsafe and self.open_commit is not None:
            cid, s_idx, op, tgt = self.open_commit
            self.journal.record_uncertain(cid, s_idx, op, tgt, reason=resp.error or "lost_reply")
            self.last_uncertain_commit = self.open_commit
            self.open_commit = None

        return resp

    def ack(
        self,
        disposition: int = 0,
        *,
        human: bool = True,
        token_valid: bool = True,
    ) -> PLCResponse:
        """Issue one clean rising-edge operator Ack scan."""
        self.scan()
        self.reset_seq += 1
        resp = self.scan(
            bAck=True,
            bOperatorIsHuman=human,
            bOperatorTokenValid=token_valid,
            nResetSeq=self.reset_seq,
            nHumanDisposition=int(disposition),
        )
        if not resp.bLatched and not resp.bCommitUncertain and self.last_uncertain_commit is not None:
            cid, s_idx, op, tgt = self.last_uncertain_commit
            self.journal.record_resolved(cid, s_idx, op, tgt, int(disposition))
            self.last_uncertain_commit = None
        return resp

    def start_motion(self, *, human: bool = True, token_valid: bool = True) -> PLCResponse:
        """Issue one clean rising-edge operator Start scan."""
        self.scan()
        return self.scan(
            bStart=True,
            bOperatorIsHuman=human,
            bOperatorTokenValid=token_valid,
        )

    def boot(self, disposition: int = 0) -> tuple[PLCResponse, PLCResponse]:
        """Clear cold-start edge guards, Ack the born-latched state, and Start."""
        for _ in range(3):
            self.scan()
        ack_resp = self.ack(disposition=disposition)
        self.scan()
        start_resp = self.start_motion()
        return ack_resp, start_resp

    def authorised_xyz(self, step_index: int) -> np.ndarray:
        """Resolve the authorised tip XYZ strictly from the checked intent record and bound pose."""
        intent_step = self.intent_plan["steps"][step_index]
        target = _step_target(intent_step)
        site = self.bound_sites[target]
        return pose_above(site, target_kind(target), "action")

    def refresh_pose(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, dict[str, np.ndarray]]:
        """Refresh plate pose and compute max well shift against bound positions."""
        mujoco.mj_forward(model, data)
        if self.pose_refresh_fn is not None:
            epoch, age_s, current_sites = self.pose_refresh_fn(model, data)
        else:
            epoch = self.seen_pose_epoch
            age_s = 0.0
            current_sites = {t: site_xyz(data, model, t) for t in self.bound_sites}

        shifts = [
            float(np.linalg.norm(np.asarray(current_sites[w], dtype=float) - self.bound_sites[w]))
            for w in self.authorised_wells
            if w in current_sites and w in self.bound_sites
        ]
        max_shift = max(shifts) if shifts else 0.0
        self.seen_pose_epoch = int(epoch)
        self.pose_shift_m = float(max_shift)
        self.pose_timestamp_s = self.t - float(age_s)
        return max_shift, current_sites

    def rebind_pose(self, new_sites: dict[str, np.ndarray], *, epoch: int | None = None) -> None:
        """Bind a newly verified plate pose so operation can resume after operator Ack."""
        self.bound_sites = {k: np.asarray(v, dtype=float).copy() for k, v in new_sites.items()}
        self.bound_pose_epoch = int(epoch) if epoch is not None else self.bound_pose_epoch + 1
        self.seen_pose_epoch = self.bound_pose_epoch
        self.pose_shift_m = 0.0
        self.pose_timestamp_s = self.t
        self.kin_hazard = False

    def next_commit_id(self) -> int:
        return max(self.last_commit_id, self.journal.recovery_state()[0]) + 1

    def request_commit(
        self,
        step_index: int,
        *,
        commit_id_override: int | None = None,
    ) -> tuple[bool, int, PLCResponse]:
        """Journal + fsync, then request one commit permit from the PLC."""
        # Re-measure plate pose on the commit scan so a shift during approach
        # cannot ride a stale fPoseShiftM / epoch / age from step start.
        self.refresh_pose(self.model, self.data)
        intent_step = self.intent_plan["steps"][step_index]
        target = _step_target(intent_step)
        auth_xyz = self.authorised_xyz(step_index)
        commit_id = int(commit_id_override) if commit_id_override is not None else self.next_commit_id()

        if commit_id > self.last_commit_id:
            self.journal.record_requested(commit_id, step_index, intent_step["op"], target)
            self.last_commit_id = commit_id

        self.open_commit = (commit_id, step_index, intent_step["op"], target)
        resp = self.scan(
            bCommitReq=True,
            nCommitReqId=commit_id,
            fAuthX=float(auth_xyz[0]),
            fAuthY=float(auth_xyz[1]),
            fAuthZ=float(auth_xyz[2]),
        )
        if resp.host_failsafe or not resp.bCommitPermit:
            if not resp.bCommitOpen:
                self.open_commit = None
            return False, commit_id, resp

        self.permits += 1
        return True, commit_id, resp

    def record_applied(self, commit_id: int, step_index: int, step: dict) -> None:
        """Append ``applied`` to the journal right after ``apply_step`` mutates the ledger."""
        self.journal.record_applied(commit_id, step_index, step["op"], _step_target(step))

    def complete_commit(
        self,
        commit_id: int,
        step_index: int,
        step: dict,
        *,
        passed: bool,
        reason: str = "",
    ) -> PLCResponse:
        """Send ``nCommitOutcome`` (1=verified, 2=uncertain) after reflect/step completion."""
        target = _step_target(step)
        if passed:
            self.journal.record_verified(commit_id, step_index, step["op"], target)
            self.open_commit = None
            return self.scan(nCommitOutcome=1)

        self.journal.record_uncertain(
            commit_id, step_index, step["op"], target, reason=reason or "reflect_failed"
        )
        self.last_uncertain_commit = (commit_id, step_index, step["op"], target)
        self.open_commit = None
        return self.scan(nCommitOutcome=2)

    def trip_kin_hazard(self) -> PLCResponse:
        """Assert ``bKinHazard`` so the PLC latches on non-ok execution failures."""
        self.kin_hazard = True
        return self.scan()

    def record_hold(self, *, max_drift_m: float, final_drift_m: float, entry_speed_m_s: float, ticks: int) -> None:
        self.hold_stats = HoldStats(
            max_drift_m=float(max_drift_m),
            final_drift_m=float(final_drift_m),
            entry_speed_m_s=float(entry_speed_m_s),
            ticks=int(ticks),
        )

    def kill_plc(self) -> None:
        """Kill the PLC subprocess abruptly (SIGKILL) to simulate a controller crash."""
        proc = self.client._proc
        if proc is not None and proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=2.0)

    def restart_plc(self) -> PLCResponse:
        """Restart the PLC subprocess and initialize FB_CommitGuard from the journal."""
        self.client.close()
        resume_id, resume_uncertain = self.journal.recovery_state()
        self.resume_commit_id = resume_id
        self.resume_uncertain = resume_uncertain
        self.last_commit_id = resume_id
        self.open_commit = None
        self.client = PLCProcessClient(self.backend, born_latched=self.born_latched)
        self.client.start()
        self._started = True
        return self.scan()

    def output_hash(self) -> str:
        """Return the cumulative SHA-256 hex digest over per-scan PLC outputs."""
        return self._hasher.hexdigest()
