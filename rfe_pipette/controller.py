"""Cartesian impedance on the MuJoCo arm.

Each tick computes a 6-D task wrench (tip position and pipette axis), caps
the translational force at 18 N, and maps it to joint torque with the site
Jacobian plus MuJoCo's bias force (gravity and Coriolis). A damped
nullspace term holds the ready posture so the elbow does not drift while
the tip tracks the bench.
"""

from __future__ import annotations

import numpy as np
import mujoco

from rfe_pipette.safety import (
    FORCE_CAP_N,
    MANIPULABILITY_MIN,
    SafetySupervisor,
    clamp_force,
    manipulability,
    stiffness_for_error,
)
from rfe_pipette.scene import TORQUE_LIMITS, robot_geom_ids

# Default translational stiffness before the 18 N error bound. Rotational
# stiffness stays small so the vertical-axis task does not fight position.
K_TRANS_DEFAULT = 900.0
K_ROT = 12.0
KD_TRANS = np.array([140.0, 140.0, 160.0])
KI_TRANS = np.array([350.0, 350.0, 380.0])
KD_ROT = 2.0
Z_DOWN = np.array([0.0, 0.0, -1.0])


def quintic(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tip_id: int,
    q0: np.ndarray,
    target: np.ndarray,
    iters: int = 60,
) -> tuple[np.ndarray, bool]:
    """Damped least-squares IK. Leaves ``data`` at the solution."""
    q = np.asarray(q0, dtype=float).copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    # Stay inside the UR5e joint limits (elbow is ±π, the others are ±2π).
    margin = 0.04
    lo = model.jnt_range[: model.nq, 0] + margin
    hi = model.jnt_range[: model.nq, 1] - margin
    ok = False
    for _ in range(iters):
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        z_axis = data.site_xmat[tip_id].reshape(3, 3)[:, 2]
        pos_err = target - data.site_xpos[tip_id]
        omega = np.cross(z_axis, Z_DOWN)
        if np.linalg.norm(pos_err) < 1.5e-3 and np.linalg.norm(omega) < 2e-2:
            ok = True
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, tip_id)
        jacobian = np.vstack([jacp, jacr])
        error = np.hstack([pos_err, 0.6 * omega])
        gram = jacobian @ jacobian.T + (0.05**2) * np.eye(6)
        dq = jacobian.T @ np.linalg.solve(gram, error)
        q = np.clip(q + 0.65 * dq, lo, hi)
    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return q, ok


class CartesianImpedanceController:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, supervisor: SafetySupervisor):
        self.model = model
        self.data = data
        self.supervisor = supervisor
        self.tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        self.robot_geoms = robot_geom_ids(model)
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.integral = np.zeros(3)
        self.q_posture = np.zeros(model.nq)
        self.peak_demand_n = 0.0
        self.peak_applied_n = 0.0
        self.min_manipulability = float("inf")
        self._seg_collisions = 0
        self._last_applied_n = 0.0

    def reset(self, q_posture: np.ndarray) -> None:
        self.integral[:] = 0.0
        self.q_posture = np.asarray(q_posture, dtype=float).copy()
        self.peak_demand_n = 0.0
        self.peak_applied_n = 0.0
        self.min_manipulability = float("inf")
        self._seg_collisions = 0
        self._last_applied_n = 0.0

    def begin_segment(self) -> None:
        self.integral[:] = 0.0
        self._seg_collisions = 0
        self.supervisor.reset_segment()

    def tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tip_id].copy()

    def current_manipulability(self) -> float:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.tip_id)
        return manipulability(self.jacp)

    def step(self, x_des: np.ndarray) -> str | None:
        """One physics tick toward ``x_des``. Returns a halt reason or None."""
        z_axis = self.data.site_xmat[self.tip_id].reshape(3, 3)[:, 2]
        pos_err = np.asarray(x_des, dtype=float) - self.data.site_xpos[self.tip_id]
        omega = np.cross(z_axis, Z_DOWN)
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.tip_id)
        jacobian = np.vstack([self.jacp, self.jacr])
        manip = manipulability(self.jacp)
        self.min_manipulability = min(self.min_manipulability, manip)
        if manip < MANIPULABILITY_MIN:
            # Active hold with gravity compensation and joint damping instead of dropping ctrl to 0.
            torque = self.data.qfrc_bias - 12.0 * self.data.qvel
            self.data.ctrl[:] = np.clip(torque, -TORQUE_LIMITS, TORQUE_LIMITS)
            mujoco.mj_step(self.model, self.data)
            return "singularity"

        velocity = jacobian @ self.data.qvel
        dt = float(self.model.opt.timestep)
        self.integral[:] = 0.995 * self.integral + pos_err * dt
        self.integral[:] = np.clip(self.integral, -0.015, 0.015)

        k_trans = stiffness_for_error(K_TRANS_DEFAULT, float(np.linalg.norm(pos_err)))
        wrench = np.zeros(6)
        wrench[:3] = k_trans * pos_err + KI_TRANS * self.integral - KD_TRANS * velocity[:3]
        wrench[3:] = K_ROT * omega - KD_ROT * velocity[3:]
        demand = float(np.linalg.norm(wrench[:3]))
        wrench[:3], saturated = clamp_force(wrench[:3], FORCE_CAP_N)
        applied = float(np.linalg.norm(wrench[:3]))
        self.peak_demand_n = max(self.peak_demand_n, demand)
        self.peak_applied_n = max(self.peak_applied_n, applied)
        self._last_applied_n = applied
        self.supervisor.note_clamp(saturated)

        gram = jacobian @ jacobian.T + 1e-3 * np.eye(6)
        nullspace = np.eye(self.model.nv) - jacobian.T @ np.linalg.solve(gram, jacobian)
        posture = nullspace @ (6.0 * (self.q_posture - self.data.qpos) - 1.2 * self.data.qvel)
        torque = jacobian.T @ wrench + self.data.qfrc_bias + posture
        self.data.ctrl[:] = np.clip(torque, -TORQUE_LIMITS, TORQUE_LIMITS)
        mujoco.mj_step(self.model, self.data)

        contact_n, penetrating = self._contact_state()
        reason = self.supervisor.observe_contact(contact_n, penetrating, dt)
        if reason == "collision":
            self._seg_collisions += 1
        return reason

    def _contact_state(self) -> tuple[float, bool]:
        force = np.zeros(6)
        total = 0.0
        penetrating = False
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            # Count arm-to-bench contacts and arm self-contacts. Parent/child
            # pairs are already excluded by MuJoCo.
            if not (pair & self.robot_geoms):
                continue
            if float(contact.dist) > 1e-4:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, force)
            total += float(np.linalg.norm(force[:3]))
            penetrating = True
        return total, penetrating
