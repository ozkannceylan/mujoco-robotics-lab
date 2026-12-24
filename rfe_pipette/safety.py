"""Deterministic safety supervisor for the pipette task.

Channels follow the AIC safety contract in ``architecture.md`` §3.8:

1. Translational force is hard-capped at 18 N.
2. Commanded impedance stiffness is clamped to a fixed envelope, then
   reduced so that ``K * position_error`` cannot demand more than 18 N.
3. Rest-to-rest moves are slowed so quintic peak jerk stays at or below
   5 m/s^3 and quintic peak speed stays at or below 0.15 m/s. The
   displacement is kept; only the duration grows.
4. Motion halts when the positional manipulability drops below 0.05.
5. A contact force above 25 N held for more than 0.05 s halts the step.

Workspace limits and MuJoCo contact counts are checked alongside those
channels. This module does not replace ``aic_solution.safety``, which is
still the Phase E stub for the cable task.
"""

from __future__ import annotations

import numpy as np

FORCE_CAP_N = 18.0
JERK_MAX_M_S3 = 5.0
MAX_SPEED_M_S = 0.15
# Peak of d/du (10 u^3 - 15 u^4 + 6 u^5) is 15/8 at u = 1/2.
# Peak speed is therefore (15/8) * distance / duration, not distance / duration.
QUINTIC_PEAK_SHAPE = 15.0 / 8.0
MIN_SEGMENT_S = 0.35
MANIPULABILITY_MIN = 0.05
CONTACT_ANOMALY_N = 25.0
CONTACT_ANOMALY_S = 0.05
K_TRANS_RANGE = (50.0, 1500.0)
K_ROT_RANGE = (0.5, 40.0)

# Bench box the tip is allowed to enter, in the UR5e base frame, metres.
# The Menagerie home pose reaches toward +Y; labware lives in that volume.
WORKSPACE_MIN = np.array([-0.35, 0.22, 0.015])
WORKSPACE_MAX = np.array([0.40, 0.65, 0.42])


def clamp_stiffness(k_trans: float, k_rot: float) -> tuple[float, float]:
    """Clamp a commanded stiffness pair to the declared envelope."""
    kt = float(np.clip(k_trans, K_TRANS_RANGE[0], K_TRANS_RANGE[1]))
    kr = float(np.clip(k_rot, K_ROT_RANGE[0], K_ROT_RANGE[1]))
    return kt, kr


def stiffness_for_error(k_default: float, pos_error_norm: float, force_cap: float = FORCE_CAP_N) -> float:
    """``min(K_default, force_cap / |error|)`` after the envelope clamp."""
    k_default, _ = clamp_stiffness(k_default, K_ROT_RANGE[0])
    k_force = force_cap / max(float(pos_error_norm), 1e-3)
    return min(k_default, k_force)


def minimum_duration(distance_m: float, jerk_max: float = JERK_MAX_M_S3) -> float:
    """Duration of a rest-to-rest quintic whose peak jerk is ``jerk_max``.

    For ``s(u) = 10 u^3 - 15 u^4 + 6 u^5`` the peak jerk is ``60 * D / T^3``.
    """
    distance = max(float(distance_m), 1e-4)
    return (60.0 * distance / jerk_max) ** (1.0 / 3.0)


def speed_duration(distance_m: float, max_speed: float = MAX_SPEED_M_S) -> float:
    """Duration whose quintic peak speed is ``max_speed``.

    ``distance / max_speed`` would only cap the average speed. The quintic
    used by the executor peaks at ``QUINTIC_PEAK_SHAPE`` times the average.
    """
    distance = max(float(distance_m), 0.0)
    if distance == 0.0 or max_speed <= 0.0:
        return 0.0
    return QUINTIC_PEAK_SHAPE * distance / max_speed


def scale_duration(distance_m: float, requested_s: float) -> float:
    """Grow the segment duration so jerk and peak-speed limits hold.

    The Cartesian displacement is unchanged. A too-short request is scaled
    up instead of clipping the direction of the move.
    """
    distance = max(float(distance_m), 0.0)
    needed = max(
        minimum_duration(distance),
        speed_duration(distance),
        MIN_SEGMENT_S if distance > 1e-4 else 0.0,
    )
    return max(float(requested_s), needed)


def in_workspace(xyz: np.ndarray) -> bool:
    point = np.asarray(xyz, dtype=float)
    return bool(np.all(point >= WORKSPACE_MIN) and np.all(point <= WORKSPACE_MAX))


def manipulability(jacp: np.ndarray) -> float:
    """Yoshikawa measure of the 3xN positional Jacobian, in metres."""
    gram = jacp @ jacp.T
    det = float(np.linalg.det(gram))
    return float(np.sqrt(max(det, 0.0)))


def clamp_force(force_xyz: np.ndarray, cap_n: float = FORCE_CAP_N) -> tuple[np.ndarray, bool]:
    """Scale a force vector so its norm is at most ``cap_n``. Direction is kept."""
    force = np.asarray(force_xyz, dtype=float).copy()
    norm = float(np.linalg.norm(force))
    if norm > cap_n:
        force *= cap_n / norm
        return force, True
    return force, False


class SafetySupervisor:
    """Stateful half of the supervisor: contact-anomaly timing and counters."""

    def __init__(self) -> None:
        self.anomaly_s = 0.0
        self.clamp_events = 0
        self.collision_events = 0
        self._in_contact = False

    def reset_trial(self) -> None:
        self.anomaly_s = 0.0
        self.clamp_events = 0
        self.collision_events = 0
        self._in_contact = False

    def reset_segment(self) -> None:
        self.anomaly_s = 0.0

    def observe_contact(self, contact_force_n: float, penetrating: bool, dt: float) -> str | None:
        """Update anomaly timer and collision rising edges.

        Returns ``contact_anomaly`` or ``collision``, or None.
        """
        if contact_force_n > CONTACT_ANOMALY_N:
            self.anomaly_s += dt
        else:
            self.anomaly_s = 0.0
        if penetrating:
            if not self._in_contact:
                self.collision_events += 1
                self._in_contact = True
                return "collision"
        else:
            self._in_contact = False
        if self.anomaly_s > CONTACT_ANOMALY_S:
            return "contact_anomaly"
        return None

    def note_clamp(self, saturated: bool) -> None:
        if saturated:
            self.clamp_events += 1
