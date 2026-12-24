"""Pure safety-supervisor checks, no simulator."""

from __future__ import annotations

import numpy as np

from rfe_pipette.safety import (
    FORCE_CAP_N,
    JERK_MAX_M_S3,
    MAX_SPEED_M_S,
    QUINTIC_PEAK_SHAPE,
    clamp_force,
    clamp_stiffness,
    in_workspace,
    minimum_duration,
    scale_duration,
    speed_duration,
    stiffness_for_error,
)


def test_force_clamp_keeps_direction_and_caps_norm():
    force, saturated = clamp_force(np.array([30.0, 40.0, 0.0]))
    assert saturated
    assert abs(np.linalg.norm(force) - FORCE_CAP_N) < 1e-9
    assert abs(force[0] / 30.0 - force[1] / 40.0) < 1e-9
    small, saturated_small = clamp_force(np.array([1.0, 0.0, 0.0]))
    assert not saturated_small
    assert small[0] == 1.0


def test_stiffness_envelope_and_force_bound():
    k_trans, k_rot = clamp_stiffness(9_000.0, 0.01)
    assert k_trans == 1500.0
    assert k_rot == 0.5
    # 10 cm of error at the default gain would demand more than 18 N,
    # so the supervisor lowers K until K * error == 18 N.
    assert stiffness_for_error(900.0, 0.10) == FORCE_CAP_N / 0.10
    assert stiffness_for_error(200.0, 0.01) == 200.0


def test_jerk_limit_scales_duration_and_keeps_the_distance_term():
    distance = 0.30
    requested = 0.05
    scaled = scale_duration(distance, requested)
    assert scaled > requested
    assert scaled + 1e-12 >= minimum_duration(distance)
    assert minimum_duration(distance) == (60.0 * distance / JERK_MAX_M_S3) ** (1.0 / 3.0)
    # A already-slow request is not shortened, so the path is not sped up.
    assert scale_duration(distance, 10.0) == 10.0


def test_duration_caps_quintic_peak_speed_not_only_the_average():
    distance = 0.30
    duration = scale_duration(distance, distance / MAX_SPEED_M_S)
    assert duration == speed_duration(distance)
    assert duration > distance / MAX_SPEED_M_S
    peak_speed = QUINTIC_PEAK_SHAPE * distance / duration
    assert abs(peak_speed - MAX_SPEED_M_S) < 1e-12
    # The old average-only duration would peak at 1.875 times the limit.
    assert QUINTIC_PEAK_SHAPE * distance / (distance / MAX_SPEED_M_S) > MAX_SPEED_M_S


def test_workspace_box():
    assert in_workspace(np.array([0.0, 0.45, 0.12]))
    assert not in_workspace(np.array([1.4, 0.0, 0.12]))
    assert not in_workspace(np.array([0.0, 0.45, -0.05]))
