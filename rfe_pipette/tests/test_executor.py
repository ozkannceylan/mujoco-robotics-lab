"""One nominal trial and one shifted trial in MuJoCo."""

from __future__ import annotations

from rfe_pipette.executor import run_trial
from rfe_pipette.protocol import EXPECTED_WELLS, reference_plan
from rfe_pipette.safety import FORCE_CAP_N


def _volumes_ok(volumes: dict) -> bool:
    for well, expected in EXPECTED_WELLS.items():
        got = volumes[well]
        if abs(got["volume_ul"] - expected["volume_ul"]) > 1e-6:
            return False
        if abs(got["concentration"] - expected["concentration"]) > 1e-9:
            return False
    return True


def test_nominal_trial_meets_the_demo_targets():
    trial = run_trial(reference_plan(), seed=0, amplitude_m=0.0, trace_dt=0.1)
    assert trial.error is None
    assert trial.correct_steps == trial.total_steps == 17
    assert trial.collision_count == 0
    assert trial.peak_applied_force_n < FORCE_CAP_N
    assert trial.clamp_events == 0
    assert _volumes_ok(trial.volumes)
    liquid = [snap for snap in trial.trace or [] if snap["op"] in ("aspirate", "dispense")]
    at_target = [snap for snap in liquid if snap["phase"] == "at_target"]
    assert at_target
    for snap in at_target:
        assert snap["banner"].startswith(("aspirate", "dispense"))
    for snap in liquid:
        if snap["phase"] in ("approach", "descend", "retract"):
            assert not snap["banner"].startswith(("aspirate", "dispense"))


def test_shifted_labware_still_completes():
    trial = run_trial(reference_plan(), seed=2, trial_index=1, amplitude_m=0.012)
    assert trial.error is None
    assert trial.correct_step_share >= 0.90
    assert trial.collision_count == 0
    assert trial.peak_applied_force_n < FORCE_CAP_N
    assert _volumes_ok(trial.volumes)
