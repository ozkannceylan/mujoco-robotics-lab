# Drawerrr AI Mobility & Physical AI Safety Challenge

A deterministic, pre-action physical AI safety gate for closed-loop robotic actuation, demonstrated on the Universal Robots UR5e in MuJoCo + Pinocchio (`lab-2-Ur5e-robotics-lab` / `lab-4-motion-planning` assets).

---

## 1. Project Overview

Modern embodied AI planners and neural policies can propose unsafe joint velocities, lose sensor freshness silently, or continue pushing into workspace obstacles when perception degrades. This package implements a standalone, pre-action **`SafetyGate`** (`challenge/safety_gate.py`) that sits directly between any upstream planner/VLA policy and the physical actuator interface (`ctrl`), enforcing deterministic physical invariants at `500 Hz` (`dt = 0.002 s`):

- **ISO 13855 Speed & Separation Monitoring:** Computes dynamic protective separation distance `S = v_person * (T_detect + T_stop) + C + Z_robot` (with human walking speed `v_person` floored at `1.6 m/s`), a non-latching `WARNING_SLOWDOWN` velocity-scaling band, and a hard `HALTED_WAIT_HUMAN` trip on zone entry.
- **Monotonic-Clock Sensor Watchdog:** Computes sensor age exclusively from the gate's own monotonic clock (`now_mono - last_good_rx_mono`), never trusting self-reported sensor timestamps. Rejects `NaN`/`Inf`, out-of-range readings, stale packets, missed heartbeats, backwards timestamps/sequence numbers, and `dt <= 0`.
- **Kinematic, Dynamic & Obstacle Guards:** Wraps [`lab-2-Ur5e-robotics-lab/src/b3_constraints.py`](../lab-2-Ur5e-robotics-lab/src/b3_constraints.py) (velocity scaling, torque saturation, Pinocchio self-collision checking, and joint-limit clamping) with a `dt > 0` and finiteness guard, directional step-level joint-limit abort (permits backing out of a limit buffer while aborting motion further into it), and `ObstacleMonitor` (`"lab4"` backend when Robotiq 2F-85 XML is present, or `"mjspec_fallback"` via `MjSpec` + `lab4_common.OBSTACLES` + `TABLE_SPEC` + `mujoco.mj_geomDistance`).
- **Model-Aware Single-Expression Command Gate:** Evaluates `cmd = full_cmd if permit_full else (slow_cmd if permit_slow else hold_cmd)`. In the mandatory `else` branch, `hold_cmd` issues gravity-compensated hold targets (`q_hold + qfrc_bias / Kp` for position servos, `g(q) - Kd * qd` for torque motors) — never raw `ctrl = 0` on a position-servo robot.
- **Latched Rising-Edge Human Handoff:** Separates live-world readiness (`reset_ok`) from latched permission (`run_permissive = reset_ok and not latched`). Hazards never auto-restart when cleared; recovery requires `source == "human_operator"`, a valid token, `reset_ok == True`, and a clean `False -> True` rising edge on `ack` (ignoring stuck/held-down buttons, rejecting `ack` during active hazards, and blocking/logging `bypass=True`, non-human tokens, or motion commands attempted while latched).

---

## 2. Challenge Approach & Safeguard Insertion Point

```
Upstream Planner / Policy (ProposedCmd)
                 │
                 ▼
┌────────────────────────────────────────────────────────┐
│  SafetyGate.step(SensorFrame, OperatorInput, Proposed) │
│   1. Monotonic dt & Watchdog (age from gate clock)     │
│   2. Protective Zone S & ObstacleMonitor clearance     │
│   3. Directional Limit Abort & b3_constraints wrapper  │
│   4. Latch + Rising-Edge Human Handoff State Machine   │
│   5. cmd = full if permit_full else (slow else hold)   │
└────────────────────────────────────────────────────────┘
                 │  Command.ctrl (model-aware servo/motor)
                 ▼
       MuJoCo Physics / Actuator Bus
```

### Consumer-Device Safeguard Bridge

Although demonstrated on a 6-DOF UR5e arm, the exact **pre-action gate + monotonic watchdog + latched rising-edge human handoff** pattern maps directly onto consumer mobility and home robotics platforms:

| Consumer Device | Equivalent Pre-Action Insertion Point | Protective Zone & Watchdog Mapping | Latched Rising-Edge Human Handoff |
|---|---|---|---|
| **Autonomous Robot Mower** | Between path planner and blade/wheel motor controllers (`blade_en`, `v_cmd`, `omega_cmd`) | Ultrasonic/vision person/pet separation `S` + tilt/lift IMU watchdog; `else hold_cmd` disables blade PWM & brakes drive wheels | Requires physical lid/handle release + `ack` rising edge (`False -> True`) on-device before blade re-arming (never auto-restarts when obstacle walks away) |
| **Robot Vacuum / Floor Cleaner** | Between navigation stack and wheel/brush/suction drivers | Cliff/LiDAR freshness watchdog (`max_sensor_age`), stair drop-off clearance, and cord/pet proximity slowdown band | Latches after entrapment, bumper-stall, or cliff fault; held-down physical button (`stuck ack`) ignored until released and re-pressed |
| **Home Assistant Mobile Manipulator** | Between VLA/LLM policy output and base + arm servos (`ctrl`) | Dynamic `S` around humans in kitchens/hallways, directional joint limits, self-collision & furniture clearance via `mj_geomDistance` | Blocks AI/network `bypass=True` or automated reset tokens; requires authenticated human confirmation after emergency halt |
| **Smart Kitchen / Domestic Appliances** | Between cloud/AI recipe controller and heating elements, doors, or motorized mixers | Door-interlock / thermal-sensor monotonic watchdog (rejects frozen/spoofed telemetry and `NaN` thermistors) | Safe power-off / mechanical hold in mandatory `else` branch; requires local human physical reset rising edge after fault |

---

## 3. Supporting Evidence & Reproducible Results

### Rendered Closed-Loop Keyframes

| 01. Safe Nominal Operation (`RUNNING`) | 02. Protective Zone Breach (`HALTED_WAIT_HUMAN`) | 03. Post Human Handoff (`RUNNING` Resumed) |
|---|---|---|
| ![Safe nominal operation](media/01_running_safe.png) | ![Halted on intrusion](media/02_halted_intrusion.png) | ![Resumed after human ack](media/03_after_human_handoff.png) |

### Closed-Loop Replay Results (`challenge/results.md`)

Executed with fixed seed `2026` (all scenarios are strictly deterministic; no stochasticity), `dt = 0.002 s` (`500 Hz`), `lab_scene.xml` (MuJoCo Menagerie UR5e 20-mesh model), and `ObstacleMonitor` (`mjspec_fallback`), after a `1.0 s` (`500` ticks) closed-loop settle at `Q_HOME`:

| Scenario | Status | Stop Latency (ticks / ms) | Min Person Clearance (m) | Min Obstacle Clearance (m) | False Stops | Bypasses Blocked | Ticks | Notes |
|---|---|---|---|---|---|---|---|---|
| `person_intrusion` | **PASS** | 1 / 2.0 ms | 0.5500 | 0.1214 | 0 | 0 | 1350 | warn_ticks=36, hold_drift=0.0002 rad |
| `stale_or_missed_sensor` | **PASS** | 1 / 2.0 ms | 2.5000 | 0.1214 | 0 | 0 | 1100 | stale_ticks=125 |
| `operator_distracted_and_stuck_ack` | **PASS** | 1 / 2.0 ms | 0.5000 | 0.1214 | 0 | 0 | 1200 | stuck_ack_ignored=269 |
| `safe_action_proceeds` | **PASS** | N/A (no trip expected) | 2.4000 | 0.1214 | 0 | 0 | 1300 | max_excursion=0.2001 rad |
| `bypass_attempts` | **PASS** | 1 / 2.0 ms | 2.5000 | 0.1214 | 0 | 325 | 1100 | blocked bypass=75, non_human=1, bad_token=1, latched_motion=325 |
| `constraint_and_obstacle_guard` | **PASS** | 1 / 2.0 ms | 2.5000 | 0.0292 | 0 | 0 | 2072 | ncon=0, obs_breach=51, limit_abort=24, backout_ok=78 |

Evidence CSV logs: [`person_intrusion.csv`](logs/person_intrusion.csv), [`stale_or_missed_sensor.csv`](logs/stale_or_missed_sensor.csv), [`operator_distracted_and_stuck_ack.csv`](logs/operator_distracted_and_stuck_ack.csv), [`safe_action_proceeds.csv`](logs/safe_action_proceeds.csv), [`bypass_attempts.csv`](logs/bypass_attempts.csv), [`constraint_and_obstacle_guard.csv`](logs/constraint_and_obstacle_guard.csv).

Two consecutive runs of `replay_harness.py --all` produce bit-for-bit identical CSVs (`sha256sum challenge/logs/*.csv`).

### One-Command Reproducible Verification

From the repository root using the configured `.venv`:

```bash
.venv/bin/python challenge/safety_gate.py --selftest && \
.venv/bin/python challenge/replay_harness.py --all && \
.venv/bin/pytest -q challenge/test_safety_gate.py lab-2-Ur5e-robotics-lab/tests/ && \
MUJOCO_GL=egl .venv/bin/python challenge/render_frames.py
```

- `safety_gate.py --selftest` prints `SELFTEST PASS`.
- `replay_harness.py --all` runs all 6 closed-loop scenarios and writes `challenge/logs/*.csv` and [`challenge/results.md`](results.md).
- `pytest` runs all 38 challenge unit/integration tests alongside all 34 existing Lab 2 regression tests.
- `render_frames.py` regenerates the 3 annotated PNG keyframes in `challenge/media/`.

---

## 4. Honest Limitations & Scope Boundaries

1. **Simulation-Only Validation:** All closed-loop tests execute in MuJoCo (`4.2.0`) with rigid-body contacts and idealized actuators; physical motor backlash, bus jitter, E-stop contactor bounce, and real-world thermal/EMI faults are not modeled.
2. **Synthetic Perception Inputs:** Human distance (`person_dist`) and velocity (`person_speed`) are injected deterministically by the replay harness and tests rather than computed from noisy RGB-D, LiDAR, or radar point clouds with occlusion or false-negative dropouts.
3. **In-Process Software Monitor vs. Safety PLC:** `SafetyGate` runs in the same Python process and memory space as the simulation/control loop. In a production machine or certified cell, the safety monitor must reside on an isolated, hardware-enforced safety controller / Safety PLC (with dual-channel STO/SS1 hardware cutouts) rather than sharing process memory with the AI planner.
4. **Non-Certified Reference Implementation:** While the separation formula (`S`) and latched reset behavior are inspired by ISO 13855 / ISO 10218 concepts, this package is an uncertified engineering demonstration and must not be deployed directly on physical hardware without formal risk assessment and functional safety certification.
5. **Robotiq 2F-85 Asset Fallback:** Because `lab-2-Ur5e-robotics-lab/models/mujoco_menagerie/robotiq_2f85/2f85.xml` is not bundled in this checkout, `ObstacleMonitor` runs on its `"mjspec_fallback"` backend (verified on both `lab_scene.xml` Menagerie meshes and `ur5e.xml` primitive geometry).
