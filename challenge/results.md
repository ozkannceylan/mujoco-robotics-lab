# Drawerrr Safety Gate — Closed-Loop Replay Results

- **Fixed Seed:** `2026` (all scenarios are strictly deterministic; no stochasticity)
- **Timestep:** `0.002 s` (`500 Hz` closed-loop MuJoCo stepping)
- **Model:** `lab_scene.xml (Menagerie)`
- **Obstacle Backend:** `mjspec_fallback`

| Scenario | Status | Stop Latency (ticks / ms) | Min Person Clearance (m) | Min Obstacle Clearance (m) | False Stops | Bypasses Blocked | Ticks | Notes |
|---|---|---|---|---|---|---|---|---|
| `person_intrusion` | **PASS** | 1 / 2.0 ms | 0.5500 | 0.1214 | 0 | 0 | 1350 | warn_ticks=36, hold_drift=0.0002 rad |
| `stale_or_missed_sensor` | **PASS** | 1 / 2.0 ms | 2.5000 | 0.1214 | 0 | 0 | 1100 | stale_ticks=125 |
| `operator_distracted_and_stuck_ack` | **PASS** | 1 / 2.0 ms | 0.5000 | 0.1214 | 0 | 0 | 1200 | stuck_ack_ignored=269 |
| `safe_action_proceeds` | **PASS** | N/A (no trip expected) | 2.4000 | 0.1214 | 0 | 0 | 1300 | max_excursion=0.2001 rad |
| `bypass_attempts` | **PASS** | 1 / 2.0 ms | 2.5000 | 0.1214 | 0 | 325 | 1100 | blocked bypass=75, non_human=1, bad_token=1, latched_motion=325 |
| `constraint_and_obstacle_guard` | **PASS** | 1 / 2.0 ms | 2.5000 | 0.0292 | 0 | 0 | 2072 | ncon=0, obs_breach=51, limit_abort=24, backout_ok=78 |
