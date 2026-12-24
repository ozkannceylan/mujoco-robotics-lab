# Lab Safety Gate Integration (`challenge/lab/`)

This directory couples the Option C compiled IEC 61131-3 safety PLC runtime (`challenge/plc/twincat/`) with the MuJoCo UR5e pipetting cell (`rfe_pipette/`), enforcing pre-action human-zone safety and per-commit liquid transfer gating across scenarios `LAB01`-`LAB17`.

> **NON-SAFETY-RATED BEHAVIORAL STAND-IN (NOT FOR SAFETY USE):**
> This software is a simulation and behavioral stand-in only. No Performance Level (PL), Category, SIL, or PFH claim is made. On a physical cell, a certified TwinSAFE controller (such as an EL6910) owns all safety functions and commit tracking requires `PERSISTENT` (non-volatile) PLC storage.

---

## 1. Option C Architecture

A single compiled C++ PLC runtime (`challenge/plc/native/build/plc_runtime`, transpiled from `challenge/plc/twincat/*.st` via STruC++ and `g++`) runs `FB_SpeedAndSensorMonitor`, `FB_ESTOP1`, `FB_CommitGuard`, and `PROGRAM MAIN` at 500 Hz (`dt = 0.002 s`) for both the human-zone UR5e cell and the pipetting lab cell:

```
rfe_pipette (MuJoCo UR5e + labware)
   |
   |  TCP pose/vel, bound pose epoch/shift/age, liquid pulse echo,
   |  person separation (Delivery_Male_01 mesh), commit request/outcome
   v
LabGate (challenge/lab/lab_gate.py) + CommitJournal (commit_journal.py)
   |
   |  Unix socket (NDJSON + CRC-32), 62+ GVL_IO inputs per 2 ms scan
   v
Compiled C++ PLC Runtime (MAIN -> FB_SpeedAndSensorMonitor, FB_CommitGuard, FB_ESTOP1)
   |
   |  bMotionEnable, eState, nMode, fSpeedScale,
   |  bCommitPermit, bCommitOpen, bCommitUncertain, nLastCommitId,
   |  nFaultCode, nRejectReason
   v
Executor (active hold when bMotionEnable=FALSE; liquid commit gated on bCommitPermit)
```

Key files in `challenge/lab/`:
- [`lab_gate.py`](lab_gate.py): 500 Hz bridge between `rfe_pipette`, `CommitJournal`, and `PLCProcessClient` (`native` or `interpreter`).
- [`commit_journal.py`](commit_journal.py): crash-safe JSONL commit journal tracking `requested` -> `applied` -> `verified` / `uncertain` / `resolved` transitions across PLC restarts.
- [`lab_scenarios.py`](lab_scenarios.py): closed-loop scenarios `LAB01`-`LAB17` coupling `rfe_pipette` physics with `LabGate` and the bundled `Delivery_Male_01` person mesh.
- [`fuzz_lab.py`](fuzz_lab.py): deterministic seeded fuzzer comparing `native` vs `interpreter` parity and checking commit/latch invariants across multi-session restarts.
- [`test_lab_plc.py`](test_lab_plc.py), [`test_lab_closed_loop.py`](test_lab_closed_loop.py), [`test_fuzz_lab.py`](test_fuzz_lab.py): pytest verification suites.

---

## 2. Reproducible Setup from a Fresh Clone

From the repository root (Linux x86-64, Python 3.12, `g++`, `curl`):

### 2.1 Create Python 3.12 virtualenv and install pinned dependencies

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-challenge.txt
```

### 2.2 Download STruC++ v1.0.0 (SHA-256 verified) and build the native PLC runtime

```bash
bash challenge/plc/native/download_strucpp.sh
rm -rf challenge/plc/native/build && \
bash challenge/plc/native/build_plc.sh \
  --strucpp challenge/plc/native/.strucpp/strucpp/strucpp \
  --runtime-include challenge/plc/native/.strucpp/strucpp/runtime/include
```

### 2.3 Run scenarios and test suites

```bash
# Single scenario LAB01 (native vs interpreter parity, 17/17 steps, 12 permits)
.venv/bin/python -m pytest -q challenge/lab/test_lab_closed_loop.py -k "LAB01"

# All scenarios LAB01-LAB17 + closed-loop tests
.venv/bin/python -m pytest -q challenge/lab/test_lab_closed_loop.py

# Lab PLC unit & scan-sequence parity suite
.venv/bin/python -m pytest -q challenge/lab/test_lab_plc.py

# Deterministic seeded lab fuzzer (600 payloads)
.venv/bin/python challenge/lab/fuzz_lab.py --seed 20261224 --count 600

# Lab fuzzer pytest integration
.venv/bin/python -m pytest -q challenge/lab/test_fuzz_lab.py

# Pipetting package test suite
.venv/bin/python -m pytest -q rfe_pipette/tests/

# Full challenge pytest suite
.venv/bin/python -m pytest -q challenge/
```

---

## 3. Verified Results (Stages 3 & 4)

| Verification Item | Outcome | Key Measured Evidence |
|---|---|---|
| `LAB01`-`LAB17` (`test_lab_closed_loop.py`) | 17 / 17 PASS | `LAB01` identical native/interpreter output hash `c20ecfabe9f80ec3aa3a6d47fc452f9d3067d9dcdd0a995c5b0919a6f9bc7113`, 17/17 steps, 12 permits; `LAB11` entry speed `0.1151 m/s`, hold drift `3.0629 mm`, fault `{256}` |
| `challenge/lab/fuzz_lab.py` | PASS | 600 payloads, seed `20261224`, sha256 `fca58a753ff89f5182a2723e3531b42ca2981d5f5eefae3afecdba7b9259362d`, 0 backend mismatches, 0 invariant violations |
| `challenge/plc/fuzz_plc.py` | PASS | 571 payloads, sha256 `a93769dc46e20fb0061bf48f883b7936e94f01daa9ea0a881269b13ef79812dc`, 0 mismatches, 0 violations |
| `challenge/lab` pytest suite | 46 passed | Covers `test_lab_plc.py`, `test_lab_closed_loop.py`, `test_fuzz_lab.py` |
| `rfe_pipette` pytest suite | 91 passed | Covers protocol planning, safety, scene, execution, reflection, metrics |
| `challenge` pytest suite | 253 passed | Full challenge suite including PLC parity, closed-loop, AI planner, fuzzing, and lab integration |
| ST mutation testing (`FB_CommitGuard.st`) | 14 / 14 non-equivalent guards killed | 11 guards killed initially by `test_lab_plc.py`; 3 targeted tests added killing `m01b` (new commit while open), `m03b` (`nSeenPoseEpoch <= 0`), and `m06` (Z target offset with zero XY error); 1 equivalent mutant (`m09`: `NOT bUncertainTrip` inside `FB_CommitGuard.bCandidate`, strictly equivalent at the `MAIN` PLC boundary because `bUncertainTrip` forces `bResetOk := FALSE` -> `bLatched := TRUE` -> `bMotionEnable := FALSE` -> `bCommitPermit := FALSE`) |

---

## 4. Fault Codes and Reject Code 8 (`MAIN.st` / `FB_ESTOP1.st`)

Lab and safety-plane fault bits published in `nFaultCode` (in addition to base bits `0`-`23` documented in [`../plc/README.md`](../plc/README.md)):

| Bit | Mask (`nFaultCode`) | ST Condition (`MAIN.st`) | Meaning |
|---|---|---|---|
| 18 | `262144` | `bSafetyPlaneFault` | Cartesian safety plane look-ahead `d_pred <= fPlaneMarginM` |
| 24 | `16777216` | `fbCommit.bReplayFault` | Non-monotonic `nCommitReqId` or new commit request while commit is open |
| 25 | `33554432` | `bCommitUncertain` | Open commit interrupted (`nCommitOutcome = 2`, loss of `bMotionEnable`, or restart with `bResumeUncertain = TRUE`) |
| 26 | `67108864` | `fbCommit.bPoseFault` | Plate pose shift `> 2 mm`, unbound/mismatched pose epoch (`nSeenPoseEpoch <= 0` or `nBoundPoseEpoch <> nSeenPoseEpoch`), or pose age `> 10 s` |
| 27 | `134217728` | `fbCommit.bTargetFault` | Tip XY error `> 1.5 mm` or tip Z error `> 3.0 mm` from authorised site (`fAuthX/Y/Z`) |
| 28 | `268435456` | `fbCommit.bLiqPulseFault` | Liquid sensor test-pulse mismatch (`bLiqPulseCmd <> bLiqPulseEcho`) or unexercised high/low pulse cycle |

Reject code `8` (`cRejNoDisposition` in `GVL_IO.st` / `FB_ESTOP1.st`):
- **`nRejectReason = 8`:** Human `Ack` rising edge while `bCommitUncertain` is latched without a valid `nHumanDisposition` (`1` = Accept, `2` = Discard).

---

## 5. Disclosures and Limitations

- **Simulation/behavioral stand-in, not safety-rated:** Nothing in this repository is safety-certified or suitable for physical safety use.
- **Volatile vs non-volatile commit tracking:** In this simulation, `nLastCommitId` and `bCommitUncertain` live in PLC RAM backed by the host `CommitJournal` across restarts (`nResumeCommitId`, `bResumeUncertain`). On real PLC hardware, commit ID and uncertainty state tracking require `PERSISTENT` (non-volatile) PLC storage.
- **TCP-derived Z check:** The Z target check compares the arm's own reported TCP Z position (`fTcpZ`) against `fAuthZ`, so it cannot detect a miscalibrated plate height or liquid level.
- **Commit-time pose remeasure:** `LabGate.request_commit` refreshes plate pose immediately before the permit scan so a shift during approach cannot ride a stale step-start measurement. Epoch and age still come from the host refresh callback.
- **Vision false alarms halt for human disposition:** In the reflection flow, 4/20 healthy runs trigger vision false alarms that now halt for an explicit human Accept/Discard decision (more operator interventions and less autonomous recovery than the earlier 10/12).
- **Unreproducible legacy v2 metrics:** The raw 32-trial (20 + 12) v2 metrics JSON is not in this branch; those legacy figures are reference-only and cannot be reproduced here.
- **No CI runs:** No CI workflow executes on this branch; all reported results were run locally.

---

## 6. Licensing Notes

- The MuJoCo Menagerie UR5e model files (`rfe_pipette/models/universal_robots_ur5e/` and `lab-2-Ur5e-robotics-lab/models/mujoco_menagerie/universal_robots_ur5e/`) are licensed under the BSD-3-Clause License.
- No third-party restricted asset packs are included in this branch.
