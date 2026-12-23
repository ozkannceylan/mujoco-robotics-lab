# TE9000 / EL6910 TwinSAFE Safety Application Specification

> **Honesty and Safety Boundary Notice:**
> - **No safety rating:** Nothing in `challenge/plc/` is safety-rated or certified. No Performance Level (PL), Category, SIL, or PFH claim is made. See [`STANDARDS-COMPLIANCE.md`](STANDARDS-COMPLIANCE.md) for the primary-source standards, Machinery Regulation (EU) 2023/1230, and Beckhoff/UR5e certificate matrix.
> - **TE9100 simulator status:** Beckhoff TE9100 TwinSAFE Logic Simulator remains listed as *"product announcement | estimated market release on request"* on the Beckhoff product page (verified Dec 2026).
> - **Not executed here:** No TwinCAT XAE build, no `.splc` Safety Editor project, no live ADS runtime run, and no real EL6910 / FSoE hardware test was executed in this Linux environment.
> - **Standard PLC vs TwinSAFE boundary:** Per IEC 61131-3 / TwinCAT practice, standard PLC code must never be presented as fulfilling a safety function. The `.st` files under `challenge/plc/twincat/` are a **non-safety-rated behavioral stand-in model** mirroring the supervisory logic of `challenge/safety_gate.py`. On a real UR5e cell, the certified TwinSAFE application running on the **EL6910** owns every safety decision, and the standard PLC only observes status signals and sequences non-safety motion requests.

---

## 1. Target Hardware and FSoE Topology

- **Safety Logic Terminal:** Beckhoff **EL6910** TwinSAFE Logic terminal (supports extended analog/speed/comparison blocks such as `FB COMPARE`, `FB LIMIT`, `FB SPEED`, and EL6910 extensions to `FB ESTOP`, unlike legacy EL6900 / KL6904 targets where those blocks are unavailable).
- **Safe Input Alias Devices:** **EL1904**-class 24 V DC fail-safe input terminals (dual-channel E-stop pushbuttons, protective-stop / laser-scanner OSSD pairs, mode selector) mapped over **FSoE (FailSafe over EtherCAT)** black-channel transport.
- **Safe Output Alias Devices:** **EL2904**-class fail-safe output terminals (dual-channel STO / SS1 drive contactor or UR5e safety I/O interface, plus safe brake/hold actuation) mapped over FSoE.
- **Alias Device Connection Settings:** Configured per Beckhoff InfoSys (*TwinCAT 3 Safety -> Alias Device Connection Settings*, `https://infosys.beckhoff.com/content/1033/tc3_safety_intro/470118667.html`): FSoE address matching DIP-switch/hardware ID, watchdog time within the cell `T_detect = 50 ms` budget (`max_sensor_age = 40 ms` + `max_loop_dt = 10 ms`), and explicit safe-input / safe-output CRC verification by the EL6910.

### Simulated External Device Note

In this repository's Linux simulation (`challenge/safety_gate.py`), person separation (`person_dist`), person speed (`person_speed`), and MuJoCo/Pinocchio kinematics checks (`bKinHazard`, `bKinWarning`) are synthetic software signals. On a physical UR5e cell:
- Certified safety-rated sensors (for example, a safety laser scanner compliant with IEC 61496 and ISO 13855, or dual-channel OSSD inputs on EL1904) must supply protective-zone and warning-zone inputs directly into TwinSAFE alias devices.
- Non-safety kinematics or planner monitors (`bKinHazard`) can only tighten a stop request via a standard-PLC-to-TwinSAFE input or drive enable interlock; they cannot replace certified safety-rated separation monitoring.

---

## 2. TwinSAFE Group Architecture (`Run` and `ErrAck`)

Every TwinSAFE Logic group exposes group-level control and diagnostic pins (Beckhoff *TwinSAFE Logic FB* manual v4.3.0, 2025-12-03, `https://download.beckhoff.com/download/document/automation/twinsafe/twinsafe-logic-fb_en.pdf`):

| Group Signal | Direction | Mapping in UR5e Cell | Notes |
|---|---|---|---|
| `Run` | Group Input | Linked to standard PLC cyclic alive / enable request (`bGroupRunReq`, illustrative pin alias) | Dropping `Run` forces all group outputs to safe state (`FALSE`). |
| `ErrAck` | Group Input | Linked to standard PLC debounced operator reset pulse (`bGroupErrAck`, illustrative; mapped from `bAck` after auth check) | **Not automatic.** Manual states `ErrAck` must be linked to a standard PLC variable to clear FB errors (such as `FB ESTOP` discrepancy errors). |
| `FbErr` | Group Output | Observed by standard PLC (`bTwinSafeFbErr`, illustrative) | Indicates a function block error inside the TwinSAFE group (for example, channel discrepancy or EDM fault). |
| `ComErr` | Group Output | Observed by standard PLC (`bTwinSafeComErr`, illustrative) | Indicates FSoE connection/watchdog communication fault. |
| `OutErr` | Group Output | Reported in manual for KL6904 (`OutErr`) | Included for completeness when comparing terminal families. |

---

## 3. Verified Beckhoff TwinSAFE Function Blocks

All block names, chapter numbers, and pin names below are taken from the official Beckhoff manual *TwinSAFE Logic FB - TwinCAT function blocks for TwinSAFE logic components*, Version 4.3.0 (2025-12-03). Any auxiliary cell-internal signal name added for wiring clarity is explicitly marked **illustrative**.

### 3.1 `FB ESTOP` (Manual Ch. 4.4)

- **Verified Inputs:** `Restart`, `EDM1`, `EDM2`, `EStopIn1`..`EStopIn8`
- **Verified Outputs:** `Error`, `EStopOut`, `EStopDelOut`
- **Verified Behavior (Ch. 4.4 & 4.4.5):**
  - Dual-channel pairs (`EStopIn1/2`, `3/4`, `5/6`, `7/8`) monitor complementary or equivalent contacts within the configured discrepancy time.
  - A discrepancy error sets `Error := TRUE` and forces outputs safe; it can only be cleared via `ErrAck` of the TwinSAFE group. On EL6910, **"Safe Inputs after Disc Error"** is always active (inputs must return to the safe state before reactivation).
  - EL6910 extensions (Ch. 4.4.5) add `EDM Reset Time` monitoring on `EDM1`/`EDM2`.
  - **Power-up and Restart:** `FB ESTOP` powers up in its safe state (`START` state 6) and waits for a restart sequence: *"a rising and falling edge must be detected at the Restart input"* (`Restart` expects a push button with make contact).

#### Explicit Behavioral Delta vs Python `SafetyGate`

1. **Power-up state:**
   - Beckhoff `FB ESTOP` powers up safe/latched (`EStopOut = FALSE`) until a valid `Restart` sequence occurs.
   - Python `SafetyGate` (`challenge/safety_gate.py`) powers up in `READY` (`latched = False`, `mode = "HOLD"`), still holding the robot stationary until an authenticated `start` rising edge arrives.
   - In the behavioral ST stand-in (`FB_ESTOP1.st`), `bBornLatched := FALSE` reproduces `SafetyGate` power-up `READY` for exact replay parity, while `bBornLatched := TRUE` (scenario S1) reproduces the born-latched safe power-up behavior of `FB ESTOP`.
2. **Restart / Ack edge semantics:**
   - Beckhoff `FB ESTOP` `Restart` requires **both a rising and a falling edge** (press and release of a make-contact button).
   - Python `SafetyGate` `ack` resets on a **rising edge only** (with `_prev_ack` initialized `TRUE` at cold start so a button stuck high at power-up cannot produce an edge).
   - In a real TE9000 project, the operator reset pushbutton wired to `FB ESTOP.Restart` naturally satisfies press-and-release (`rising + falling edge`), while the standard PLC monitors `EStopOut` and applies its own `bStart` rising-edge interlock before commanding motion.

### 3.2 `FB MON` (Manual Ch. 4.5)

- **Verified Inputs:** `MonIn1..4`, `Secure1`, `Secure2`, `Restart`, `EDM1`, `EDM2`
- **Verified Outputs:** `Error`, `MonOut`, `MonDelOut`
- **Cell Role:** Monitors protective-stop / guard-zone OSSD pairs (`MonIn1/2` from laser scanner or safety perimeter). Manual restart is optional in `FB MON` (if inactive, safe state exits automatically on return), so for UR5e human-handoff compliance (`HALTED_WAIT_HUMAN`), `MonOut` is gated through `FB ESTOP` or configured with manual `Restart` enabled so clearing a zone intrusion never auto-restarts motion.

### 3.3 `FB COMPARE` (Manual Ch. 4.20)

- **Verified Inputs:** `CompIn1..5`
- **Verified Outputs:** `Error`, `IsValid`, `CompOut`
- **Verified Modes & Target:** Supports `1oo2`, `2oo3`, and `3oo5` voting with configurable `Allowed Deviation` and `Tolerance Time`. **Not available on KL6904 / EL6900; supported on EL6910.**
- **Cell Role:** Cross-checks dual-channel person separation readings (`fPersonDistA` vs `fPersonDistB`, tolerance `0.15 m` in stand-in S4) and timestamps (`fSensorStampA` vs `fSensorStampB`) before protective-zone evaluation.

### 3.4 `FB LIMIT` (Manual Ch. 4.21)

- **Verified Inputs:** `AnalogIn`, `MinValue`, `MaxValue`
- **Verified Outputs:** `In_Limit`, `AboveMax`, `BelowMin` (**Not available on KL6904 / EL6900; supported on EL6910.**)
- **Cell Role:** Validates sensor plausibility bounds (person distance `0..50 m`, person speed `0..10 m/s`, protective threshold `S >= 0.73 m`, warning band `S + 0.50 m = 1.23 m`) and flags out-of-range faults.

### 3.5 `FB SPEED` and Safe Speed Limit Derivation (Manual Ch. 4.24)

- **Verified Inputs / Outputs (`FB SPEED`):** input `Position`; outputs `Error`, `Speed` (**Not available on KL6904 / EL6900; supported on EL6910.**)
- **Additional Arithmetic / Safety Motion Blocks in Manual v4.3.0:** `ADD`, `SUB`, `MUL`, `DIV`, `COUNTER`, `SCALE`, `SLI`, `SLI2`, `SLP`, `SBT`, `XOR`.
- **Internal Speed-Limit Derivation Rule:**
  - Inside the warning zone (`S < person_dist <= S + 0.50 m`), the `0.35` (35%) Safe Limited Speed cap **must be derived inside the safety application / safety FB** from safe zone status (`FB LIMIT` / `FB MON` + `FB SPEED` + `FB LIMIT` (Safe Limited Speed function, IEC 61800-5-2; `SLS` is not a TwinSAFE block name) monitoring), **never imported from a non-safe standard PLC variable**.
  - In the ST behavioral stand-in (`FB_SpeedAndSensorMonitor.st`), `cWarnVelScale : LREAL := 0.35` is an internal `VAR CONSTANT` inside the monitor FB; `fSafeSpeedScale` is computed solely from internal zone and fault states.

### 3.6 Logic, Latching, Timing, and Watchdog Blocks

- **`FB AND` (Ch. 4.1):** `AndIn1..8`, `AndOut` - combines `FB ESTOP.EStopOut`, `FB MON.MonOut`, `FB COMPARE.IsValid`, `FB LIMIT.In_Limit`, `FB SPEED` healthy status, and `FB CONNECTION SHUTDOWN` output into a single-expression safe permissive chain.
- **`FB OR` (Ch. 4.2):** Combines multiple warning-zone triggers (`zone_warn` OR `obs_warn`) or fault indicators.
- **`FB OPMODE` (Ch. 4.3):** Selects operating mode (e.g., normal `FULL` vs reduced-speed `SLOW` collaborative mode, illustrative mode wiring).
- **`FB EDM` (Ch. 4.9):** External Device Monitoring for redundant safety contactors / drive STO feedback when not using the integrated `EDM1/2` pins on `FB ESTOP` or `FB MON`.
- **`FB RS` (Ch. 4.10) / `FB SR` (Ch. 4.11):** Set/reset latches where stop demand has priority (`FB RS` or reset-dominant chain depending on polarity).
- **`FB TON` (Ch. 4.12), `FB TON2`, `FB TOF`:** Watchdog timers for sensor packet staleness (`40 ms` limit) and missed-heartbeat / communication timeout supervision.
- **`FB CONNECTION SHUTDOWN` (Ch. 4.15):** Monitors FSoE connection health and forces safe shutdown when an alias device connection drops or times out.

---

## 4. Parity Matrix: Scenarios S1-S8 vs ST Blocks and TE9000 FBs

| Scenario | Behavioral Requirement | ST Stand-In Block (`challenge/plc/twincat/`) | TE9000 / EL6910 TwinSAFE FB Mapping |
|---|---|---|---|
| **S1** Born-latched cold start | Power up in latched safe hold; Start alone cannot enable motion; human reset + Start required | `FB_ESTOP1` (`bBornLatched := TRUE`) + `MAIN` | `FB ESTOP` (`START` state 6 at power-up; `EStopOut = FALSE` until `Restart` rising+falling edge) + `FB AND` |
| **S2** Rising-edge reset | Trip latches stop; clearing hazard stays halted; clean operator reset returns to `READY`, then `Start` -> `RUNNING` | `FB_ESTOP1` (`bAckEdge := bAck AND NOT bPrevAck`) + `MAIN` | `FB ESTOP` (`Restart` make-contact edge sequence; `Safe Inputs after Disc Error` on EL6910) |
| **S3** Hazard latch persistence | After trip, 50+ healthy scans with no reset and pulsed Start keep `bLatched = TRUE`, `bMotionEnable = FALSE` | `FB_ESTOP1` (`IF NOT bResetOk THEN bLatched := TRUE`) | `FB ESTOP` + `FB SR` / `FB RS` latch holding `EStopOut = FALSE` until `Restart` |
| **S4** Dual-channel discrepancy | Channel A vs B distance (`> 0.15 m`) or stamp (`> 0.02 s`) mismatch faults immediately and latches | `FB_SpeedAndSensorMonitor` (`bDualChannelFault`) + `FB_ESTOP1` | `FB COMPARE` (1oo2, `Allowed Deviation`, `Tolerance Time`, `IsValid`/`Error`) + `FB ESTOP` (`EStopIn1/2`) |
| **S5** Frozen timestamp watchdog | Brief dropout (`<= 40 ms`) rides through; frozen stamp/seq past `40 ms` sets stale fault and latches | `FB_SpeedAndSensorMonitor` (`bStale`, `fSensorAge > 0.04`) | `FB TON` / `FB TON2` watchdog + `FB CONNECTION SHUTDOWN` on FSoE timeout |
| **S6** Warning-zone 35% cap | `S < dist <= S + 0.50 m` enters `WARNING_SLOWDOWN`, `SLOW`, internal `0.35` scale without latching | `FB_SpeedAndSensorMonitor` (`cWarnVelScale := 0.35`, `bZoneWarning`) + `MAIN` | `FB LIMIT` (`In_Limit`/`BelowMin` on `S + 0.50`) + `FB OPMODE` + `FB SPEED` + `FB LIMIT` (Safe Limited Speed function, IEC 61800-5-2; `SLS` is not a TwinSAFE block name) |
| **S7** Stuck Start / Stuck Ack | Cold-start `bAck`/`bStart` held `TRUE` produce no edge; held `bAck` across clear emits `STUCK_ACK_IGNORED` | `FB_ESTOP1` (`bPrevAck := TRUE` init) + `MAIN` (`bPrevStart := TRUE` init) | `FB ESTOP` `Restart` requires falling edge before next rising edge; `FB TON` stuck-button fault (illustrative) |
| **S8** Replayed / missing auth token | Non-human source, bad token, missing `nResetSeq = 0`, or replayed `nResetSeq` rejected | `FB_ESTOP1` (`bOperatorIsHuman`, `bOperatorTokenValid`, `nResetSeq > nLastAcceptedSeq`) | Physical keyswitch / authenticated HMI + TwinSAFE `ErrAck` (standard PLC auth gates `ErrAck` / `Restart` enable; `FB ESTOP` owns hardware reset) |

---

## 5. Verification Status and Boundaries

| Artifact / Check | Status | Details |
|---|---|---|
| IEC 61131-3 ST stand-in (`twincat/*.st`) | **Verified (behavioral)** | Checked with `ironplcc check --dialect twincat` (IronPLC `0.241.0`; bytecode compile is not supported by IronPLC for array indexing here), compiled to C++ with STruC++ `1.0.0` + `g++ 14.2.0`, reviewed with `st_review.py` (`0` high, `2` medium, `0` low), executed across 15,522 replay ticks + S1-S8 + 2 mutations, and verified live in 500 Hz MuJoCo (`CL01`-`CL15`, `23,474` paired crosscheck ticks in `CL09`, `0` mismatches) |
| Primary-source standards matrix | **Documented** | See [`STANDARDS-COMPLIANCE.md`](STANDARDS-COMPLIANCE.md) for EU 2023/1230, ISO 10218-1/-2:2025, ISO 13855:2024, Beckhoff/UR5e certificates, and verification boundaries |
| TE9000 `.splc` Safety Editor build | **Not run** | No Windows TwinCAT XAE / TE9000 installation on this Linux host |
| TE9100 TwinSAFE Logic Simulator | **Not run** | Still *"product announcement | estimated market release on request"* (Dec 2026) |
| EL6910 / EL1904 / EL2904 FSoE hardware | **Not run** | No physical safety PLC or EtherCAT bus attached |
| Certification / Risk Assessment | **None claimed** | No EN ISO 12100 risk assessment, no PL / Category / SIL / PFH calculation |
