# Serial dilution on a UR5e

A MuJoCo demo for a protocol-to-plan pipette task: a text protocol becomes a typed step list, a safety supervisor checks each step, and a Cartesian impedance controller runs the arm. Liquid is a volume and a concentration per well, not a simulated fluid.

The cable-insertion policy under `aic_solution/` is unchanged. This package is only the new task layer. ROS 2 is not required.

## Architecture

Protocol text goes to a plan provider (Ollama DeepSeek by default, Gemini if selected, or mock when no key is set) at temperature 0, then to a deterministic checker (schema, volume and conservation, step order, IK inside real joint limits, the 18 N workspace, and collision-free approach). A rejected plan is sent back to the provider with the rejection reasons, up to 3 times. Only `demo.py` and `evaluate.py` use the on-disk plan cache (`compile_plan`). The live scripts (`brain.py`, `live_eval.py`, `reflect_eval.py`, and `render_brain.py`) call the provider directly and skip the cache.

A vision step reads an overhead camera image and returns perceived poses for the plate, tip rack, and reservoir. Well fill states for row A are read from the Basler wrist camera, not from the overhead view. The LLM planner is not given those poses or the simulator's body positions. It receives only the protocol text (and checker rejection reasons on retry). Only the deterministic checker and executor use the perceived poses. Ground truth is read only afterwards, to score the vision error. When `GEMINI_API_KEY` is set, the vision provider uses a Gemini Flash and Flash-Lite fallback chain (and a labeled offline stub otherwise). In the v2 runs, the reflection evaluation used Flash-Lite for 96.4% of live wrist checks (374 of 388), while the edited demo video used full Flash (13 of 16 checks on `gemini-3.6-flash`).

The controller is a typed policy slot. The default implementation is the Cartesian impedance law. The overlay names it `Policy: deterministic (VLA slot)`. A learned policy can replace that class without changing the plan or the checker.

Safety on the way down is unchanged: workspace, 18 N force cap, impedance-stiffness envelope, jerk limit, manipulability, contact anomaly. The impedance torque runs in MuJoCo. Liquid is a volume ledger.

The arm is the MuJoCo Menagerie UR5e (BSD-3-Clause; MJCF, meshes, and LICENSE under `models/universal_robots_ur5e/`). Its position actuators are replaced with torque motors so the Cartesian impedance law is unchanged. The tool stack on the flange is built from procedural MuJoCo primitives (camera mount plate, F/T sensor cylinder, three wrist cameras, and a two-jaw pipette holder with no extra joints). `models/aic_assets/` is intentionally not included (vendor CAD meshes excluded for licensing). `load_scene(gripper=False)` gives the bare pipette on the flange. The 18 N cap follows the same contract as the AIC safety supervisor (`architecture.md` §3.8). The fork's `aic_controller` is not in this checkout; this demo does not modify it.

## Run

From the repository root, after setup:

```bash
source .venv/bin/activate
export MUJOCO_GL=egl

# one nominal trial, prints the well ledger
python -m rfe_pipette.demo

# 20 trials, labware shifted by up to ±12 mm (v1 controller benchmark: ground-truth poses, no VLM)
python -m rfe_pipette.evaluate --trials 20 --out results/rfe_pipette

# 75 s, 1280×720 video of the nominal run
python -m rfe_pipette.render_video --seconds 75 --width 1280 --height 720 --fps 30 \
  --report results/rfe_pipette/eval_report.json \
  --out results/rfe_pipette/demo.mp4

# plate-shift recovery: vision re-check, halt, re-bind remaining steps to new pose, finish
python -m rfe_pipette.brain

# 72 s default video of that recovery (use --seconds 110 for the longer v2 demo with induced faults)
python -m rfe_pipette.render_brain --seconds 72 --width 1280 --height 720 --fps 24 \
  --out results/rfe_pipette/brain_demo.mp4

# eval and video together; writes results/rfe_pipette/
bash rfe_pipette/scripts/run_full.sh
```

`run_full.sh` is the command to use on the laptop. Override the size of the run with `RFE_TRIALS`, `RFE_VIDEO_SECONDS`, `RFE_VIDEO_WIDTH`, `RFE_VIDEO_HEIGHT`, `RFE_VIDEO_FPS`, and `RFE_OUT`.

A shorter check (what fits a small machine):

```bash
python -m rfe_pipette.evaluate --trials 3 --out results/rfe_pipette
MUJOCO_GL=egl python -m rfe_pipette.render_video --seconds 8 --width 640 --height 360 --fps 10 \
  --out results/rfe_pipette/demo_preview.mp4
```

## Ubuntu 24.04 and NVIDIA

Preferred machine: native Ubuntu 24.04, NVIDIA driver installed, no desktop session required.

```bash
bash rfe_pipette/scripts/setup_ubuntu.sh
source .venv/bin/activate
export MUJOCO_GL=egl
nvidia-smi
bash rfe_pipette/scripts/run_full.sh
```

`MUJOCO_GL=egl` is the offscreen path. It uses the GPU without a window. Do not install ROS 2 for this demo.

## WSL2

Run inside the Ubuntu distro, not in Windows Python.

The GPU path needs all three variables. `MUJOCO_GL=egl` alone falls back to llvmpipe, which renders on the CPU:

```bash
export MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
```

If the renderer still cannot open a device, switch to software rendering:

```bash
sudo apt-get install -y libosmesa6
export MUJOCO_GL=osmesa
```

OSMesa is slower. Drop the video to `--width 640 --height 360 --fps 15` if needed. The physics eval does not render and is unaffected.

The variable is read when MuJoCo is imported. Set it before the `python` command. A failed EGL attempt does not fall through inside the same process.

## Plan provider

| Variable | Role |
|---|---|
| `RFE_PLAN_PROVIDER` | `ollama` (default), `gemini`, or `mock` |
| `OLLAMA_API_KEY` | Ollama Cloud key. Optional when `OLLAMA_BASE_URL` points at localhost (a local `ollama serve` signed in to Ollama Cloud). With neither, the ollama choice uses the mock provider |
| `OLLAMA_BASE_URL` | OpenAI-compatible base. Default `https://ollama.com/v1` |
| `OLLAMA_HOST` | Native host used when `OLLAMA_BASE_URL` is unset. Default `https://ollama.com` |
| `OLLAMA_MODEL` | Default `deepseek-v3.1:671b`. Through a local signed-in server use a cloud tag such as `deepseek-v4-pro:cloud` |
| `GEMINI_API_KEY` | Planner, when the provider is `gemini`, and the vision step |
| `GEMINI_MODEL` | Planner model. Default `gemini-3.5-flash` |
| `GEMINI_VLM_MODEL` | Vision model, or a comma-separated fallback chain of Gemini Flash and Flash-Lite models. Default `gemini-3-flash-preview`. The free tier caps each model per day, so when one is spent the next in the list is used and the report names every model that answered |
| `GEMINI_THINKING_LEVEL` | Default `minimal` (about 1.5 s per vision call) |
| `RFE_VLM_PROVIDER` | `gemini` (default) or `stub` |

Temperature is 0 on both online providers, though live LLM calls still vary in step count across runs (for example, `deepseek-v4-pro:cloud` returned both 22-step and 27-step plans). The on-disk plan cache (`rfe_pipette/cache/<sha256>.json`, keyed by protocol text and schema version) is used only by `compile_plan()` in `demo.py` and `evaluate.py`. Live runs in `brain.py`, `live_eval.py`, `reflect_eval.py`, and `render_brain.py` skip the cache and query the LLM directly. No key is written into any cache file. Do not commit `.env` files.

The protocol text is `rfe_pipette/protocol/serial_dilution.md`. It is an original example written in the section style of protocols.io. It is not copied from that site.

## Results (v2, commit 1760512, 12 Dec 2026)

All live v2 numbers below come from commit `1760512` (run across 11 and 12 Dec 2026) and are saved in `results/brain_v2/`. Rebuilt summary tables and exact JSON metrics are committed in `rfe_pipette/reports/reflect_eval_v2_metrics.md` and `rfe_pipette/reports/reflect_eval_v2_metrics.json`. Every live v2 run used `ollama` (`deepseek-v4-pro:cloud`) as the planner and `gemini` as the vision provider.

Per-trial rates use exact Clopper-Pearson 95% confidence intervals. Step, check, and well-read counts are clustered inside trials (not independent), so binomial intervals are omitted for them.

### Reflection evaluation (`results/brain_v2/reflect_eval.json`)

**Models used for wrist checks (403 checks across 32 trials):** 388 live checks and 15 `offline-stub (fallback)` checks. Of the 388 live checks, 374 (96.4%) used Flash-Lite (`gemini-flash-lite-latest`: 208, `gemini-3.5-flash-lite`: 166) and 14 (3.6%) used full Flash (`gemini-3-flash-preview`: 9, `gemini-3.7-flash`: 2, `gemini-3.8-flash`: 2, `gemini-3.5-flash`: 1). The 15 fallback checks happened in nominal trials 17, 18, and 19 after the daily Gemini quota ran out.

**Nominal block (20 trials, ±12 mm labware noise, no injected faults, reflection on):**
- Wrist-check models: 222 Flash-Lite (`gemini-3.5-flash-lite`: 157, `gemini-flash-lite-latest`: 65), 1 full Flash (`gemini-3.5-flash`), 15 `offline-stub (fallback)`.
- Trials finished: 16/20 (80.0%, 95% CI [56.3%, 94.3%]).
- Live-only trials finished (excluding stub-tainted trials 17, 18, and 19): 13/17 (76.5%, 95% CI [50.1%, 93.2%]).
- Trials halted by false alarms: 4/20 (20.0%, 95% CI [5.7%, 43.7%]); live-only 4/17 (23.5%, 95% CI [6.8%, 49.9%]).
- Trials with at least one false alarm: 12/20 (60.0%); live-only 10/17 (58.8%).
- False-alarm rate per check: 26/238 (10.9%) across all checks, 26/223 (11.7%) on live checks only, and 23/196 (11.7%) inside live-only trials.
- Real recoveries vs false-alarm retries: 0 real recoveries and 11 false-alarm retries (plus 4 halts). The raw `reflect_eval.json` field `recoveries_by_reflection` counted those 11 false-alarm retries as recoveries; `reflect_eval_v2_metrics.md` splits them.
- Steps completed: 370/450 (82.2% all; 299/379 or 78.9% live-only).
- Mean VLM plate error: 0.68 mm (after the +3.3 mm Y calibration). Collisions: 0. Peak applied force: 3.818 N.

**Induced-fault block (12 trials, all live-only, 0 stub checks):**
- Wrist-check models: 152 Flash-Lite (`gemini-flash-lite-latest`: 143, `gemini-3.5-flash-lite`: 9) and 13 full Flash (`gemini-3-flash-preview`: 9, `gemini-3.7-flash`: 2, `gemini-3.8-flash`: 2).
- Faults caught on first check (any reason): 11/12 (91.7%, 95% CI [61.5%, 99.8%]).
- Faults caught with matching reason: 10/12 (83.3%, 95% CI [51.6%, 97.9%]).
- Trials recovered to full success: 10/12 (83.3%, 95% CI [51.6%, 97.9%]).
- By fault kind: `tip_miss` caught 4/4 (matching reason 4/4, recovered 4/4); `dispense_high` caught 4/4 (matching reason 4/4, recovered 4/4); `dry_aspirate` caught 3/4 (matching reason 2/4, recovered 2/4).
- Real recoveries vs false-alarm retries: 10 real recoveries and 7 false-alarm retries (21 total retries, 1 halt, 8 false alarms in fault trials).
- Steps completed: 248/269 (92.2%). Collisions: 0.

**Well reads by source (`wells_source`, 6 row-A wells per dispense check):**
- Nominal (96 dispense checks, 576/576 wells correct): `vlm-discs` 62 checks (64.6%, 372/372 wells), `wrist-colour-crosscheck` 26 checks (27.1%, 156/156 wells), `offline-stub` 8 checks (8.3%, 48/48 wells).
- Faults (69 dispense checks, 414/414 wells correct): `vlm-discs` 48 checks (69.6%, 288/288 wells), `wrist-colour-crosscheck` 21 checks (30.4%, 126/126 wells), `offline-stub` 0 checks.
- Combined (165 dispense checks, 990/990 wells correct): `vlm-discs` 110 checks (66.7%, 660/660 wells), `wrist-colour-crosscheck` 47 checks (28.5%, 282/282 wells), `offline-stub` 8 checks (4.9%, 48/48 wells).

### Reflection trade-off and demo caveats

Turning on the reflection loop trades healthy-run completion for fault detection. Without reflection, the same pipeline finishes all trials. With reflection on, it caught 11/12 induced faults (10/12 with matching reason), while false alarms halted 4 of 20 healthy runs (4 of 17 live-only).

All 4 nominal halts (trials 7, 12, 14, and 16) happened at step 2, the first aspirate from the reservoir. That same step accounts for 23 of the 26 nominal false-alarm checks. The likely cause is visual contrast: the blue liquid inside the tip sits directly over the bright blue reservoir background, so the VLM reports "no tip" or "tip is empty" even when a filled tip is mounted.

In the edited demo video `brain_v2_demo.mp4` (and in `brain_v2_uncut.mp4`), the induced `dry_aspirate` fault at step 2 was caught and retried for the wrong reason. The VLM answered `"no tip on the pipette"` even though the mounted empty tip is visible in the wrist inset, and the on-screen retry banner shows that wrong reason.

### Live plate-shift runs (`results/brain_v2/live_shift.json`)

3 of 3 runs detected the shift, halted the stale pose binding, re-bound the remaining steps to the new VLM pose (with no LLM call), and finished with matching volumes, 0 collisions, peak force 3.61 N, 0 false alarms, and 0 fallback checks.

These 3 runs are 3 repeats of one fixed 3.6 cm shift (+3 cm in X and -2 cm in Y). Because `run_shift_recovery` runs with `amplitude_m=0.0`, the seed does not vary the starting bench layout or shift vector. Planner: `deepseek-v4-pro:cloud` (27 steps on runs 0 and 1, 22 steps on run 2). Wrist checks (39 total): 36 `gemini-3.5-flash-lite` and 3 `gemini-3-flash-preview` (overhead perception also used `gemini-3.7-flash` on run 1). Plate VLM error was 0.57 to 0.81 mm before the shift and 0.35 to 0.40 mm after.

### Demo videos and stills (`results/brain_v2/`)

- `results/brain_v2/brain_v2_demo.mp4` (`results/brain_v2/video_summary.json`): 110 s (rendered with `--seconds 110`, overriding the 72 s code default), 1280×720, 24 fps, 27/27 steps, 0 collisions, peak force 3.62 N, plate VLM error 0.81 mm before the shift and 0.92 mm after. Planner: `deepseek-v4-pro:cloud`. All 16 wrist checks used full Flash (`gemini-3.6-flash`: 13, `gemini-3.5-flash`: 2, `gemini-3-flash-preview`: 1). That is a stronger model tier than the Flash-Lite evaluation above, so its 3/3 real recoveries and 0 false alarms do not represent the evaluated Flash-Lite setup.
- `results/brain_v2/brain_v2_uncut.mp4` (`results/brain_v2/uncut_summary.json`): 137.7 s simulator time (VLM API waits cut out), 1280×720, 24 fps, no title cards, no plate shift, 1 induced fault (`dry_aspirate` at step 2), 22/22 steps, 0 collisions, peak force 3.61 N. Planner: `deepseek-v4-pro:cloud`; all 17 wrist checks used `gemini-3.5-flash-lite`. It had 1 real recovery at step 2 (2 retries, first flagged as "no tip", second as "tip empty") and 1 false-alarm retry episode on healthy step 11 (2 retries; one more would have halted the run).
- Stills extracted from `brain_v2_demo.mp4` in `results/brain_v2/`:
  - `still_01_plan.png`
  - `still_02_reject.png`
  - `still_03_vlm_boxes_overhead.png`
  - `still_04_robotiq_gripper_closeup.png`
  - `still_05_wrist_boxes_step_check_pass.png`
  - `still_06_induced_failure_reflection_retry.png`
  - `still_07_recovered_after_retry.png`
  - `still_08_plate_shift_halt.png`
  - `still_09_recovery_dispense.png`
  - `still_10_final_volumes_summary.png`

At commit `1760512`, `pytest` passed 71 tests (`results/brain_v2/pytest.txt`). On the current branch, `pytest` passes 91 tests.

## Limitations

- **Labware detail geoms are visual-only:** Pipette capsules (`pipette_collar`, `pipette_body`, `pipette_shaft`, `pipette_ejector`, `pipette_tip`) and tool-stack colliders have collisions enabled (`contype=1, conaffinity=1`), as do primary labware colliders (`plate_body`, `rack_box`, `waste`, `reservoir_*`, `bench`), while `pipette_tip_liquid` and labware detail geoms (`tip_post_*`, `plate_wall_*`, `plate_rim_*`, `cup_*`) remain non-colliding (`contype=0, conaffinity=0` in `scene.py`). Because nominal action heights clear `plate_body` and `rack_box`, fine recess/post misses are still checked against perceived targets rather than micro-feature contacts.
- **Induced faults apply only on attempt 0:** `executor.py` injects a fault only on `attempt == 0`. Every retry runs without the fault offset, so any detected fault succeeds on retry unless another false alarm halts the trial. Persistent faults are not tested.
- **Tip and liquid visuals are ledger-driven:** Tip visibility, tip liquid, and row-A well liquid columns are colour and alpha switches driven by the volume ledger (`scene.py`), not simulated fluids. When `wrist-colour-crosscheck` runs on dispense checks, it reads colours drawn directly from that ledger.
- **Ledger rollback on false alarms is sim-only:** When a reflection check fails on a healthy step, `executor.py` rewinds the simulator ledger and visuals back to the pre-step snapshot before replaying. On a real robot, liquid already aspirated or dispensed cannot be undone. Blindly replaying an irreversible liquid step after a false alarm would risk double aspiration or double dispensing; real hardware needs liquid-level sensing (pressure or capacitance) or an operator halt instead.
- **Second look on failed wrist checks:** When a live wrist check fails, `reflection.py` asks the VLM once more on the exact same frame and clears the failure if the second call passes. This was added after seeing false alarms on seed-0 eval trials. It overturned 7 nominal and 4 fault first-call fails (keeping only the second call in the log, which lowered nominal false alarms from 33/238 or 13.9% on one look to 26/238 or 10.9%). Asking again only after a fail lowers false alarms, but also makes real faults easier to miss.
- **Scene-specific plate Y bias calibration (`PLATE_BOX_BIAS_M`):** `vlm.py` adds a fixed +3.3 mm Y offset to the perceived plate pose only when the provider is `gemini` (not for the offline stub). This offset was measured on 10 live frames of this bench scene to cancel a ~2 px downward box shift in Gemini's overhead plate detections. Reported plate errors (0.68 mm mean in eval, 0.8 to 0.9 mm in video) are measured after applying this calibration.
- **A missed fault continues silently:** `executor.py` stops a trial only on a reflection halt or a `before_step` stop, not on a non-OK step or a missed fault. If reflection misses an induced fault, the bench ledger falls out of sync with the expected ledger and the run finishes with wrong final well volumes and `error=None` (this happened once in fault row 1, `dry_aspirate` at step 17).

## Legacy v1 benchmark (`evaluate.py`)

`evaluate.py` is the v1 controller and IK benchmark. Twenty trials (unless you pass `--trials`) move the plate, tip rack, and reservoir independently by up to ±12 mm in X and Y, using ground-truth simulator poses (`targets=None`), the cached 17-step reference plan, and no VLM or reflection loop.

- Share of plan steps that reach the pose, pass the supervisor, and update the ledger. Target: at least 90%.
- Collision count (arm against the bench, or the arm against itself). Target: 0.
- Peak applied translational force after the supervisor. Target: below 18 N.
- Final volume and concentration of wells A1 to A6 against the table in the protocol.

The report is `eval_report.json` and `eval_report.md` in the output directory. The script exits 1 when a target is missed. The numbers in the report are the run you just produced.

`rfe_pipette/reports/eval_report.md` and `eval_report.json` hold the v1 20-trial ground-truth run on the Menagerie UR5e (commit `373880c`, no VLM, no reflection: 100% of steps 340/340, 0 collisions, peak force 4.57 N, well volumes matched the protocol table). The matching v1 video is `rfe_pipette/media/demo.mp4`: 75 s, 1280×720, 30 fps. The status line is the controller phase, so aspirate and dispense are on screen only while the tip is at the well or reservoir, and those contacts are held for at least half a second. `run_full.sh` on the laptop uses that same frame size.

`python -m rfe_pipette.brain` runs the plate-shift recovery demo. After the dispense into A1, the plate moves by a fixed 3 cm in X and -2 cm in Y (3.6 cm total). The vision step measures the new pose from the camera, the checker halts the stale binding, and the remaining steps are re-bound to the new pose with no new LLM call. (The video overlay still prints the word "replan" for that re-bind step.) The report says whether the shift was detected, whether the volume table still matched, and the vision error in metres against the simulator (that comparison is the only use of the body positions). `rfe_pipette/media/brain_demo.mp4` (72 s, 1280×720) is the older v1 offline cut of that run (mock planner and stub VLM). `rfe_pipette/reports/brain_report.md` has been updated with the v2 live summary while keeping the old v1 offline record labeled as archived.

## Tests

`bash rfe_pipette/scripts/setup_ubuntu.sh` installs `requirements-dev.txt` (runtime packages plus pytest) into `.venv`. On a venv you created by hand:

```bash
python -m pip install -r rfe_pipette/requirements-dev.txt
python -m pytest rfe_pipette/tests -q
```

The executor tests run one nominal trial and one shifted trial in MuJoCo. They do not need a GPU.

## Live run

```bash
export MUJOCO_GL=egl RFE_PLAN_PROVIDER=ollama RFE_VLM_PROVIDER=gemini
export OLLAMA_BASE_URL=http://localhost:11434/v1 OLLAMA_HOST=http://localhost:11434
export OLLAMA_MODEL=deepseek-v4-pro:cloud      # ollama pull deepseek-v4-pro:cloud
export GEMINI_VLM_MODEL=gemini-3-flash-preview # GEMINI_API_KEY comes from the environment
python -m rfe_pipette.brain                    # one plate-shift recovery, prints live/offline per part
python -m rfe_pipette.live_eval --trials 20 --shift-runs 3 --out results/brain_live
python -m rfe_pipette.render_brain --seconds 72 --out results/brain_live/brain_demo_live.mp4
```

`live_eval` refuses to run on the mock planner or the stub vision. Each trial moves the labware by up to ±12 mm, lets the VLM find it, asks the LLM for the plan (protocol text only, skipping the plan cache), runs the checker on the perceived poses, and drives the arm to those perceived poses. Ground truth is read only to score the vision error. The VLM answers in 0 to 1000 box coordinates on the overhead image; each pose comes from intersecting the box centre with the labware's mid-height plane (plus the +3.3 mm Y bias calibration on the plate for Gemini). Well fill states are read from the Basler wrist camera (`_wells_via_wrist` in `vlm.py`, and `Reflector` after each dispense), not from an overhead close-up: the arm moves above the perceived plate pose, takes a wrist frame, and matches detected liquid discs to row-A wells using that perceived pose.

In the video the boxes are the VLM's own, drawn on the overhead camera frame it was given and projected into the bench view. The plate error line changes after the shift, and the reject banner is the checker's sentence.

## Tool stack, wrist camera and reflection loop

**Procedural tool stack** (built solely from MuJoCo primitives: cylinders, boxes, and capsules; `models/aic_assets/` is intentionally not included, and no vendor CAD meshes are bundled). The stack mounts a camera plate (`cam_mount`), F/T sensor (`ft_sensor`), three wrist camera housings/lenses (`center_camera_link`, `left_camera_link`, `right_camera_link`), and a two-jaw pipette holder (`pipette_holder`, `holder_finger_l`, `holder_finger_r`) at the UR5e flange (`tool0`). The holder jaws are fixed around the 28 mm pipette body with no extra joints (`nq == 6`, `nu == 6`); the tip sits 0.32 m from the flange.

**Wrist camera.** The center wrist camera (`wrist_center`, 1152 × 1024, horizontal FOV 0.8718 rad, near clip 0.07 m) is a MuJoCo camera mounted on `center_camera_link`. Its pose follows the arm; plate poses for reading it come from the VLM, not from the simulator.

**Reflection loop** (`reflection.py`, idea from Reflection Robotics RM-1). After every `pick_tip`, `aspirate`, and `dispense`, the wrist frame goes to the VLM with a 3x zoom on the pipette end. It answers: tip present, tip holds liquid, and boxes on liquid discs in wells. On dispense checks where the VLM returns no disc on a well, a pixel colour cross-check (`wrist-colour-crosscheck`) reads the well states instead. The answer is compared with what the plan says should be true. On a failed live check, the reflector asks the VLM once more on the same frame (second look) before counting the step as failed. A confirmed mismatch replays the step from the pre-step ledger (up to 2 retries), then halts. On screen: `Step check: PASS`, `Reflection: retry n/2`, and a recoveries counter.

**Induced failures** (`executor.FAULTS`): missed tip pick (approach 8 mm off the post), aspirate with the tip 16 mm above the liquid, and dispense 16 mm above the well. Faults apply only on attempt 0. The arm moves to the wrong pose and skips the liquid effect; only the wrist image can tell. A check that fails on an unfaulted step is a false alarm, and in simulation it rewinds the ledger to the pre-step snapshot before replaying (see Limitations).

```bash
python -m rfe_pipette.reflect_eval --nominal 20 --faults 12 --out results/brain_v2/reflect_eval.json  # Clopper-Pearson 95% CIs on per-trial rates
python -m rfe_pipette.render_brain --out demo.mp4                                     # 72 s default; induced failures on by default
python -m rfe_pipette.render_brain --seconds 110 --out demo_v2.mp4                    # 110 s cut used for results/brain_v2/brain_v2_demo.mp4
python -m rfe_pipette.render_brain --uncut --no-shift --out uncut.mp4                 # one simulator-time take (VLM waits cut out), no title cards
```

Fallbacks are labeled: if every Gemini model is out of quota, a check falls back to an offline colour test (`offline-stub (fallback)`), which cannot tell a missed tip at the rack from a mounted one.
