# Plate-shift and reflection report (refreshed for v2, with archived v1 baseline)

## Live v2 results (commit 1760512, 12 Dec 2026)

This section replaces the stale v1 offline baseline below. All live v2 runs used `ollama` (`deepseek-v4-pro:cloud`) for planning and `gemini` (Flash and Flash-Lite fallback chain) for vision. Full rebuilt reflection metrics live in `rfe_pipette/reports/reflect_eval_v2_metrics.md` and `rfe_pipette/reports/reflect_eval_v2_metrics.json`; raw logs, videos, and stills live in `results/brain_v2/`.

### Live plate-shift runs (`results/brain_v2/live_shift.json`)

- Runs: 3/3 detected the shift, halted the stale pose binding, re-bound the remaining steps to the new VLM pose (no new LLM call), and finished with matching volumes.
- Important note: these are 3 repeats of one fixed 3.6 cm shift (+3 cm in X, -2 cm in Y; `amplitude_m=0.0`, so `seed` did not change the starting pose or shift vector).
- Plan lengths: 27/27 steps on runs 0 and 1, 22/22 steps on run 2.
- Safety and errors: 0 collisions, peak applied force 3.61 N (note: pipette and most labware contact geoms have collisions disabled, see `rfe_pipette/README.md` Limitations), 0 false alarms, 0 fallback checks.
- VLM plate error: 0.57 to 0.81 mm before the shift, 0.35 to 0.40 mm after (with the +3.3 mm Y calibration `PLATE_BOX_BIAS_M` for Gemini).
- Models used for wrist checks (39 total): 36 `gemini-3.5-flash-lite` and 3 `gemini-3-flash-preview` (overhead perception also used `gemini-3.7-flash` on run 1).

### Live reflection evaluation (`rfe_pipette/reports/reflect_eval_v2_metrics.md`)

- Wrist-check models across all 32 trials (403 checks): 388 live checks (374 Flash-Lite = 96.4%, 14 full Flash = 3.6%) and 15 `offline-stub (fallback)` checks in nominal trials 17, 18, and 19 after daily quota ran out.
- Nominal block (20 trials, ±12 mm labware noise, no injected faults): 16/20 trials finished (80.0%, 95% CI [56.3%, 94.3%]); live-only 13/17 (76.5%, 95% CI [50.1%, 93.2%]). False alarms halted 4/20 healthy runs (all 4 at step 2, first aspirate from the blue reservoir, which also caused 23/26 nominal false-alarm checks). False-alarm rate per check: 26/238 (10.9%) all, 26/223 (11.7%) live checks only. Real recoveries: 0; false-alarm retries: 11. Mean VLM plate error: 0.68 mm.
- Induced-fault block (12 live-only trials, 0 stub checks): 11/12 caught on first check for any reason (91.7%, 95% CI [61.5%, 99.8%]), 10/12 caught with matching reason (83.3%, 95% CI [51.6%, 97.9%]), 10/12 trials recovered (83.3%). Real recoveries: 10; false-alarm retries: 7 (1 halt). One missed `dry_aspirate` fault continued silently to wrong volumes with `error=None`.
- Well reads by source across 165 dispense checks (990/990 wells correct, clustered by trial): `vlm-discs` 110 checks (66.7%, 660/660), `wrist-colour-crosscheck` 47 checks (28.5%, 282/282), `offline-stub` 8 checks (4.9%, 48/48).

### Demo videos and stills (`results/brain_v2/`)

- `results/brain_v2/brain_v2_demo.mp4` (`video_summary.json`): 110 s (rendered with `--seconds 110`, overriding the 72 s default), 27/27 steps, 3/3 real recoveries, 0 false alarms. All 16 wrist checks used full Flash (`gemini-3.6-flash`: 13, `gemini-3.5-flash`: 2, `gemini-3-flash-preview`: 1), stronger than the Flash-Lite eval above. Caveat: the induced `dry_aspirate` fault at step 2 was caught for the wrong reason (`"no tip on the pipette"` while a tip is visible).
- `results/brain_v2/brain_v2_uncut.mp4` (`uncut_summary.json`): 137.7 s simulator time (VLM waits cut out), no title cards, no plate shift, 1 induced fault (`dry_aspirate` at step 2), 22/22 steps, 17/17 checks on `gemini-3.5-flash-lite` (1 real recovery at step 2, 1 false-alarm retry episode on healthy step 11).
- Stills in `results/brain_v2/`: `still_01_plan.png`, `still_02_reject.png`, `still_03_vlm_boxes_overhead.png`, `still_04_robotiq_gripper_closeup.png`, `still_05_wrist_boxes_step_check_pass.png`, `still_06_induced_failure_reflection_retry.png`, `still_07_recovered_after_retry.png`, `still_08_plate_shift_halt.png`, `still_09_recovery_dispense.png`, `still_10_final_volumes_summary.png`.
- Tests: 71 passed at commit `1760512` (`results/brain_v2/pytest.txt`); 91 passed on the current branch (`agy-review-fixes`).

## Archived v1 baseline (offline mock planner + stub VLM)

The record below is kept for history only. It came from an older v1 build with no `OLLAMA_API_KEY` and no `GEMINI_API_KEY` (offline mock planner, cached 17-step plan, offline stub VLM, no reflection loop).

- Detected: yes (perceived plate moved 3.6 cm, checker halted the stale binding)
- Recovery: yes (17/17 steps, 0 collisions, peak 4.34 N, well volumes matched)
- VLM plate error before the shift: 1.9 mm
- VLM plate error after the shift: 2.0 mm
- VLM rack error: 3.2 mm
- VLM reservoir error: 7.3 mm
- Matching v1 ground-truth eval (`rfe_pipette/reports/eval_report.md`, commit `373880c`, `targets=None`, no VLM): 340/340 steps, 0 collisions, peak 4.57 N.
- `pytest rfe_pipette/tests` at that v1 commit: 29 passed.
