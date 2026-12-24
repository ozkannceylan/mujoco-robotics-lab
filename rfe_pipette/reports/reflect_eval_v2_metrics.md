# Reflection Eval v2 Metrics (Rebuilt from Existing Trial Rows)

> **Provenance Note (Reference-Only):** These historical metrics come from the archived pre-integration `rfe_pipette` scene (before the procedural tool stack, pipette colliders, and the TwinCAT/ST commit guard). The raw 32-trial JSON file is not included in this branch, so these numbers are reference-only and not directly reproducible from this checkout.

## Provenance

- **Code `git_sha`:** `1760512 (from run log)`
- **Source file:** `results/brain_v2/reflect_eval.json` (unchanged)
- **Started:** `2026-12-11 09:52:13 CET (from run.log)`
- **Finished:** `2026-12-12 20:03:07 CET (from run_12dec.out)`
- **Source mtime (UTC):** `2026-12-12T19:03:07Z`
- **Rebuilt at (UTC):** `2026-12-14T17:21:21Z`
- **LLM:** `ollama` / `deepseek-v4-pro:cloud`
- **VLM provider:** `gemini`
- **Run segments:**
  - `run.log` (commit `1760512`): `2026-12-11 09:52:13 CET` → `2026-12-11 10:38:00 CET` (exit `1`)
  - `run_12dec.out` (commit `1760512`): `2026-12-12 19:39:14 CET` → `2026-12-12 20:03:07 CET` (exit `0`)

> Note: Per-trial rates are listed first with exact Clopper-Pearson 95% CIs. Step-level, check-level, and well-level observations are clustered within trials (not independent), so binomial CIs are omitted.

## Nominal Block (Per-Trial Rates First)

| Metric | Result |
|---|---|
| Trials succeeded (all) | 16/20 (80.0%, 95% CI [56.3%, 94.3%]) |
| Trials succeeded (live-only, excl. stub trials [17, 18, 19]) | 13/17 (76.5%, 95% CI [50.1%, 93.2%]) |
| Trials halted | 4/20 (20.0%, 95% CI [5.7%, 43.7%]) |
| Trials with ≥1 false alarm | 12/20 (60.0%, 95% CI [36.0%, 80.9%]) |
| Real recoveries vs false-alarm retries | 0 real / 11 false-alarm retries (4 halts) |
| Wrist checks (live / offline-stub) | 238 total (223 live, 15 stub) |
| False-alarm checks (all checks) | 26/238 (10.9%; not independent, CI omitted) |
| False-alarm checks (live checks only) | 26/223 (11.7%; not independent, CI omitted) |
| False-alarm checks (live-only trials) | 23/196 (11.7%; not independent, CI omitted) |
| Steps completed (all trials) | 370/450 (82.2%; not independent, CI omitted) |
| Steps completed (live-only trials) | 299/379 (78.9%; not independent, CI omitted) |
| Collisions / peak force | 0 / 3.818 N |
| Mean VLM plate error | 0.68 mm |

## Induced-Fault Block (Per-Trial Rates First)

| Metric | Result |
|---|---|
| Faults injected (live-only) | 12 (12 live-only, 0 stub checks) |
| Caught on first check (any reason) | 11/12 (91.7%, 95% CI [61.5%, 99.8%]) |
| Caught with matching reason | 10/12 (83.3%, 95% CI [51.6%, 97.9%]) |
| Recovered trials | 10/12 (83.3%, 95% CI [51.6%, 97.9%]) |
| Real recoveries vs false-alarm retries | 10 real / 7 false-alarm retries (21 retries, 1 halt, 8 false alarms) |
| Steps completed | 248/269 (92.2%; not independent, CI omitted) |
| Collisions | 0 |

### By Fault Kind

| Fault Kind | Caught (any reason) | Caught (matching reason) | Recovered |
|---|---|---|---|
| `tip_miss` | 4/4 (100.0%, 95% CI [39.8%, 100.0%]) | 4/4 (100.0%, 95% CI [39.8%, 100.0%]) | 4/4 (100.0%, 95% CI [39.8%, 100.0%]) |
| `dry_aspirate` | 3/4 (75.0%, 95% CI [19.4%, 99.4%]) | 2/4 (50.0%, 95% CI [6.8%, 93.2%]) | 2/4 (50.0%, 95% CI [6.8%, 93.2%]) |
| `dispense_high` | 4/4 (100.0%, 95% CI [39.8%, 100.0%]) | 4/4 (100.0%, 95% CI [39.8%, 100.0%]) | 4/4 (100.0%, 95% CI [39.8%, 100.0%]) |

## Wrist-Check Models & Stub Breakdown

Combined checks: **403** (**388** live, **15** offline-stub fallback across trials [17, 18, 19]).

| Tier | Combined | Share of Live | Nominal | Faults |
|---|---:|---:|---:|---:|
| `flash` | 14 | 3.6% | 1 | 13 |
| `flash-lite` | 374 | 96.4% | 222 | 152 |
| `offline-stub` | 15 | — | 15 | 0 |

| Model | Combined | Nominal | Faults |
|---|---:|---:|---:|
| `gemini-flash-lite-latest` | 208 | 65 | 143 |
| `gemini-3.5-flash-lite` | 166 | 157 | 9 |
| `offline-stub (fallback)` | 15 | 15 | 0 |
| `gemini-3-flash-preview` | 9 | 0 | 9 |
| `gemini-3.7-flash` | 2 | 0 | 2 |
| `gemini-3.8-flash` | 2 | 0 | 2 |
| `gemini-3.5-flash` | 1 | 1 | 0 |

## Well Reads by Source (`wells_source`)

Legacy rows labeled offline-stub dispense checks as `vlm-discs`; those are re-classified under `offline-stub` via `fallback=true`.

| Block | Source | Dispense Checks | Share | Well Reads (not independent) |
|---|---|---:|---:|---|
| Nominal | `vlm-discs` | 62 | 64.6% | 372/372 (100.0%) |
| Nominal | `wrist-colour-crosscheck` | 26 | 27.1% | 156/156 (100.0%) |
| Nominal | `offline-stub` | 8 | 8.3% | 48/48 (100.0%) |
| **Nominal total** | — | **96** | **100.0%** | **576/576 (100.0%)** |
| Faults | `vlm-discs` | 48 | 69.6% | 288/288 (100.0%) |
| Faults | `wrist-colour-crosscheck` | 21 | 30.4% | 126/126 (100.0%) |
| Faults | `offline-stub` | 0 | 0.0% | 0/0 (—) |
| **Faults total** | — | **69** | **100.0%** | **414/414 (100.0%)** |
| Combined | `vlm-discs` | 110 | 66.7% | 660/660 (100.0%) |
| Combined | `wrist-colour-crosscheck` | 47 | 28.5% | 282/282 (100.0%) |
| Combined | `offline-stub` | 8 | 4.9% | 48/48 (100.0%) |
| **Combined total** | — | **165** | **100.0%** | **990/990 (100.0%)** |
