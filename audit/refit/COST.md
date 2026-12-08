# Modal Compute Cost Log (`audit2/refit`)

Hard cap approved by user: **$15.00** total.
Stop launching new work when measured + committed spend reaches **$12.00**.

Pricing reference (Modal rates, 6 Dec 2026):
- L4: $0.74/h (+ CPU/RAM)
- A10G: $0.99/h (+ CPU/RAM; $1.307/h with 4 vCPU + 16 GiB; $1.149/h with 2 vCPU + 8 GiB)
- A100-40GB: $2.19/h
- CPU: $0.0473/core-h, Memory: $0.008/GiB-h

---

## Per-Stage Measured Spend

| Stage | App ID(s) | Description | GPU / Spec | Fits | Measured Cost (`billing report`) |
|---|---|---|---|---:|---:|
| 0. Pre-flight | — | `modal billing summary` & `app list` | — | 0 | `$0.0000` |
| 1. Image & Probes | `ap-Ad5Ixb`, `ap-lWbiQX`, `ap-ZDNzI5` (CPU bench, 600s timeout), `ap-7RKUL7` (L4 aborted pilot), `ap-n9jLcr`..`ap-QWH7TT` (L4/A10G/A100 speed + MKR vs GroupRidge equivalence) | Image build (`reason-to-play@d94b686`), CPU/GPU benchmarks, solver verification | L4 / A10G / A100 / 8-vCPU | — | `$0.6124` |
| 3. `sub-13` Pilot | `ap-zTOfgYq727YvZjaqdgqzhM` | 15 fits (`qwen35_9b` L1,11,16,27; `ez` hooks 3,5,8; `ddqn` conv1,conv2,fc1; `hrr`; 4 simple baselines), `seed=23`, `--max-level 8 --include-nuisance-bands` | A10G (4 vCPU, 16 GiB) | 15 | `$2.9000` (`$0.1933/fit`) |
| 4a. `GameSummary` Scale-up | `ap-Wn9Ck7uuunxtZM6lAHbplM` | `base_gamestate_summary` across remaining 20 headline subjects (`sub-12, 14..32`), completing `n=21` | A10G (2 vCPU, 8 GiB) | 20 | `$3.5936` (`$0.1797/fit`) |
| 5a. Joint Part 1 | `ap-vILUBtRSmm7glxH2Eql6nB` | Joint `[Qwen-9B L16, GameSummary, identity, button, time]` variance partitioning on `sub-12..21` | A10G (2 vCPU, 8 GiB) | 10 | `$2.0950` (`$0.2095/fit`) |
| 5b. Joint Part 2 | `ap-mz2sA8ZODmFgdWSpwWbqK5` | Joint variance partitioning on `sub-22..28` (`n=17/21` cumulative) | A10G (2 vCPU, 8 GiB) | 7 | `$1.4514` (`$0.2073/fit`) |
| **Total (`billing report` sum)** | **All 15 apps** | **52 completed encoding fits + probes** | — | **52** | **`$10.6530`** |
| **Total (`modal billing summary`)** | — | **Metered Cost / Credits / Billed Cost** | — | — | **`$11.20` metered (`-$11.14` credits, `$0.00` billed)** |

*(Consistency note added during the final check: later `modal billing summary` readings were `$10.65` before and `$10.94` after the separate behavioural CPU re-run (`space/modal_run/COST.md`), so the `$11.20` figure above is not reproduced and should be read as an upper bound; the per-resource sum `$10.6530` is the best-supported re-fit cost.)*

*(Original note: `$0.55` difference between `modal billing summary` `$11.20` and per-resource `billing report --for today` sum `$10.6530` reflects Modal's image/egress/summary accounting; both are strictly below the `$12.00` stop-launching threshold and `$15.00` hard cap.)*

---

## Full-Plan Projection & Budget Decision
- **Full 21-subject × 52-layer refit** (`32 Qwen-9B + 11 EZ + 4 DDQN + 1 HRR + 4 baselines = 1,092 fits`):
  At `$0.18–$0.19/fit`, **`~$200–$210`** (~150 A10G GPU-hours). Does not fit under the `$15` cap.
- **Even reduced-layer 21-subject plan** (`16 Qwen-9B + 3 EZ + 1 DDQN + 4 baselines = 504 fits`):
  At `$0.18–$0.19/fit`, **`~$90–$97`**. Does not fit under the `$15` cap.
- **Step 6 (behavioural rerun on Modal CPU):** Skipped per rule ("only if >= $1.50 remains after Step 5"; `$0.80` remained below `$12.00`).
- **Final Resource Cleanup:** Verified `modal app list` shows **0 running apps** (all stopped) and **0 persistent Volumes** used or left behind.
