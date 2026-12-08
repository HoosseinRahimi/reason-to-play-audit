# Investigation 9 (Reasoning Ablation) & Part VII (Paper-Wide Claim Audit)

> **Note:** For authoritative final status classifications, see [`../AUDIT_REPORT.md`](../AUDIT_REPORT.md). Paths below correspond to `space/` layout (`data/`, `out/`, `audit/`).

**Paper:** *Reason to Play: Behavioral and Brain Alignment Between Frontier LRMs and Human Game Learners* (`arXiv:2605.08019v1`, 8 May 2026; `paper/2605.08019v1.txt`)  
**Code pinned:** `upstream/` (`botcs/reason-to-play-src@d94b686666c34743356fef2b13b4b9c57f3ab994`, restored 2026-09-27)  
**Data pinned:** `csbotos/reason-to-play@0c674c3ff19b64a55f3fba6d862f5fb828292b74` (`data/behavior/lrm/`, `data/results/behavioral/retained-episode-table.csv`, `out/episodes_rebuilt.csv`)  
**Evidence files in this folder:** `audit_lrm_replays.py`, `ablation_metrics.py`, `factorial_power_cost.py`, `lrm_runs_summary.csv`, `lrm_condition_comparison.csv`, `lrm_metadata_audit.json`, `ablation_metrics.csv`, `factorial_cost_estimates.csv`, `COMMANDS.md`.

---

## Part 1 — Investigation 9: Reasoning Ablation Audit (`copied-reasoning` vs. `action-only`)

### 1.1 What the ablation actually manipulates (Paper vs. Code vs. Released Replays)

Paper §2.4 (p. 4) claims: *"We test two conditions that differ only in what appears in the assistant message: ... Action-only. The assistant message contains only the action field. The model's reasoning mode is disabled, thus no reasoning trace appears in context. ... The user-message template (observation format, action log, feedback) is identical across both conditions; only the assistant-message schema differs."*

Inspecting `upstream/agents/lrm/` (`config.py`, `prompting/harness.py`, `gameplay/agent.py`, `backends/adapters/openrouter.py`, `prompts/gameplay/*.txt`) and all 193 released LRM replays (`lrm_metadata_audit.json`, `lrm_runs_summary.csv`) shows that **at least seven experimental variables change simultaneously** between `copied-reasoning/elaborate` and `action-only/elaborate`:

| Dimension | `copied-reasoning` (`elaborate`) | `action-only` (`elaborate`) | Evidence / Impact |
|---|---|---|---|
| **1. API thinking mode (`reasoning.effort`)** | `"medium"` (`config.py:171`) | `"none"` (`config.py:169`) | Changes test-time compute *at decision `t`* as well as history. |
| **2. Actual reasoning tokens generated** | Generated on all logged steps (mean **228.8–1,100.2** tok/step). | **0** on V3.2 & all Qwen3.5 (with logs), **BUT leaked heavily on DeepSeek V4!** V4-Flash: **2,222/11,831** steps (18.8%, mean **432.4** tok/step); V4-Pro: **3,029/11,569** steps (26.2%, mean **988.4** tok/step). | OpenRouter did **not** disable thinking for DeepSeek V4 in `action-only`; it only stripped the trace after generation (`harness.py:309`). |
| **3. Prior reasoning in conversation history** | Assistant msg = `{"rationale": <hidden CoT>, "action": ...}` (`harness.py:322`). | Assistant msg = `{"action": ...}` (`harness.py:310`); `rationale` discarded. | Confounds within-step thinking compute with cross-turn reasoning memory. |
| **4. System prompt text** | `copied-reasoning_elaborate.txt` (2,996 chars): instructs *"think when it helps"*, *"Track which interactions you've tested"*, warns of cap saturation. | `action-only_elaborate.txt` (2,235 chars): states *"Any reasoning you do lives in the forward pass"*, adds *"Compare consecutive states"* under *What You Know*. | Prompt instructions differ in 4 sections (`diff` verified). |
| **5. Retained observation history (`truncate_if_needed`)** | `context_usage_fraction=0.3` drops oldest `(user, assistant)` pairs sooner because each assistant turn holds 229–1,100 reasoning tokens. Median max conv length: **159 msgs (~79 turns)** on V3.2; **214 msgs** on Qwen-27B. | Same `0.3` cap holds **more** past observations: median max conv length **288 msgs (~143 turns)** on V3.2; **586 msgs** on Qwen-27B. | `copied-reasoning` sees **fewer** past observation turns (`2,362` vs `557` truncations on V3.2). |
| **6. Frame/token/API budgets & stopping rules** | **Heterogeneous across models/games:** 10 git hashes; `max_consecutive_losses` ∈ {4, 7, None}; `max_tokens` ∈ {4096, 8192, 16384, 32768, 65536}; `api_budget` ∈ {$45, $180, $360, None}; `total_frame_budget` ∈ {2700, 4500}; **11/12 V4-Flash resumed**, **12/12 Qwen-9B crashed** (median **119** decisions), **11/12 V4-Pro incomplete/crashed** (4 explicit crashes; `zelda_vgfmri4` crashed at **step 1**). | **Uniform** (April 30 sweep, `total_frame_budget=4500`, `mcl=7`, `max_tokens=16384`, `api_budget=$45`, 0 resumes) **EXCEPT Qwen-9B** (April 19 sweep: `total_frame_budget=2700` → **675** decisions, `max_tokens=4096`, no `mcl`, no `api_budget`, no token logs) and **V4-Pro** (3 `$45` API-budget crashes). | Stopping & budgets are **not** matched; Qwen-9B and V4-Pro suffer massive differential attrition in `copied-reasoning`. |
| **7. Identical across conditions** | Step-0 user observation format (`formatted_obs` verified equal), action space (`up/down/left/right/action/wait/reset`), `idle_frames=3`, `temperature=0.5`, `top_p=0.95`, `seed=0`, `blocked_curricula` (`consecutive_wins_required=2`), `elaborate` rules. | Same. | Confirmed from replay metadata and step-0 inspection. |

Note also: `retained-episode-table.csv` contains **83** `prompted-rationale` rows (`reasoning.effort="none"` + inline text rationale, including a complete 12-game run for `Qwen3.5-9B` solving **30/108 = 27.8%**) and **60** `copied-reasoning/minimal` rows that are omitted from the 193-file replay release (which has only 1 `minimal` file: `deepseek-v3.2` on `bait_vgfmri4`) and omitted from the paper.

### 1.2 Quantitative Replay Comparison (`ablation_metrics.csv`, `lrm_condition_comparison.csv`)

| Model | Condition | Decisions (12 runs) | Crashes / Incomplete | Mean Input Tok/Step | Mean Reas. Tok/Step (Steps >0) | Solve % (Censored /108) | Disc. EMD (`log1p`) | Exec Med | Mean Inter. Disc. | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| **DeepSeek-V3.2** | `copied-reasoning` | 12,008 | 0 crash (9 inc, 3 comp) | 27,035 | 482.5 (12,008) | **64.8%** (70/108) | 0.371 | 51.0 | 8.75 | $99.88 |
| | `action-only` | 12,039 | 0 crash (12 inc) | 17,740 | 0.0 (0) | **17.6%** (19/108) | 0.394 | 59.5 | 5.00 | $61.21 |
| **DeepSeek-V4-Flash** | `copied-reasoning` | 11,608 | 0 crash (11 res, 2 comp) | 163,208 | 228.8 (11,599) | **59.3%** (64/108) | 0.331 | 57.0 | 7.09 | $202.23 |
| | `action-only` | 11,831 | 0 crash (12 inc) | 59,304 | **432.4 (2,222)** | **24.1%** (26/108) | 0.425 | 62.0 | 5.58 | $63.06 |
| **DeepSeek-V4-Pro** | `copied-reasoning` | 4,865 | **4 crash / 11 running** | 171,895 | 645.1 (4,865) | **40.7%** (44/108) | 0.302 | 45.0 | 8.00 | $1,174.09* |
| | `action-only` | 11,569 | 3 `$45` crashes | 47,039 | **988.4 (3,029)** | **30.6%** (33/108) | 0.571 | 53.0 | 5.44 | $398.54* |
| **Qwen3.5-9B** | `copied-reasoning` | **1,947** | **8 crash / 12 running** | 55,158 | 1,100.2 (1,483) | **11.1%** (12/108) | 0.308 | 44.5 | n/a | $11.12* |
| | `action-only` | 8,100 | 0 crash (2700-budget) | *(unlogged)* | *(0, unlogged)* | **15.7%** (17/108) | 0.390 | 64.0 | 4.25 | *(unlogged)* |
| **Qwen3.5-27B** | `copied-reasoning` | 10,268 | 0 crash (4 running) | 46,395 | 996.4 (10,268) | **47.2%** (51/108) | 0.413 | 50.0 | 9.63 | $130.62* |
| | `action-only` | 12,015 | 0 crash (12 inc) | 41,531 | 0.0 (0) | **17.6%** (19/108) | 0.295 | 57.0 | 5.00 | $125.26 |
| **Qwen3.5-35B-A3B** | `copied-reasoning` | 8,282 | **4 crash / 6 running** | 42,356 | 365.5 (6,886) | **35.2%** (38/108) | 0.398 | 63.0 | 7.83 | $72.40* |
| | `action-only` | 12,434 | 0 crash (12 inc) | 40,921 | 0.0 (0) | **13.0%** (14/108) | 0.359 | 72.0 | 4.50 | $91.83 |
| **Qwen3.5-122B-A10B** | `copied-reasoning` | 8,454 | 0 crash (3 running) | 46,443 | 694.9 (7,718) | **35.2%** (38/108) | 0.340 | 53.0 | 7.00 | $140.16* |
| | `action-only` | 12,493 | 0 crash (12 inc) | 41,223 | 0.0 (0) | **15.7%** (17/108) | 0.332 | 62.0 | 4.42 | $163.01 |
| **Qwen3.5-397B-A17B** | `copied-reasoning` | 11,913 | 0 crash (10 inc) | 43,769 | 309.2 (10,213) | **54.6%** (59/108) | 0.378 | 51.0 | 7.92 | $266.82* |
| | `action-only` | 12,369 | 0 crash (12 inc) | 41,862 | 0.0 (0) | **18.5%** (20/108) | 0.301 | 61.0 | 4.75 | $240.98 |

\* `sum_step_cost` across steps (top-level `total_cost` is `NaN` on crashed/`running` replays). Unlogged early steps on Qwen-35B/122B/397B/9B lack per-step `reasoning_tokens` counts even though `rationale` text is populated.

### 1.3 Does the paper's causal interpretation hold?

**Verdict: METHODOLOGICAL LIMITATION (confounded design) + FALSIFIED sub-claim ("uniform collapse").**  
1. **Confounded manipulation:** Even on the 5 models where `action-only` truly produced zero reasoning tokens (`V3.2`, `Qwen-27B/35B/122B/397B`), `copied-reasoning` vs. `action-only` simultaneously toggles: (a) test-time thinking compute (`effort="medium"` vs `"none"`), (b) persistence of prior reasoning in context, (c) system-prompt wording, and (d) effective observation-history window length (`truncate_if_needed`). Thus the experiment **cannot** distinguish whether gains come from **having prior rationales in context**, **test-time CoT compute at the current step**, or **both**.
2. **Failed manipulation on DeepSeek V4:** For V4-Pro (`988.4` reas. tok/step) and V4-Flash (`432.4` reas. tok/step), `action-only` **did not disable thinking**—it generated *more* reasoning tokens per step than `copied-reasoning` on ~19–26% of steps, yet solve rates still dropped sharply (V4-Flash `59.3% → 24.1%`, $p<0.001$; V4-Pro `40.7% → 30.6%`, $t=1.04$, n.s.). That unintended natural experiment suggests **omitting prior reasoning from context hurts even when test-time thinking remains active**, though provider non-compliance makes V4 uninterpretable without a proper factorial.
3. **"Uniform collapse" is falsified (`§C.4`, Fig. S16):** `Qwen3.5-9B` **improves** in `action-only` (`11.1%` → `15.7%`, and reaches `27.8%` in unreleased `prompted-rationale`), because 12/12 `copied-reasoning` runs crashed from reasoning-token saturation (median 119 steps). Across the 96 `(model, game-cohort)` pairs, `action-only > copied-reasoning` on **12/96** pairs (including V4-Pro `zelda_vgfmri4`: `5` vs `0` solved) and ties on **19/96**.

---

## Part 2 — 2×2 Factorial Experimental Design (Thinking × Prior Reasoning in Context)

### 2.1 Factors, Cells, Controls & Exact Code/Config Overrides

To unconfound **Factor A: Test-Time Thinking** (`ON`: `reasoning.effort="medium"` vs. `OFF`: `reasoning.effort="none"`) from **Factor B: Prior Reasoning in Context** (`INCLUDED`: `{"rationale": ..., "action": ...}` vs. `EXCLUDED`: `{"action": ...}`), hold **everything else strictly fixed**:
- **Fixed variables:** exact pinned model ID & provider routing (`openrouter` provider pin), single unified system prompt (neutral wording describing observations/actions/JSON output without mode-biased hints), identical `total_frame_budget=4500`, `idle_frames=3`, `max_consecutive_losses=7`, `max_tokens=16384`, `temperature=0.5`, `top_p=0.95`, `api_budget=0` (uncapped; use `run_token_budget` only as emergency ceiling), **and** a fixed turn-window truncation rule (`MAX_HISTORY_TURNS = 40` user/assistant pairs instead of `context_usage_fraction=0.3`) so all 4 cells retain the **exact same observation history**.

| Cell | Thinking (`A`) | History (`B`) | Implementation (`upstream/agents/lrm/`) |
|---|---|---|---|
| **C11 (`T+ / H+`)** | ON (`effort="medium"`) | Included | Baseline `copied-reasoning`, patched to fixed `MAX_HISTORY_TURNS=40` and unified prompt. |
| **C10 (`T+ / H-`)** | ON (`effort="medium"`) | Excluded | Set `rationale_mode="copied-reasoning"` for `effort="medium"` + retry echo, **patch `commit_assistant()`** (`harness.py:313`) to append `json.dumps({"action": parsed["action"]})` to `_conversation` while still logging `parsed["_resolved_rationale"]` in step metadata. |
| **C00 (`T- / H-`)** | OFF (`effort="none"`) | Excluded | Baseline `action-only` with unified prompt, `MAX_HISTORY_TURNS=40`, and **assert `reasoning_tokens == 0`** in `openrouter.py` (abort/re-route if violated). |
| **C01a (`T- / H+_teacher`)** | OFF (`effort="none"`) | Included (semantic) | **Decoupled on-policy teacher imputation:** `T-` model chooses `action_t` from `(obs_t, history)` with `effort="none"`. Then an auxiliary `T+` teacher call (`ReplayAgent` pattern: `obs_t + "\n\nYour action: " + action_t`) generates a state-grounded rationale for `(obs_t, action_t)` and inserts `{"rationale": teacher_cot, "action": action_t}` into the student's `_conversation`. Static yoking from a separate `T+/H+` run becomes state-inconsistent as soon as trajectories diverge (~step 1–4); on-policy teacher imputation avoids state drift while giving the student `T-` model **zero** test-time thinking compute. |
| **C01b (`T- / H+_filler`)** | OFF (`effort="none"`) | Included (compute control) | Optional 5th control cell: `T-` model chooses `action_t`, and `commit_assistant()` inserts `{"rationale": <neutral matched-length filler matching C11's per-step token distribution>, "action": action_t}`. Separates KV-cache/context-length computation effects from semantic reasoning content. |

### 2.2 Backend Feasibility by Model Family

`config.py:272` restricts `GameplayAgent` to `llm.backend in {"openrouter", "mock"}` (`VLLMWrapper` in `backends/adapters/vllm.py` and DeepSeek local kernels in `backends/deepseek_{v32,v4}/` are not wired into `GameplayAgent`).

- **Qwen3.5 family (`9B, 27B, 35B-A3B, 122B-A10B, 397B-A17B` via OpenRouter):** **All 4 cells FEASIBLE.** OpenRouter lists `'reasoning'` in `supported_parameters` (`2026-12-06` API check) and our replay audit confirms `0/57,411` nonzero reasoning steps in `action-only` (`effort="none"` strictly respected). *Caveat:* `9B` saturates `max_tokens=16384` in `T+` unless `reasoning.max_tokens` or a concise-thinking cap is enforced (or exclude `9B` in favor of `35B-A3B` / `27B`).
- **DeepSeek V3.2 (`deepseek/deepseek-v3.2` via OpenRouter):** **All 4 cells FEASIBLE.** Replay audit confirms `0/12,039` nonzero reasoning steps in `action-only` and `12,008/12,008` in `copied-reasoning`, with zero crashes.
- **DeepSeek V4 (`deepseek/deepseek-v4-flash`, `deepseek/deepseek-v4-pro` via OpenRouter):** **C00 (`T-/H-`) and C01 (`T-/H+`) NOT RELIABLY FEASIBLE via OpenRouter.** Empirical replay audit shows OpenRouter ignored `effort="none"` on **18.8%** (`V4-Flash`) and **26.2%** (`V4-Pro`) of `action-only` steps (`432` and `988` mean reasoning tok/step). Achieving true `T-` for V4 requires either testing OpenRouter `reasoning: {"enabled": False}` / explicit provider pinning, or wiring `backends/deepseek_v4/` (with `<｜Assistant｜></think>` prefill as in `deepseek_v32.py:33`) into a local B200 vLLM/SGLang backend. V4-Pro also suffers frequent saturation crashes (`11/12` incomplete in `copied-reasoning`).

### 2.3 Statistical Power & OpenRouter Cost Estimates

From the 12 game-cohorts in `ablation_metrics.csv`, the paired SD of `(copied-reasoning − action-only)` solve rate across games is `0.15–0.36` (median **0.26**). A two-sided paired test ($\alpha=0.05$, 80% power) requires:
- **$N = 26$ runs/cell** (e.g., **12 game-cohorts × 2 seeds = 24 runs/cell** gives ~77% power for $\Delta = 15\text{ pp}$ and >95% power for $\Delta = 20\text{ pp}$ at `sd=0.26`).
- **$N = 56$ runs/cell** (12 game-cohorts × 5 seeds = 60 runs/cell) for $\Delta = 10\text{ pp}$.
The paper's single-seed design ($N=12$) has only ~23% power for $\Delta=10\text{ pp}$ and ~45% power for $\Delta=15\text{ pp}$.

Using replay mean token usage (`ablation_metrics.csv`, scaled to 1,000 steps/run) and OpenRouter `/api/v1/models` base pricing fetched **2026-12-06** (`factorial_cost_estimates.csv`; note actual April 2026 OpenRouter billing was `0.79×–1.57×` base due to provider routing):

| Model | OpenRouter Base Price (In / Out per 1M, 2026-12-06) | Per-Run Est. (`C00` / `C10` / `C11` / `C01b_filler` / `C01a_teacher`) | Full 2×2 (24 runs/cell, `C01b` filler) | Full 2×2 (24 runs/cell, `C01a` teacher) | Pilot (1 model, 3 games × 2 seeds = 6 runs/cell, `C01a` teacher) |
|---|---|---|---|---|---|
| **DeepSeek-V3.2** *(recommended)* | $0.28 / $0.42 | $4.97 / $5.20 / $7.80 / $7.57 / $15.37 | **$613** | **$800** | **$200** (*~$65* with `K=40` window) |
| **Qwen3.5-35B-A3B** | $0.14 / $1.00 | $5.74 / $6.18 / $6.38 / $5.94 / $12.32 | **$582** | **$735** | **$184** |
| **Qwen3.5-27B** | $0.26 / $2.60 | $10.82 / $13.98 / $15.24 / $12.08 / $27.32 | **$1,251** | **$1,617** | **$404** |
| **Qwen3.5-122B-A10B** | $0.26 / $2.08 | $10.73 / $12.39 / $13.74 / $12.09 / $25.83 | **$1,175** | **$1,505** | **$376** |
| **Qwen3.5-397B-A17B** | $0.50 / $3.60 | $20.96 / $22.43 / $23.39 / $21.91 / $45.29 | **$2,128** | **$2,690** | **$672** |
| **DeepSeek-V4-Flash** *(T- unverified)* | $0.09 / $0.18 | $5.34 / $5.39 / $14.74 / $14.69 / $29.43 | *$964* | *$1,317* | *$329* |

**Recommended Cheap Pilot:** `deepseek/deepseek-v3.2` on **3 games** spanning mechanics (`bait_vgfmri4`, `zelda_vgfmri4`, `lemmings_vgfmri4`) × **2 seeds** (0, 1) across all 4 cells (`C00, C10, C11, C01a_teacher` + optional `C01b_filler`), with `MAX_HISTORY_TURNS=40`: **24 runs** (30 with filler), **~190M input + ~12M output tokens** (with `K=40`), **~$65–$90 USD** (or **$200** without window cap; **$100** for 1 seed).

---

## Part 3 — Paper-Wide Claim Audit (Part VII)

Below is the audit of substantive claims across Abstract, Introduction, §2–§5, Figures/Captions, and Appendices A–D, excluding items owned by `numerics`, `behavior-stats`, and `neural-ez` (cross-referenced where relevant).

### 3.1 Claim Matrix

| ID | Claim | Source location | Original | Reproduced / Observed | Status | Confidence | Evidence file |
|---|---|---|---|---|---|---|---|
| **P1** | `action-only` vs `copied-reasoning` differs *only* in assistant schema & disables reasoning | §2.4 (p. 4), §C.4 (p. 29) | "differ only in what appears in the assistant message... reasoning mode is disabled" | System prompts, truncation windows, budgets/stopping differ; V4-Pro/Flash generated 988/432 mean reasoning tok/step on 26%/19% of `action-only` steps | **FALSIFIED / METHODOLOGICAL LIMITATION** | High | `lrm_runs_summary.csv`, `lrm_metadata_audit.json` |
| **P2** | Removing reasoning traces causes a "dramatic and uniform collapse" across all models & games | §C.4 (p. 29), Fig. S16 | "uniform collapse across all models and games" (13–31% vs 11–65%) | Qwen3.5-9B *increases* (`11.1% → 15.7%`, and `27.8%` in `prompted-rationale`); **12/96** model-game pairs have `AO > CR` (19/96 tied) | **FALSIFIED** | High | `ablation_metrics.csv`, `episodes_rebuilt.csv` |
| **P3** | Grid yields "over 100,000 reasoning traces" | §1 (p. 3) | "> 100,000 reasoning traces" | 193 replays have 162,873 total decisions: **70,023** `copied-reasoning` (`69,345` elaborate + `678` minimal) + 92,850 `action-only` | **REPORTING ERROR** | High | `lrm_condition_comparison.csv`, `validation.json:196` |
| **P4** | Suggestion-level behavioral ablations are in Supplementary Material | §2.4 (p. 4) | "suggestion-level ablations are in the Supplementary Material" | Zero behavioral suggestion-level ablations in Appendix C (60 `minimal` rows in CSV are unplotted; only neural Fig. S25 exists) | **REPORTING ERROR** | High | `paper/2605.08019v1.txt`, `retained-episode-table.csv` |
| **P5** | Figure 5C temporal-shuffle & random-init controls use Qwen3.5-35B-A3B's best layer | Fig. 5 caption (p. 8) | "(computed on Qwen3.5-35B-A3B's best layer)" | Figure 5C axis labels (`Q-9B (L16)`), `plots.py:739` (`PERM_9B_PAIRS`), and `roi.py:110` all use **Qwen3.5-9B** | **REPORTING ERROR** | High | `paper/2605.08019v1.txt:661`, `analysis/neural/plots.py:739` |
| **P6** | Figure 5A anchor LRM is DeepSeek V4-Pro (`DSV4-Pro-1.6T`) | Fig. 3 (p. 5), Fig. 5A (p. 8) | Fig. 5A legend shows `DSV4-Pro-1.6T` & `Q-35B` | `analysis/neural/plots.py:83` (`BASELINES_ORDER`) uses `dsv32` (`DeepSeek-V3.2`), not `dsv4_pro` | **REPORTING ERROR** *(script-vs-figure mismatch)* | High | `analysis/neural/plots.py:83` |
| **P7** | Main text §4.2 states Fig. S25 compares `minimal vs. elaborate` | §4.2 (p. 9), Fig. S25 (p. 39) | "Comparing minimal vs. elaborate suggestion levels (Figure S25)" | Fig. S25 plots `unablated` (elaborate), `min prompt`, AND `oracle prompt` | **REPORTING ERROR** *(omits oracle)* | High | `paper/2605.08019v1.txt:701,3915` |
| **P8** | Qwen-35B outperforms DeepSeek models & V3.2/V4-Flash underperform V4-Pro on encoding (discussed in main text) | §4.1 (p. 9), Fig. S20 (p. 37) | "we discuss possible reasons in the main text"; compares all 7 LRMs directly | Main text gives no mechanism for V3.2/V4-Flash < V4-Pro; **all Qwen used `variant="all"` while all DeepSeek used `variant="compressed"` (~72% fewer turns)** | **METHODOLOGICAL LIMITATION** + **REPORTING ERROR** | High | `reproduction-limits.md:22-30`, `config.py:137` |
| **P9** | Behavioral & neural analyses restrict to 4 games (`BAIT, CHASE, HELPER, LEMMINGS`) | §B.1 (p. 14) | "restrict attention to the four games — BAIT, CHASE, HELPER, LEMMINGS" | §3, Table S0a, and `plots.py` use all **12 game-cohorts (7 games)**; B.1 also mixes 21-subject `vgfmri4` with 32-subject behavior | **REPORTING ERROR** | High | `paper/2605.08019v1.txt:938`, `analysis/behavioral/plots.py` |
| **P10** | Figure S10–S11 endpoint annotations show Avg Level Reached | Fig. S10–S11 (p. 23) | Axis 0–8, endpoint labels `71.6..411.1` / `66.7..558.3` | `FinalScoreAnnotator` (`plots.py:224`) multiplies `y` by `100` (from KM `%` code), inflating levels by 100× | **REPORTING ERROR** | High | `analysis/behavioral/plots.py:224` |
| **P11** | Discovery EMD is computed between KDEs | Fig. 3 caption (p. 5), §3.1 (p. 6) | "EMD between each agent's KDE and the human KDE" | `_emd_inset` (`plots.py:1255`) computes W1 on raw empirical `np.log1p` samples, not KDEs | **REPORTING ERROR** | High | `analysis/behavioral/plots.py:1255` |
| **P12** | LRMs "establish compelling computational accounts of human learning and decision making" & "predict brain activity an order of magnitude better... across cortical and subcortical regions" | Abstract (p. 1), §4.1 (p. 8), §5 (p. 9) | "order of magnitude better... across cortical and subcortical regions"; "compelling computational accounts" | Gap is ~6–15× in visual cortex (`r≈0.07–0.10`), only ~3–5× in frontal/striatal (`r≈0.015–0.03`); §4.2 shows alignment reflects short-horizon state representation unaffected by prompts/long context, not active learning/planning; trained-vs-random-init only tested on Qwen 9B/27B/35B, context truncation only on Qwen-27B | **METHODOLOGICAL LIMITATION** *(overclaim)* | High | `paper/2605.08019v1.txt:544-749`, `Fig. 5`, `S25-S27` |
| **P13** | Code & data release exactly reproduce paper v1 (`8 May 2026`) | §1 (p. 3), `README.md`, `reproduction-limits.md` | Release contains code & features alongside arXiv v1 preprint | Upstream code was restored **2026-09-27** (~4.5 mo post-v1), `README.md` cites "Accepted at NeurIPS 2026", 630 raw ablation/random-init tensors omitted, 2 encoding cells missing, DDQN/EZ checkpoints/layers unattributed, and `retained-episode-table.csv` has V4-Flash 2× defect & 83 `prompted-rationale` rows absent from replays | **REPORTING ERROR / NOT REPRODUCIBLE** *(partial)* | High | `upstream` git log, `reproduction-limits.md`, `validation.json` |
| **P14** | Cross-refs to other audit subagents | §3.1–3.3, §C.6–C.8, §B.3–B.4 | V4-Flash EMD 0.65, Table S0a/b, 45–88 exec median, 1303/1728, DDQN 12 games, EZ 3 warmup, neural EZ/DDQN | Owned by **`numerics`** (S0a/S0b, solve denominators, V4-Flash 2× bug), **`behavior-stats`** (survival, execution medians, budgets, 0-keypress human episodes), **`neural-ez`** (EZ 13-level/RGB config, 11/15 hook mapping, 2 missing cells, `master_encoding_data.csv` & 630 omitted raw tensors) | *Cross-referenced* | — | `space/README.md`, `reproduction-limits.md` |

### 3.2 Key Unverified / NOT TESTED Items
- **Clean 2×2 behavioral factorial (`C00, C10, C11, C01`):** Cannot be run without paid OpenRouter API calls (`~$65–$200` for DeepSeek-V3.2 pilot; `~$613–$800` full 24-run V3.2 sweep) or local B200 inference for DeepSeek V4 (`T-` control).
- **Encoding `variant="all"` vs `"compressed"` impact on DeepSeek vs. Qwen:** Requires downloading `neural/` + `results/neural/master_encoding_data.csv` (354 MB; deferred to `neural-ez` / future run) or re-extracting DeepSeek with `action_compression=false` on 8× B200 GPUs.
- **Historical paper-era code (`2026-04-20`–`2026-05-08`):** Not present in `botcs/reason-to-play-src` (restored `2026-09-27`), so pre-release provenance of `retained-episode-table.csv` and `master_encoding_data.csv` cannot be verified directly from code.
