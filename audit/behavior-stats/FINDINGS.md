# Audit Report — Behavioral Conclusions: Budgets, Survivorship, & Statistical Robustness (Investigations 4, 5, 6)

> **Round-2 corrections (2026-12-08), read before using the numbers below.** (1) The Holm counts from the `inv6` joint bootstrap are superseded: it drew humans independently within each game-cohort (not preserving participants) and used uncorrected sign tails. Under the participant-preserving crossed bootstrap (B = 10,000; `../reruns/stats/`) 16/16 paper-metric differences vs DDQN/EZ are significant after Holm at 0.05 (largest Holm p 0.0016, so "p < 0.001" was below the resolution of B = 2,000); capped EMD H = 1125 is Holm-significant for 5/8 vs DDQN (not 6/8), 2/8 vs EZ and 0/8 vs EMPA (EMPA is closer than 6/8 LRMs by point estimate; 2/8 LRMs closer). (2) "Leave-one-participant-out changes nothing" is false: the paper-metric 8-LRM order holds in 31/32 drops (sub-01 swaps V4-Flash and Qwen-9B), LRM-vs-reference conclusions in 32/32, and on capped EMD dropping sub-02 moves EMPA ahead of Qwen-27B; leave-one-game-cohort-out keeps the 8-LRM order in only 2/12. (3) `EMD_KM_imp_4500` had a floating-point round-off bug: V4-Pro is 0.365, not 0.328, and EMPA beats 8/8 LRMs on that metric (not 7/8). (4) Kendall τ = −0.64 is the clock change alone; failure-aware native-clock τ lies between −0.29 and 0. (5) The `0/28` LRM–LRM figure was not recomputed under the new scheme. Evidence: `../reruns/stats/NOTES.md`.


> **Note:** For authoritative final status classifications, see [`../AUDIT_REPORT.md`](../AUDIT_REPORT.md). Paths below correspond to `space/` layout (`data/`, `out/`, `audit/`).

**Scope:** Investigations 4–6 of arXiv:2605.08019v1 (*"Reason to Play"*, 8 May 2026) using released gameplay traces (`csbotos/reason-to-play@0c674c3`), upstream code (`botcs/reason-to-play-src@d94b686`), and the trace-rebuilt episode table (`out/episodes_rebuilt_ez_warmup.csv`). No GPU training or paid API calls were performed. Classifications follow `audit/AUDIT_REPORT.md`.

---

## Executive Summary & Claim Matrix

| ID | Claim | Source location | Original | Reproduced | Status | Confidence | Evidence file |
|---|---|---|---|---|---|---|---|
| **B-C1** | Every LRM's discovery efficiency is closer to humans than deep-RL baselines (DDQN, EZ) under paper rules | §3.1 p.6, Fig 3 | LRMs 0.28–0.65 vs DDQN 3.07, EZ 3.22 | PC: LRMs 0.302–0.413 vs DDQN 3.390, EZ 3.245 (all $p_{\text{Holm}}<0.001$); **fails for Qwen-9B under failure-aware `EMD_cens_1125`** (0.982 [0.71,1.27] vs EZ 0.963 [0.59,1.32], $p_{\text{boot}}=0.903$) | **METHODOLOGICAL LIMITATION** | High | `out/inv5_metrics_summary.csv`, `out/inv6_pairwise_holm.csv` |
| **B-C2** | Most LRMs (7/8) beat EMPA on discovery EMD; only V4-Flash is worse | §3.1 p.6, Fig 3 | EMPA 0.49; V4-Pro 0.28; V4-Flash 0.65 | **PC point estimates:** 8/8 LRMs < EMPA (0.508), V4-Flash=0.331 (0.65 was CSV bug). **Statistically:** 0/8 exclude 0 vs EMPA under 18-instance or joint bootstrap ($p_{\text{Holm}}=1.0$). **Failure-aware (`EMD_cens_1125`):** only 2/8 beat EMPA (0.242); **EMPA beats 6/8 LRMs** | **FALSIFIED** | High | `out/inv5_metrics_summary.csv`, `out/inv6_pairwise_holm.csv` |
| **B-C3** | DeepSeek V4-Pro is the most human-like individual model (jointly best on discovery EMD and capability progression) | §3.1 p.6, Fig 3 caption p.5 | V4-Pro EMD=0.28, best capability curve | PC EMD=0.302 (#1/8, bootstrap rank CI [1,7]); drops to **#8/8** in matched engine frames (`0.339`, $\tau=-0.643$), **#7/8** uncensored (`0.333`), **#7/8** on vgfmri4 (`0.241`), and #2/8 on `Cap_L1_1600` (behind Qwen-122B 0.152) | **FALSIFIED** (fragile metric/clock artifact) | High | `out/inv4_budget_sensitivity.csv`, `out/inv5_bootstrap_ranks.csv`, `out/inv6_aggregations.csv` |
| **B-C4** | "All evaluation protocols held constant" across LRMs; LRM vs baseline step comparisons are apples-to-apples | §2.3–2.4 pp.3–4, App B.3–B.4 | Global 4500-frame budget; 32,818 DDQN / 12-lvl EZ | LRMs varied `max_tokens` (4096–65536), `api_budget` ($45–$360), resumes (11/12 V4-Flash), crashes (12/12 Qwen-9B, 11/12 V4-Pro `running`). Clocks differ across paradigms (Human keypress frames vs LRM decisions vs DDQN/EZ/EMPA env frames) | **FALSIFIED** (protocol/clock heterogeneity) | High | `out/inv4_lrm_run_metadata.csv`, `out/inv4_lrm_exact_copied-reasoning.csv` |
| **B-C5** | Action-only disables model reasoning mode; solve rates drop to 13%–31% | §2.4 p.4, App C.4 p.29 | 13%–31% across 8 models | 6/8 models had 0 reasoning tokens (13.0–18.5%), **but V4-Pro (11.43M reas. tokens, 30.6%) & V4-Flash (5.12M, 24.1%) did NOT disable reasoning**; Qwen-9B used a 2700-frame budget (15.7% > CR 11.1%) | **REPORTING ERROR** / **METHODOLOGICAL LIMITATION** | High | `out/inv4_lrm_exact_action-only.csv`, `out/inv4_action_only_audit.csv` |
| **B-C6** | DDQN advances on per-level mastery or 100k updates; runs span all 12 game-cohorts | §3 p.5, App B.3 p.17 | 12 game-cohorts; mastery or 100k updates | Code (`player.py:300`) advances **only** at 100k steps (no mastery rule); data contain **vgfmri4 only** (6 games, 88 Hyperband runs, 45.4M steps) | **REPORTING ERROR** | High | `upstream/agents/ddqn/player.py`, `data/behavior/ddqn/episode-history.json` |
| **B-C7** | Attention restricted to 4 games (BAIT, CHASE, HELPER, LEMMINGS) | App B.1 p.14 | "we restrict attention to the four games" | Code (`plots.py`) pools all 12 game-cohorts (7 games); restricting to B.1's 4 games changes best LRM to Qwen-122B (0.337) and drops V4-Pro to #2/8 | **REPORTING ERROR** | High | `out/inv6_aggregations.csv` |
| **B-C8** | Kaplan-Meier curves (Figs S4–S5) estimate survival with standard right-censoring | App C.1 pp.20–21 | Standard KM [42] | `plots.py:589` `fix_censoring()` forces all censored times $\ge \max(\text{event})+1$, reducing KM to an empirical sub-distribution CDF $P(\text{win}\le t)$ with failed/unreached set to $T=\infty$ | **REPORTING ERROR** | High | `upstream/analysis/behavioral/plots.py`, `out/inv5_metrics_summary.csv` |
| **B-C9** | Behavioral differences & capability SEMs are statistically robust | §3.1–3.3, Fig 3, Figs S10–S11 | 0 CIs/p-values in §3; trajectory-level SEM | Naive i.i.d. CIs underestimate cluster CIs by **1.40–2.53×**; DDQN trajectory SEM is **4.07×** too small vs game-cluster SEM; **0/28** LRM-vs-LRM pairs differ ($p_{\text{Holm}}$) | **METHODOLOGICAL LIMITATION** | High | `out/inv6_pseudoreplication_cis.csv`, `out/inv6_capability_sem.csv`, `out/inv6_lrm_pairwise_28.csv` |

---

## 1. Investigation 4: Budgets, Protocol Fairness & Efficiency Metrics

### 1.1 Exact Protocol Comparison (Paper vs Code vs Raw Traces)

| Dimension | Human | LRM (copied-reasoning / elaborate) | EMPA (EMPA1) | EfficientZeroV2 | DDQN |
|---|---|---|---|---|---|
| **Coverage (data)** | 32 subjects × 6 games = 192 files (1,713 L0–8 rows; sub-09/11 miss 5 upper lvls) | 8 models × 12 game-cohorts × 1 seed (`seed=0`) = 96 runs | 12 game-cohorts: 18 instances (1/game v3 `trial8`; 2/game v4 `trial15,16`), 162 rows | 12 game-cohorts × 1 run (`run0`); `avoidGeorge_v4` has **0 eval levels**; 3 v3 games lack L0 | **vgfmri4 only** (6 games, 88 Hyperband sweep runs; 8–18 runs/game) |
| **Advancement rule** | Fixed schedule: 60s/level unconditionally (blocked censoring retroactive in analysis) | Blocked curricula: 2 consecutive wins to advance (reset on death in agent; on any non-win in `plots.py`) | Level JSONs L0–8 with `fmri_timeout` ≤ 1,200 steps/level | Sequential warmup (L9–12, interleaved) + eval L0–8; 1–4 warmup IDs/game | `player.py:300`: fixed `100,000` steps/level (no mastery advance in code; early stops from Hyperband) |
| **Budget / Stopping** | ~60s wall-clock per level (~1,200 frames at 20 Hz; practice `run_id=0` dropped) | 4,500 engine frames (=1,125 decisions); abort after `max_consecutive_losses=7`; `api_budget` **$45/$180/$360**; `max_tokens` **4k–65k**; `run_token_budget=5M`; context truncation (`0.3`) | `fmri_timeout` max **1,200** frames/level (20 Hz × 60s) | 7.7k–730k warmup steps + 111k–906k eval steps/game; **7.36M total steps** | 100k steps/lvl × 9 lvls = 900k max/run; timeout 2,000/ep; **45.36M total steps** (170,546 eps) |
| **Step unit (code)** | `non_idle_keypress_frame` (median **4.88** frames/step; held key counts per frame; 281 0-keypress eps) | `llm_decision` = **4** engine frames (`1 + idle_frames=3`; `wait` counts as step) | `steps` = 20 Hz engine frames (max `fmri_timeout`=1,200) | `episode_len` = 1 VGDL env step/frame | `steps` = 1 VGDL env step/frame (no idle frames) |
| **Information access** | Color-anonymized visual grid; score; 5 actions; bonus incentive | Text coords (`ObservationFormatter`), colors, inventory, score+delta, **strategy hints & flow rules** (`elaborate` prompt), full dialog + prior CoT | Hand-coded **ground-truth VGDL rule ontology** + forward simulator | Per-sprite binary grid / RGB pixels (84×84), 6 actions, raw reward | Per-sprite binary `(C×H×W)` stacked (4/8) + data aug (`random` rot/flip), 6 actions, unclipped reward |

### 1.2 LRM Trace Metadata Audit (193 Replays)
Streaming all 193 `.generative.replay.json.gz` files (<186 MB peak RSS) shows severe protocol asymmetry and incomplete runs within the headline `copied-reasoning/elaborate` set (96 runs):
- **Crash / premature termination (`outcome="running"`):** **12/12 Qwen3.5-9B runs** (7 `consecutive_saturated_retries_exceeded`, 1 `parse_retry_budget_exhausted`, 4 `infer-vgdl` runs with `max_tokens=4096` & no `api_budget`), **11/12 DeepSeek V4-Pro runs** (2 `api_budget_exhausted` at $180, 2 `consecutive_saturated_retries_exceeded`, 7 stalled/aborted mid-run; only 4,869 total steps vs 13,500 budget), **6/12 Qwen-35B**, **4/12 Qwen-27B**, **3/12 Qwen-122B**, **1/12 V4-Flash**. Only V3.2 and Qwen-397B had 0 `running` runs.
- **Unequal compute, tokens, & wall-clock:** Across 12 runs per model, total cost ranged from **$11.12** (Qwen-9B, 1.96k steps) and **$72.40** (Qwen-35B) to **$207.03** (V4-Flash, 1.89B input tokens, **121.1h** active API time) and **$1,174.09** (V4-Pro, 836M input tokens, **60.5h** active API time). Per-level discovery median wall-clock was **194s–2,772s** (3.2–46.2 min) vs Humans **14.2s**.
- **Action-only hidden-reasoning leak (§C.4):** In `action-only/elaborate`, 6/8 models had `0.00M` reasoning tokens and scored 13.0%–18.5% solved/108. However, **DeepSeek V4-Pro generated 11.43M hidden reasoning tokens ($398.54, 30.6% solve rate)** and **V4-Flash generated 5.12M hidden reasoning tokens ($63.06, 24.1% solve rate)**. Thus the upper end of the paper's "13%–31% action-only" range comes from runs where reasoning was *not* disabled.

### 1.3 Budget Sensitivity of Discovery Efficiency (LRM Ranks Invert Under Matched Engine Frames)
Human discovery medians (PC, $n=711$): `52.0` keypress frames, `272.0` engine frames (`68.0` 4-frame equiv), `21.0` keydown onsets, `1.0` episode (mean `1.21`), `14.21s` wall-clock.

| Agent | PC Native | Engine Frames | 4-Frame Equiv | Keydown vs Non-Wait | Episodes to Win | Real Wall-Clock (s) | Cum. Run Steps | Med. Out Tokens / $ |
|---|---|---|---|---|---|---|---|---|
| **DDQN** | 3.390 (11) | 1.557 (10) | 1.552 (10) | — | 0.753 (10) | — | 2.862 (10) | — |
| **EZ (+warm)** | 3.245 (10) | 1.798 (11) | 1.789 (11) | — | 1.111 (11) | — | 5.688 (11) | — |
| **EMPA** | 0.508 (9) | 1.327 (9) | 1.288 (9) | — | **0.014 (1)** | — | 0.841 (9) | — |
| **V4-Pro** | **0.302 (1)** | 0.339 (8) | 0.325 (8) | **0.992 (1)** | **0.025 (2)** | 4.762 (7) | 0.268 (2) | 39.0k / **$4.96** |
| **Qwen-9B** | 0.308 (2) | 0.299 (7) | 0.288 (7) | 1.054 (2) | 0.078 (8) | 3.284 (5) | 0.623 (6) | **89.0k** / $0.22 |
| **V4-Flash** | 0.331 (3) | 0.157 (3) | 0.144 (3) | 1.174 (4) | 0.044 (5) | 5.089 (8) | 0.537 (4) | 16.6k / $0.45 |
| **Qwen-122B** | 0.340 (4) | 0.238 (6) | 0.224 (6) | 1.213 (5) | 0.034 (4) | 3.058 (2) | **0.214 (1)** | 29.6k / $0.77 |
| **V3.2** | 0.371 (5) | 0.162 (4) | 0.151 (4) | 1.216 (8) | 0.079 (9) | 3.275 (4) | 0.679 (7) | 33.5k / $0.44 |
| **Qwen-397B** | 0.378 (6) | 0.101 (2) | 0.092 (2) | 1.191 (5) | 0.058 (6) | 3.192 (3) | 0.583 (5) | 25.8k / $1.23 |
| **Qwen-35B** | 0.398 (7) | 0.176 (5) | 0.171 (5) | 1.213 (5) | 0.028 (3) | **2.735 (1)** | 0.312 (3) | 11.2k / $0.32 |
| **Qwen-27B** | 0.413 (8) | **0.098 (1)** | **0.090 (1)** | 1.164 (3) | 0.069 (7) | 3.112 (6) | 0.733 (8) | 43.9k / $0.72 |

- **Key result:** Under matched **VGDL engine frames** (or 4-frame equivalents), the 8-LRM ranking **significantly inverts** vs `PC_native` (**Kendall $\tau = -0.643, p=0.031$**): V4-Pro drops from **#1 to #8**, while Qwen-27B rises from **#8 to #1** (`0.098`). Under **episodes to first win** (clock-agnostic), **EMPA (`0.014`) beats all 8 LRMs** (`0.025–0.079`). Under **real wall-clock seconds**, LRMs are 2.74–5.09 log-units slower than humans.
- **Fairness judgment:** Comparing orders-of-magnitude sample efficiency (LRMs ~10² steps vs DDQN/EZ 10⁵–10⁶ steps) is justified as a qualitative paradigm contrast (pre-trained in-context vs from-scratch RL), though confounded by DDQN/EZ lacking mastery early-stopping and EZ's 730k-step warmup. However, **fine-grained claims about EMPA vs LRMs and LRM-vs-LRM rankings are NOT justified**: they depend on mismatched step clocks (`keypress_frames` vs `decisions` vs `20 Hz frames`) and unequal API/token budgets.

---

## 2. Investigation 5: Survivorship Bias, Censoring & Failure-Aware Evaluation

### 2.1 Why `EMD_PC` and `plots.py` KM Behave As They Do
1. **`EMD_PC` ignores 88.9% of Qwen-9B and 59.3% of V4-Pro slots:** `EMD_PC` pools only `observed == 1` rows (blocked-censored wins). On Qwen3.5-9B (`12/108 = 11.1%` solved), `EMD_PC = 0.308 [0.19, 0.70]` ranks **#2 of 11** because the 12 easy levels it solved happened to take ~53.5 steps, while all 96 failed/censored levels are discarded.
2. **`plots.py:589` `fix_censoring` converts KM to a sub-distribution CDF:** Setting `times[observed == 0] = max_event + 1` removes all censoring before `max_event`, making `km_cdf` equal $F_{\text{sub}}(t) = P(\text{uncensored win} \le t)$ (failures treated as $T=\infty$). Under standard right-censoring at actual level/run times (`P_trueKM_le_1125`), Qwen-9B appears inflated (`0.217` vs `0.111`) due to informative censoring from early 7-death/saturation crashes.
3. **Failure-aware metrics (`EMD_cens_H` = $\int_0^{\ln(1+H)} |F_{\text{sub},H}-F_{\text{sub},A}|\,du$):** Capping unsolved/censored slots at budget $H \in \{300, 1125, 4500\}$, computing KM-imputed EMD (`EMD_KM_imp_4500`), RMST difference (`abs_RMST_log1p_diff_1125`), fixed-budget win probability (`P_win_le_1125`), and 1600-step capability distance (`Cap_L1_1600`) all penalize failure-to-solve alongside speed.

### 2.2 Cross-Metric Ranking Table (with 95% Cluster Bootstrap CIs, $B=2000$)

*(Clusters: 32 Human subjects, 88 DDQN runs, 18 EMPA `(game,cohort,trial)` instances, 12/11 LRM/EZ game-cohorts. Ranks 1 = best / closest to human.)*

| Agent | `EMD_PC` [95% CI] (Rk) | `EMD_noCens` (Rk) | `EMD_cens_1125` [95% CI] (Rk) | `EMD_KM_imp_4500` (Rk) | `P(win<=1125)` [95% CI] (Rk) | `abs_RMST_diff_1125` (Rk) | `Cap_L1_1600` [95% CI] (Rk) |
|---|---|---|---|---|---|---|---|
| **Human** | — ($n=711$) | — ($n=1303$) | — | — | `0.411` | — (`RMST=5.708`) | — (`end=3.05`) |
| **DeepSeek V4-Pro** | **0.302** [0.13,0.64] (**1**) | 0.333 (7) | **0.128** [0.09,0.76] (**1**) | **0.328** (**1**) | 0.407 [0.26,0.59] (6) | 0.069 (3) | 0.157 [0.11,1.49] (2) |
| **Qwen3.5-27B** | 0.413 [0.18,0.79] (8) | 0.231 (4) | 0.236 [0.12,0.72] (2) | 0.591 (5) | 0.472 [0.30,0.65] (5) | **0.000** (**1**) | 0.692 [0.33,1.51] (5) |
| **EMPA** | 0.508 [0.22,0.95] (9) | 0.516 (9) | 0.242 [0.13,0.77] (3) | 0.351 (2) | 0.506 [0.35,0.68] (4) | 0.046 (2) | 0.605 [0.42,1.35] (4) |
| **Qwen3.5-122B** | 0.340 [0.15,0.81] (4) | 0.229 (3) | 0.311 [0.09,0.68] (4) | 0.376 (4) | 0.352 [0.26,0.45] (8) | 0.311 (5) | **0.152** [0.08,0.84] (**1**) |
| **Qwen3.5-35B** | 0.398 [0.19,0.77] (7) | 0.280 (6) | 0.314 [0.12,0.66] (5) | 0.365 (3) | 0.352 [0.27,0.45] (7) | 0.314 (6) | 0.196 [0.11,0.84] (3) |
| **Qwen3.5-397B** | 0.378 [0.16,0.76] (6) | **0.182** (**1**) | 0.418 [0.16,0.89] (6) | 0.597 (6) | 0.546 [0.41,0.70] (3) | 0.226 (4) | 1.037 [0.34,1.98] (6) |
| **DeepSeek V4-Flash** | 0.331 [0.14,0.78] (3) | 0.214 (2) | 0.534 [0.20,1.05] (7) | 0.841 (7) | 0.593 [0.45,0.73] (2) | 0.385 (7) | 1.390 [0.55,2.38] (7) |
| **DeepSeek-V3.2** | 0.371 [0.17,0.78] (5) | 0.262 (5) | 0.679 [0.28,1.21] (8) | 1.021 (8) | **0.648** [0.51,0.80] (**1**) | 0.518 (8) | 1.576 [0.67,2.59] (8) |
| **EfficientZero (+warm)** | 3.245 [2.24,4.77] (10) | 2.917 (10) | 0.963 [0.59,1.32] (9) | 1.276 (9) | 0.185 [0.04,0.36] (9) | 0.963 (9) | 2.591 [2.31,2.93] (11) |
| **Qwen3.5-9B** | 0.308 [0.19,0.70] (2) | 0.356 (8) | 0.982 [0.71,1.27] (10) | 1.291 (10) | 0.111 [0.06,0.18] (11) | 0.982 (10) | 2.020 [1.50,2.54] (9) |
| **DDQN** | 3.390 [3.02,3.81] (11) | 3.788 (11) | 1.168 [0.99,1.41] (11) | 1.532 (11) | 0.114 [0.09,0.14] (10) | 1.168 (11) | 2.152 [1.85,2.51] (10) |

### 2.3 Rank Instability & Explicit Answers to the Two Survival Questions
- **Rank instability:** Across the 8 LRMs, Kendall's $\tau$ between `EMD_PC` and every failure-aware metric is **negative** ($\tau = -0.214$ for `EMD_cens_300/1125/4500`, $-0.143$ for `EMD_KM_imp_4500` & `Cap_L1_1600`, $-0.286$ for `abs_RMST_log1p_diff_1125`; across all 11 agents, $\tau = +0.055$ to $+0.200$). Even within `EMD_PC`, bootstrap 95% rank intervals span `[1,7]` to `[2,9]` of 11 agents (`p_top1` max `0.342`).
- **Q1: Does "LRMs more human-like than deep RL" survive failure-aware evaluation?**
  **Partially (7/8 models vs EZ; 6–8/8 vs DDQN), NOT universally:** Qwen3.5-9B (`11.1%` solved) collapses from rank #2 (`0.308`) to **#10 of 11** (`EMD_cens_1125 = 0.982 [0.71, 1.27]`), **worse than EfficientZero (+warmup)** (`0.963 [0.59, 1.32]`, `p_better_EZ = 0.478`; and EZ without warmup is `0.853`). Meanwhile, DeepSeek-V3.2 (`0.679`, `p_better_EZ = 0.798`) and V4-Flash (`0.534`) move away from humans in the *superhuman* direction (`64.8%` and `59.3%` vs Human `41.1%`). Only 6/8 LRMs significantly beat DDQN and 2/8 beat EZ under `EMD_cens_1125` with Holm correction.
- **Q2: Does "most LRMs beat EMPA" survive failure-aware evaluation?**
  **NO — FALSIFIED.** Under `EMD_PC`, 8/8 LRMs sit below EMPA (`0.508`), though 0/8 are statistically significant. Under failure-aware evaluation, EMPA (`0.506` PC solve rate, `0.642` raw) sits right near Humans (`0.411`), so **EMPA beats 6/8 LRMs on `EMD_cens_1125` (`0.242`, only V4-Pro `0.128` and Qwen-27B `0.236` beat EMPA), 7/8 LRMs on `EMD_cens_300` & `EMD_KM_imp_4500` & `abs_RMST_diff_1125`, and 5/8 LRMs on `Cap_L1_1600` (`0.605`)**.

---

## 3. Investigation 6: Statistical Robustness, Pseudoreplication & Sensitivity

1. **Inventory of behavioral statistics in the paper:** §3.1–3.3 and Table S0a report **zero confidence intervals, zero p-values, and zero multiple-comparison adjustments**. The only uncertainty bands in behavioral results are `±1 SEM` in capability plots (Figs 3, S10–S11), which treat each `(game, cohort, instance)` trajectory as independent (`n=192` Human trajectories across 32 subjects; `n=88` DDQN runs across 6 games; `n=18` EMPA instances across 12 cohorts).
2. **Pseudoreplication quantification:**
   - **Discovery EMD CIs (`out/inv6_pseudoreplication_cis.csv`):** Resampling individual level observations (`naive i.i.d.`) underestimates 95% CI widths by **1.82–2.53× for LRMs** (e.g., V4-Pro `[0.224, 0.425]` width `0.199` vs cluster `[0.125, 0.630]` width `0.505`), **2.00× for EMPA** (`0.364` vs `0.729` across 18 instances), and **1.40–1.47× for EZ/DDQN**. Note also that `run/scripts/analyze.py` inadvertently clustered EMPA by `instance_id` alone (`3` trial labels instead of `18` `(game, cohort, trial)` instances), giving `[0.304, 0.845]` instead of the proper `[0.212, 0.942]`.
   - **Capability SEM (`out/inv6_capability_sem.csv`):** Trajectory-level SEM underestimates game-cluster SEM by **4.07× for DDQN** (`0.098` vs `0.397` across 6 games) and **1.17× for Humans** (`0.158` vs `0.184`).
3. **Multiple comparisons & joint game-cohort bootstrap (`out/inv6_pairwise_holm.csv`, `inv6_lrm_pairwise_28.csv`):**
   - Resampling the 12 game-cohorts jointly (accounting for shared game difficulty across agents) with Holm-Bonferroni correction across 8 models: on `EMD_PC`, **8/8 LRMs beat DDQN and EZ ($p_{\text{Holm}}<0.001$)**, **0/8 LRMs beat EMPA ($p_{\text{boot}} \in [0.163, 0.394]$, $p_{\text{Holm}}=1.000$)**, and **0/28 LRM-vs-LRM pairs** are statistically distinguishable (even without multiplicity correction, 0/28 CIs exclude 0!).
4. **Leave-One-Out & Single-Observation Influence (`out/inv6_leave_one_*.csv`):**
   - **LOGO (7 games):** `8/8` LRMs < EMPA holds under every single-game drop (`EMPA = 0.385–0.758`), but **V4-Pro loses #1 rank when dropping `chase` (V4-Flash #1), `lemmings` (V4-Flash #1), or `plaqueattack` (Qwen-122B #1)**; dropping `helper` shrinks all EMDs sharply (EMPA `0.385`, V4-Pro `0.201`).
   - **LOPO (32 humans):** Shifting any 1 human subject moves EMDs within `[0.179, 0.313]` (V4-Pro) to `[3.240, 3.404]` (DDQN); rankings unchanged.
   - **LORO / Single-obs:** Dropping 1 observation shifts `EMD_PC` by `0.136` on EZ (`n=33`), `0.067` on Qwen-122B (`n=38`), `0.055` on Qwen-9B (`n=12`); dropping 1 cluster shifts EZ by `0.473` (`chase|vgfmri4`), Qwen-122B by `0.089` (`zelda|vgfmri4`), V4-Flash by `0.076`, V4-Pro by `0.074`.
5. **Alternative aggregations (`out/inv6_aggregations.csv`):**
   - **Per-game-cohort macro (12):** `8/8` < EMPA (`0.957`), V4-Pro #1 (`0.588`). **Per-level macro:** `7/8` < EMPA (`0.560`; Qwen-9B `0.571` > EMPA).
   - **Level-0-only (zero curriculum survivorship bias):** `8/8` < EMPA (`0.794`), V4-Flash #1 (`0.206`), V4-Pro #2 (`0.234`).
   - **B.1 4-game subset:** Qwen-122B #1 (`0.337`), V4-Pro #2 (`0.360`), `8/8` < EMPA (`0.632`).
   - **vgfmri4-only (matching DDQN's games):** **V4-Pro drops to #7/8 (`0.241`)**, V3.2 is #1 (`0.173`), EMPA `0.375`.

---

## 4. NOT TESTED Items & Requirements
1. **Re-running LRMs under harmonized API/token budgets and true thinking-off enforcement on V4-Pro/V4-Flash:** Requires live OpenRouter API calls (`~$1.5k–$2k` based on trace cost totals).
2. **Re-running DDQN/EZ with mastery-based advancement (`consecutive_wins >= 2`) and matched frame-skip/warmup accounting:** Requires GPU compute and `agents/efficientzero/training/` submodule initialization.
3. **EMPA 2.0 (`Table S0a`):** Not present in `csbotos/reason-to-play@0c674c3` (excluded by default in `plots.py`); requires author release of EMPA2 episode summaries.
