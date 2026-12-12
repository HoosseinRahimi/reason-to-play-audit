# Reproduction & Deep Audit of arXiv 2605.08019 ("Reason to Play")

Verdict (assigned): falsified.  

> **Verdict in one line:** the paper's main behavioural ordering (LRMs closer to humans than deep RL) reproduces, but its DeepSeek V4-Flash number (discovery EMD `0.65`) is a released-table discrepancy tied to checkpoint-resumed runs (the released CSV differs from the replays; the exporter mechanism is a hypothesis): rebuilt from the raw gameplay traces it is **`0.33`**. Four further headline claims are unsupported or weaker than stated (table below), and two descriptive statements are falsified ("uniform collapse", "holding the evaluation protocol constant").

Answer on what we ran: **partly verified, partly falsified.** From the released raw gameplay traces, the main ordering (LRMs closer to humans than DDQN/EfficientZero) reproduces (16/16 Holm-corrected comparisons significant at 0.05, largest Holm p 0.0016); the DeepSeek V4-Flash discovery EMD of `0.65` does not (`0.331` rebuilt from the raw traces). Discovery steps in the released CSV are exactly double the replay counts for 33 of 37 pre-resume levels, equal for 3, and at another ratio for 1.\
Is this the paper's own set-up: partly. Same pinned code (`botcs/reason-to-play-src@d94b686`) and pinned released data (`csbotos/reason-to-play@0c674c3`), episodes rebuilt from the raw traces on CPU; the paper's LRM API runs, RL training and full fMRI pipeline were **not** re-run (see "NOT TESTED" in §6).  
What changes the answer: the V4-Flash verdict rests on the raw traces versus the released CSV (matched code, data and metric; comparison in `FALSIFICATION.md`); the V4-Pro rank and the "most LRMs beat EMPA" claim depend on the metric and step-clock choice (rank interval `[1, 7]`, 0/8 Holm-significant).  
Script that shows the problem: `scripts/check_lrm_steps.py`

Secondary finding, verdict for the behavioural ordering (LRMs closer to humans than deep RL on the paper's metric): verified (details in the table below).

Open dataset with the corrected episode tables, summaries and baselines: [Neurips-2026-MLIntern-Repro/reason-to-play-2605.08019-corrected-episodes](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/reason-to-play-2605.08019-corrected-episodes). Agent trace of this study: [Neurips-2026-MLIntern-Repro/repro-2605.08019-reason-to-play-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.08019-reason-to-play-trace).

![Hero figure. Left: V4-Flash discovery steps per level in the released CSV vs. the raw traces; 33 of 37 pre-resume levels have exactly twice the replay discovery steps, 3 match, and 1 has another ratio. Right: discovery EMD to humans, paper/released CSV vs. rebuilt from traces, with 95% CIs; V4-Flash moves from 0.65 to 0.33.](figures/hero_v4flash.png)

*Figure: left, released-CSV vs. raw-trace discovery steps for V4-Flash. Discovery steps in the released CSV are exactly double the replay counts for 33 of 37 pre-resume levels, equal for 3, and at another ratio for 1. By total steps, 32 of 37 are exactly double. Each point is one of 64 solved levels. The legend `n` gives the counts by position relative to the checkpoint-resume level (37 before, 10 at, 11 after, and 6 in the run that never resumed). Right, discovery EMD to humans per agent, paper/released value vs. value rebuilt from traces (lower = more human-like; 95% cluster-bootstrap CIs). Data: [`results/v4_flash_level_comparison.csv`](results/v4_flash_level_comparison.csv), [`results/released/`](results/released/), [`results/rebuilt/`](results/rebuilt/); script: [`scripts/plot_hero.py`](scripts/plot_hero.py).*

### What holds / what doesn't

| Claim | Result | Evidence |
|---|---|---|
| LRMs are closer to humans than DDQN / EfficientZero (behavioural ordering) | **Verified** on the paper's metric: 16/16 differences (8 LRMs × DDQN/EZ) are significant after Holm at 0.05 under a participant-preserving bootstrap (largest Holm p 0.0016 at B = 10,000). With failures counted (capped EMD, H = 1125) all 8 LRMs are closer than DDQN and 7/8 closer than EfficientZero by point estimate (Qwen-9B, which solves 11% of levels, is not); only 5/8 vs DDQN and 2/8 vs EfficientZero are Holm-significant, and the counts depend on metric, cap and clock | [`audit/reruns/stats/out/headline_contrasts_schemeA.csv`](audit/reruns/stats/out/headline_contrasts_schemeA.csv) (crossed-bootstrap Holm tests, B = 10,000), [`results/rebuilt/bootstrap_diff.csv`](results/rebuilt/bootstrap_diff.csv) (point differences; the EMPA rows use the too-narrow 3-cluster EMPA resampling), [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md) |
| DeepSeek V4-Flash is the least human-like LRM (EMD `0.65`) | **Falsified:** from raw traces, discovery EMD is `0.331` (3rd of 8). Discovery steps in the released CSV are exactly double the replay counts for 33 of 37 pre-resume levels, equal for 3, and at another ratio for 1. The CSV also merges attempts at the resume level | [`FALSIFICATION.md`](FALSIFICATION.md), [`scripts/check_lrm_steps.py`](scripts/check_lrm_steps.py), [`figures/v4_flash_released_vs_trace.png`](figures/v4_flash_released_vs_trace.png) |
| DeepSeek V4-Pro is the most human-like LRM | **Not robust:** rank 1 on the paper's metric, but 95% rank interval `[1, 7]`; ranked 8/8 when step clocks are matched; loses #1 if Chase, Lemmings or Plaque Attack is dropped | [`audit/behavior-stats/out/inv5_bootstrap_ranks.csv`](audit/behavior-stats/out/inv5_bootstrap_ranks.csv), [`audit/behavior-stats/out/inv6_leave_one_game_out.csv`](audit/behavior-stats/out/inv6_leave_one_game_out.csv) |
| "Most LRMs" are more human-like than the symbolic EMPA agent | **Not supported:** 8/8 point estimates are lower, but 0/8 are significant after Holm correction; on capped EMD (H = 1125) EMPA is closer than 6/8 LRMs by point estimate (0/8 LRM-closer contrasts are significant on any native-clock metric) | [`audit/reruns/stats/out/headline_contrasts_schemeA.csv`](audit/reruns/stats/out/headline_contrasts_schemeA.csv) (crossed-bootstrap Holm tests, B = 10,000), [`results/rebuilt/bootstrap_diff.csv`](results/rebuilt/bootstrap_diff.csv) (point differences; the EMPA rows use the too-narrow 3-cluster EMPA resampling), [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md) |
| LRM representations predict brain activity "an order of magnitude better" than RL agents (abstract, §4.1) | **Smaller than it looks:** the authors' released scores reproduce (re-fit of one participant, sub-13) and the Qwen-9B-over-RL advantage holds in our re-analysis of those released scores (n = 21, not re-fitted); but a 75-number game-state summary with no neural network (re-fitted by us for all 21 participants) scores 6.6× EfficientZero and 9.1× DDQN over all 23 ROIs (5.1–12.1× EZ by group) and closes 43–44% of the Qwen-9B–RL gap on the paper's band = main score; Qwen-9B keeps about 2× over it. The paper itself calls the encoding "representational alignment" (§4.2), so reading it as evidence of human-like cognition goes beyond the data | [`audit/refit/FINDINGS.md`](audit/refit/FINDINGS.md), [§5 below](#5-fmri-re-fit-with-simple-baselines-modal-gpu) |
| Reasoning ablation isolates the effect of reasoning ("one variable", "uniform collapse") | **Confounded:** 7 variables differ; V4 models still generated reasoning tokens on 19–26% of `action-only` steps; the "uniform collapse" description is falsified (Qwen-9B improves). The causal claim is unsupported | [`audit/ablation-claims/FINDINGS.md`](audit/ablation-claims/FINDINGS.md), [`FALSIFICATION.md`](FALSIFICATION.md) |

### How to run

```bash
# Local-only dry run (~1 s; no download, no install, no network, no paid work): checks the pipeline files and that every script parses
DRY_RUN=1 ./reproduce.sh

# Locally, from this folder: ~20 s smoke test (saved CSVs, V4-Flash figure), or the full rebuild (~1.5 GB download, ~65 min on 2 vCPU)
SMOKE=1 ./reproduce.sh      # quick check
./reproduce.sh              # everything

# On Modal CPU (no GPU): one container, 8 cores / 32 GiB, ~26 min, ~$0.28. Needs `pip install modal && modal setup`
modal run modal_app.py
```

Details, resource overrides and the verified Modal re-run: [§6](#6-reproducibility-not-tested-items--follow-ups), [`modal_run/VERIFY.md`](modal_run/VERIFY.md).

**Corrected Figure-3-style curriculum plot** (rebuilt from raw traces; upstream plotting code; PDF: [`figures/discovery_curriculum_combined_rebuilt.pdf`](figures/discovery_curriculum_combined_rebuilt.pdf)):

![Corrected curriculum plot: learning-efficiency densities, EMD-vs-human insets and capability curves for all agents, rebuilt from traces.](figures/discovery_curriculum_combined_rebuilt.png)

---

## Full summary

**Verdict: FALSIFIED (partial, precisely scoped):** Table S0 / §3.1 DeepSeek V4-Flash results come from a released-table discrepancy (`0.65` &rarr; **`0.331`** from raw traces); the paper's main behavioural ordering (LRMs vs. deep RL) is **verified** on the paper's metric. Two secondary descriptive claims ("dramatic and uniform collapse" without reasoning; "holding the evaluation protocol constant") are also **falsified**. Figure S23's V4-Flash point is probably affected too, but we could not verify that (S23 uses an EMD variant we could not reproduce).  
**Script that shows the problem:** [`scripts/check_lrm_steps.py`](scripts/check_lrm_steps.py) *(secondary falsifications: [`audit/ablation-claims/ablation_metrics.py`](audit/ablation-claims/ablation_metrics.py), [`audit/ablation-claims/audit_lrm_replays.py`](audit/ablation-claims/audit_lrm_replays.py), [`audit/numerics/06_extract_pdf_figure_coords.py`](audit/numerics/06_extract_pdf_figure_coords.py))*  
**Answer on what we ran:** Rebuilt the episode table from all released gameplay traces (`csbotos/reason-to-play@0c674c3`), audited all 193 LRM / 192 human / 88 DDQN (runs in one history file) / 12 EZ / 18 EMPA traces, ran cluster-bootstrap statistical reanalysis (`B=2,000`), and audited released EZ/DDQN checkpoints and re-analysed the released master encoding table (downloaded by the audit extras; not copied here; re-analysed, not re-fitted; see the precise split in §5).  
**Is this the paper's own set-up:** Trace-level and results-level audit using pinned upstream code (`botcs/reason-to-play-src@d94b686`) and data (`0c674c3`); live LRM API runs, RL training, and the full raw-BOLD fMRI re-fit was not run (a partial Modal re-fit was: a one-subject pilot, the game-state baseline for 21 subjects and a joint model for 17; the Qwen/EZ/DDQN numbers at n = 21 are re-analyses of the authors' released scores, see §5).  
**What changes the answer:** Using the rows rebuilt from the V4-Flash replays moves V4-Flash from 8/8 to **3/8** (`0.331`); cluster CIs and failure-aware metrics render LRM vs. EMPA **inconclusive** and V4-Pro's #1 rank **not robust**; the reasoning ablation is confounded across 7 variables and V4 models kept generating hidden reasoning tokens in `action-only`; a privileged 75-feature game-state summary closes about 43–44% of the Qwen-9B–RL gap on the main band, and the full-band "reversal" is a row-set effect, not a model ranking.

- **Paper:** *Reason to Play: Behavioral and Brain Alignment Between Frontier LRMs and Human Game Learners* ([arXiv:2605.08019v1](https://arxiv.org/abs/2605.08019), 8 May 2026)
- **Interactive summary:** [`index.html`](index.html) · **Falsification dossier:** [`FALSIFICATION.md`](FALSIFICATION.md) · **Full consolidated audit:** [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md)
- **Agent Trace Dataset:** https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.08019-reason-to-play-trace

---

## 1. Claim Verification Matrix (Key Findings)

Authoritative statuses follow the consolidated lead report ([`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md)). Rows marked **`[lead-checked]`** were independently re-verified by the lead against the paper text or primary files; all other rows were produced by audit scripts under [`audit/`](audit/).

| ID | Claim (paper) | Source | Original | Reproduced / Observed | Status | Evidence |
|---|---|---|---|---|---|---|
| **B1** | Every LRM discovery EMD closer to humans than DDQN/EZ | §3.1, Fig 3 | LRMs 0.28–0.65; DDQN 3.07; EZ 3.22 | Traces: LRMs 0.30–0.41; DDQN 3.39; EZ 3.25 (16/16 significant after Holm at 0.05, participant-preserving bootstrap, largest Holm p 0.0016 at B = 10,000). Capped EMD H = 1125: 8/8 closer than DDQN and 7/8 than EZ by point estimate (Qwen-9B 0.98 is no better than EZ 0.96); Holm-significant 5/8 vs DDQN, 2/8 vs EZ | **VERIFIED** (paper metric); **METHODOLOGICAL LIMITATION** (failure-aware) | [`results/rebuilt/bootstrap_diff.csv`](results/rebuilt/bootstrap_diff.csv); [`audit/behavior-stats/out/inv5_metrics_summary.csv`](audit/behavior-stats/out/inv5_metrics_summary.csv) |
| **B2** | 7/8 LRMs beat EMPA (`0.49`) | §3.1 | 7/8 | 8/8 point estimates below EMPA (`0.508`); **0/8** significant after Holm; capped EMD H = 1125: EMPA closer than 6/8 LRMs by point estimate (0/8 LRM-closer significant) | **INCONCLUSIVE** (not supported) | [`audit/reruns/stats/out/headline_contrasts_schemeA.csv`](audit/reruns/stats/out/headline_contrasts_schemeA.csv) |
| **B3** | V4-Flash discovery EMD `0.65`, least human-like | §3.1, Fig 3, S7, S0a | `0.65` | **`0.331 [0.14, 0.77]`** from traces (3rd best); paper cells match the discrepant released CSV (pre-resume discovery steps doubled for 33/37 levels, matched for 3/37, and had another ratio for 1/37, with merged attempts at the resume level) | **FALSIFIED** `[lead-checked]` | [`scripts/check_lrm_steps.py`](scripts/check_lrm_steps.py); [`scripts/check_audit_claims.py`](scripts/check_audit_claims.py) |
| **B4** | V4-Flash discrepancy limited to Table S0 | — | — | Also hits §3.2 exec EMD (`0.96`&rarr;`0.63`), Fig S5 (`60`&rarr;`59%`), S9, S11. **Fig S23 not verified:** it plots V4-Flash at `x = 0.646`, i.e. EMD `0.549` under `1/(1+EMD)`, not the Fig 3 value `0.647` (`x = 0.607`); other S23 points also differ from their Fig 3 EMDs, so we could not reconcile S23 with the Fig 3 EMD. With the rebuilt `0.331` the point would be at `0.751` (illustration only) | **FALSIFIED** (spread to §3.2, S5, S9, S11); S23 **UNVERIFIED** | [`audit/numerics/06b_s23_implied_emd.py`](audit/numerics/06b_s23_implied_emd.py) (+ [`.log`](audit/numerics/06b_s23_implied_emd.log)); [`audit/numerics/06_extract_pdf_figure_coords.py`](audit/numerics/06_extract_pdf_figure_coords.py); [`audit/numerics/05_audit_paper_sweep.log`](audit/numerics/05_audit_paper_sweep.log) |
| **B6** | V4-Pro most human-like LRM | §3.1, Fig 3 | rank 1 | Rank 1 (95% rank CI `[1, 7]`); drops to **8/8** with matched engine frames ($\tau=-0.64$), **7th of 8** LRMs uncensored (`EMD_noCens`, rebuilt) | **INCONCLUSIVE** (not robust) | [`audit/behavior-stats/out/inv5_bootstrap_ranks.csv`](audit/behavior-stats/out/inv5_bootstrap_ranks.csv); [`audit/behavior-stats/out/inv6_leave_one_game_out.csv`](audit/behavior-stats/out/inv6_leave_one_game_out.csv) |
| **N4–N5** | Table S0a solve rates & EZ/Human baselines | Table S0a p.31 | 9B 50%, Pro 85%, EZ 80%, Hum 76% | Undisclosed reached-only macro-7, uncensored, levels >8 kept (EZ warmup 9–12, Human `vgfmri3` 9–11); Pro 85% &rarr; 37–41% on levels 0–8 (available-level denominator) | **REPORTING ERROR** | [`audit/numerics/solve_rates_all_definitions.csv`](audit/numerics/solve_rates_all_definitions.csv) |
| **N15** | Evaluation protocol held constant across LRMs ("holding the evaluation protocol constant") | §2 p.3 | constant | `max_tokens` $\in$ {4k..65k}; `api_budget` $\in$ {$45..$360, None}; 9 git hashes; 12/12 Qwen-9B and 11/12 V4-Pro runs never completed; 11/12 V4-Flash resumed | **FALSIFIED** (descriptive) `[lead-checked]` | [`audit/ablation-claims/lrm_runs_summary.csv`](audit/ablation-claims/lrm_runs_summary.csv) |
| **A1–A2** | Action-only differs in 1 var & disables thinking | §2.4, C.4 | 1 var; 0 reas | 7 vars differ; V4-Flash (`5.1M`) & V4-Pro (`11.4M`) generated reasoning tokens on 19–26% of action-only steps | **METHODOLOGICAL LIMITATION** / **REPORTING ERROR** `[lead-checked]` | [`audit/ablation-claims/FINDINGS.md`](audit/ablation-claims/FINDINGS.md); [`audit/ablation-claims/lrm_runs_summary.csv`](audit/ablation-claims/lrm_runs_summary.csv) |
| **A3** | "Dramatic and uniform collapse" without reasoning | C.4, Fig S16 | uniform | Qwen-9B *improves* (`11.1%`&rarr;`15.7%`); `action-only >= copied-reasoning` on 31/96 model×game pairs | **FALSIFIED** | [`audit/ablation-claims/ablation_metrics.csv`](audit/ablation-claims/ablation_metrics.csv) |
| **E1–E3** | EZ binary sprite input, 12-level schedule, per-game Hyperband | B.4 p.18 | binary, 12 lvls, tuned | Released training logs (in the dataset, not copied here) show RGB `[3,96,96]`, 13 levels `[9..12,0..8]`, identical hparams; 0 `vgfmri3` EZ & 11/12 DDQN ckpts missing | **REPORTING ERROR / NOT REPRODUCIBLE** `[lead-checked]` | [`audit/neural-ez/ez_ddqn_architecture.json`](audit/neural-ez/ez_ddqn_architecture.json) |
| **R1, R6–R7** | LRM encoding $r \approx 0.07\text{--}0.10$ vs RL $< 0.015$, "an order of magnitude better" | Abstract, §4.1, Fig 5 | as stated | Our group scores (best layer per model, from the released master CSV): Visual 0.041–0.072, Early Visual 0.060–0.103 (`EZ < 0.015`). The paper's "≈ 0.07–0.10" is consistent in direction and rough size; our Visual values are lower. Test-leakage layer selection, no noise ceiling/baselines, passive pass | **VERIFIED** = released scores reproduce from the master CSV and (sub-13) from our re-fit, not that every group matches the paper's range; **METHODOLOGICAL LIMITATION** (interpretation) | [`audit/neural-ez/headline_group_scores.csv`](audit/neural-ez/headline_group_scores.csv); [`audit/neural-ez/layer_selection_sensitivity.csv`](audit/neural-ez/layer_selection_sensitivity.csv) |
| **M2, A6** | fMRI results reproduce from raw BOLD; 2×2 reasoning factorial | §2.4, §4 | — | M2: the one-subject (sub-13, 15 fits) Modal pilot reproduces the authors' per-ROI scores (Qwen-9B r = 0.993–0.997); beyond sub-13 only the game-state baseline (n = 21) and the joint model (n = 17) were re-fitted; the full 21-subject × 52-layer re-fit was not run. A6: 2×2 designed, not run | **VERIFIED** (M2, 1 subject) / **NOT TESTED** (M2 full, A6) | [`audit/refit/results/pilot_vs_master.csv`](audit/refit/results/pilot_vs_master.csv); [`audit/ablation-claims/factorial_cost_estimates.csv`](audit/ablation-claims/factorial_cost_estimates.csv) |

---

## 2. Corrected Numbers (Paper vs. Released CSV vs. Rebuilt from Traces)

Primary condition (`PC`): blocked-curriculum censoring ON (2 consecutive wins), LRM = `copied-reasoning/elaborate`, empirical `wasserstein_distance` on `log1p(discovery_steps)`, 2,000 cluster bootstrap resamples ([`results/rebuilt/`](results/rebuilt/), [`results/released/`](results/released/)). The intervals in this table come from `analyze.py`; the §3 table uses the separate cluster bootstrap of the statistics audit (`audit/behavior-stats/`), so interval ends differ in the second decimal (e.g. V4-Pro `[0.13, 0.63]` here vs `[0.13, 0.64]` there). **EMPA interval (corrected 2026-12-08):** `analyze.py` had clustered EMPA by 3 trial IDs instead of its 18 `(game, cohort, trial)` instances, which made its CI too narrow. ‡ The rebuilt-table EMPA CI shown here and in `results/rebuilt/bootstrap_emd.csv` is the corrected 18-cluster interval `[0.22, 0.95]` from the statistics audit (the original, too-narrow 3-cluster interval was `[0.307, 0.839]`). † The released-table EMPA CI `[0.31, 0.78]` is still the 3-cluster value (too narrow); no corrected CI exists for it in the shipped files, and the LRM-vs-EMPA rows of `bootstrap_diff.csv` (both tables) also use the 3-cluster EMPA resampling, so read the Holm-corrected tests in `audit/reruns/stats/out/headline_contrasts_schemeA.csv` instead. `scripts/analyze.py` is fixed; re-running it changes the bootstrap CIs slightly (different random stream).

| Agent | Paper EMD (§3.1) | Released CSV EMD (95% CI) | Rebuilt EMD (95% CI) | Rebuilt Solve Rate (Avail.) | Exec Median (Paper / Rebuilt) |
|---|---|---|---|---|---|
| **Human** | — | — (`n=711`) | — (`n=711`) | `1303/1728` (75.4%) | `32` / `32 (23–47)` |
| **DDQN** | `3.07` | `3.065 [2.71, 3.47]` (`n=155`) | **`3.390 [3.01, 3.82]`** (`n=185`) | `294/792` (37.1%; sampled `225/792`) | `189` / `189` |
| **EfficientZero (+warmup)** | `3.22` | `3.223 [2.32, 4.63]` (`n=33`) | `3.245 [2.33, 4.65]` (`n=33`) | `50/99` (50.5%, 11 cohorts) | `40` / `39` *(no warm: `2.386`)* |
| **EMPA (EMPA1)** | `0.49` | `0.487 [0.31, 0.78]`† (`n=82`) | `0.508 [0.22, 0.95]`‡ (`n=82`) | `104/162` (64.2%) | `34` / `34` |
| **DeepSeek V4-Pro** | `0.28` | `0.281 [0.13, 0.57]` (`n=44`) | `0.302 [0.13, 0.63]` (`n=44`) | `44/108` (40.7%) | `45–88` / `45.0` |
| **DeepSeek V4-Flash** | **`0.65`** | **`0.647 [0.35, 1.05]`** (`n=70`) | **`0.331 [0.14, 0.77]`** (`n=64`) | `64/108` (59.3%; rel `70/117`) | `45–88` / `57.0` *(rel `64.5`)* |
| **DeepSeek-V3.2** | `< 0.49` | `0.349 [0.17, 0.73]` (`n=70`) | `0.371 [0.17, 0.77]` (`n=70`) | `70/108` (64.8%) | `45–88` / `51.0` |
| **Qwen3.5-9B** | `< 0.49` | `0.286 [0.19, 0.66]` (`n=12`) | `0.308 [0.19, 0.71]` (`n=12`) | `12/108` (11.1%) | `45–88` / `44.5` (`n=8`) |
| **Qwen3.5-27B** | `< 0.49` | `0.392 [0.18, 0.74]` (`n=51`) | `0.413 [0.18, 0.81]` (`n=51`) | `51/108` (47.2%) | `45–88` / `50.0` |
| **Qwen3.5-35B-A3B** | `< 0.49` | `0.377 [0.19, 0.70]` (`n=38`) | `0.398 [0.19, 0.75]` (`n=38`) | `38/108` (35.2%) | `45–88` / `63.0` |
| **Qwen3.5-122B-A10B** | `< 0.49` | `0.319 [0.14, 0.73]` (`n=38`) | `0.340 [0.14, 0.78]` (`n=38`) | `38/108` (35.2%) | `45–88` / `53.0` |
| **Qwen3.5-397B-A17B** | `< 0.49` | `0.356 [0.16, 0.69]` (`n=59`) | `0.378 [0.16, 0.74]` (`n=59`) | `59/108` (54.6%) | `45–88` / `51.0` |

---

## 3. Statistical Reanalysis (`audit/AUDIT_REPORT.md` §5)

Cluster bootstrap with `B = 2,000` (clusters: 32 Human subjects, 88 DDQN runs, 18 EMPA `(game, cohort, trial)` instances, 12/11 LRM/EZ game-cohorts; full table in [`audit/behavior-stats/FINDINGS.md`](audit/behavior-stats/FINDINGS.md) §2). Note: an earlier clustering bug in `analyze.py` grouped EMPA by 3 trial IDs instead of 18 instances (point estimates unchanged; proper 18-instance EMPA CI is `[0.22, 0.95]`). *Round 2 (2026-12-08):* a participant-preserving crossed bootstrap (B = 10,000; [`audit/reruns/stats/`](audit/reruns/stats/NOTES.md)) gives intervals that differ from this table's in the second decimal (e.g. EMPA `[0.215, 0.926]`, V4-Pro `[0.126, 0.624]`; `audit/reruns/stats/out/agent_cis_schemeA_B10000.csv`) and supersedes the Holm counts of the older `inv6` files.

| Agent | EMD (paper metric, traces) | EMD, failure-aware (cap 1,125) | `P(win <= 1,125)` |
|---|---|---|---|
| **Human** | — | — | `0.41` |
| **V4-Pro** | `0.30 [0.13, 0.64]` | `0.13 [0.09, 0.76]` | `0.41` |
| **Qwen-27B** | `0.41` | `0.24` | `0.47` |
| **EMPA** | `0.51 [0.22, 0.95]` | `0.24 [0.13, 0.77]` | `0.51` |
| **Qwen-122B / 35B / 397B** | `0.34 / 0.40 / 0.38` | `0.31 / 0.31 / 0.42` | `0.35 / 0.35 / 0.55` |
| **V4-Flash** | `0.33` | `0.53` | `0.59` |
| **V3.2** | `0.37` | `0.68` | `0.65` |
| **EZ (+warm-up)** | `3.25` | `0.96` | `0.19` |
| **Qwen-9B** | `0.31` | `0.98` | `0.11` |
| **DDQN** | `3.39` | `1.17` | `0.11` |

- **Rank instability:** LRM rankings change with clock and metric: the clock change alone gives $\tau = -0.64$ ($p = 0.031$, paper metric on the engine-frame clock), failure-aware native-clock variants give $\tau$ between $-0.29$ and $0$ (none significant); **0/28** LRM–LRM pairs differ significantly in the first-pass bootstrap (not recomputed under the participant-preserving scheme).
- **Leave-one-out & weighting** (`audit/reruns/stats/NOTES.md` §3): *Leave-one-participant-out (32 drops):* on the paper metric the 8-LRM order is unchanged in 31/32 drops (dropping sub-01 swaps V4-Flash and Qwen-9B); every LRM-vs-reference conclusion (all 8 LRMs closer than DDQN, EZ and EMPA, point estimates) holds in 32/32. On the capped EMD (H = 1125) dropping sub-02 moves EMPA ahead of Qwen-27B (LRMs closer than EMPA falls from 2 to 1). *Leave-one-game-cohort-out (12 drops):* the 8-LRM order is kept in only 2/12 on the paper metric, although all 8 LRMs stay closer than DDQN, EZ and EMPA in 12/12. *Leave-one-game-out:* all 8 LRMs stay below EMPA on point estimates, but the #1 model changes when `chase`, `lemmings` or `plaqueattack` is dropped. The earlier statement that rankings are unchanged for every participant deletion was false. Subject-equal human weighting shifts EMDs by `~0.05` (LRM-vs-reference conclusions unchanged); dropping zero-keypress episodes lowers EMDs by `~0.10–0.13`.

---

## 4. Other Falsified Statements, Reporting Errors & Limitations

- **Other falsified statements ([`FALSIFICATION.md`](FALSIFICATION.md)):**
  - *"Dramatic and uniform collapse"* in `action-only` (C.4): Qwen-9B *improves* (`11.1%`&rarr;`15.7%`; `27.8%` in unreleased `prompted-rationale`), and `action-only >= copied-reasoning` on **31/96** model×game pairs.
  - *"holding the evaluation protocol constant"* (§2): `max_tokens`, `api_budget`, git hashes, resumes (11/12 V4-Flash), and early stops (12/12 Qwen-9B and 11/12 V4-Pro runs never completed; 8 and 4 of them with a recorded crash reason) varied widely.
  - **Not verified, Figure S23** (p. 38): V4-Flash is plotted at `x = 0.646` (implied EMD `0.549`, not the Fig 3 value `0.647`). we could not reconcile S23 with the Fig 3 EMD, so we cannot say whether it inherits the released-table discrepancy. It is the leftmost LRM there, which would fit an inflated value; with the rebuilt `0.331` it would sit at `x = 0.751` (illustration, not a verified correction).
- **Reporting errors:**
  - **Human lowest solve rate (`N2` `[lead-checked text]`):** §3 states `49%` on Plaque Attack; actual Plaque Attack is `88.9%` (`88/99`), lowest is Chase (`50.7%`).
  - **Table S0a/S0b definitions (`N4`–`N8`):** Table S0a uses undisclosed reached-only macro-7 averages with levels >8 included; Table S0b (`1,857` pairs, Bait `312`) includes `vgfmri3` levels 9–11 (`144` cells) despite captioning "9 levels"; `"EMPA 2.0"` (`54%/312`) is unreleased (`NOT REPRODUCIBLE`).
  - **DDQN & execution (`N7`, `N9`, `N16`):** Paper `3.07` / `28%` uses a 32,818-ep W&B sample (full history 170,546 eps gives `3.39` / `37%`); the released upstream player script advances only at 100k updates (no mastery check) and data cover `vgfmri4` only; execution upper bound `88` is not reproduced (`44.5–63`).
  - **Plot/pipeline mismatches (`N10`–`N14`):** EMD is empirical `W1` on `log1p` (not KDEs); Fig S8's $10^0$ spike comes from clamping 281 zero-keypress episodes (`0 -> 1`); Fig S10/S11 labels multiply levels by `100` (`plots.py:224`); B.1 says 4 games while code uses 12 cohorts; `fix_censoring()` (`plots.py:589`) converts KM into $P(\text{win} \le t)$ (`[lead-checked code]`).
  - **Ablation & neural reporting (`A4` `[lead-checked]`, `A5`, `R4`–`R5`, `M1`):** V4-Pro `action-only` solves `55.6%` (`5/9`) on `zelda_vgfmri4` (violating `<= 50%`); total LRM decisions are `162,873` (`70,023` copied-reasoning, so not `>100k` reasoning traces); Fig 5C caption names `35B` while data/labels are `9B` L16; EZ exceeds `r=0.01` on 12/23 ROIs per subject (3/23 at the group level); V4-Flash lacks 2/6 `sub-14` games (`33%` TRs zero-filled); Fig 5A code lists `dsv32` where figure labels V4-Pro; §4.2 omits Fig S25's oracle condition.
- **Methodological limitations:**
  - **Survivorship bias:** `EMD_PC` drops unsolved slots (Qwen-9B solves `11%` yet ranks #2/11; drops to #10/11 when failures count).
  - **Pseudoreplication:** Naive i.i.d. CIs are `1.4–2.5×` too narrow; DDQN trajectory SEM is `4.07×` too small.
  - **Incommensurable clocks:** Human keypress frames vs. LRM decisions (4 frames) vs. RL env steps; matching engine frames inverts LRM ranks ($\tau = -0.64$). Pretraining/inference compute is uncounted.
  - **Confounded ablation & neural limits:** 7 variables change in `copied-reasoning` vs. `action-only`; neural best-layer selection uses held-out test scores, lacks simple baselines and noise ceilings, uses passive forward passes, and confounds Qwen vs. DeepSeek with action compression.

---

## 5. fMRI Re-Fit with Simple Baselines (Modal GPU)

We ran 52 encoding fits on Modal GPUs (upstream `GroupRidgeCV`, `--max-level 8 --include-nuisance-bands`, seed 23; Modal spend about $10.65, see §6) and combined them with the authors' released scores to test two things: whether the LRM advantage is inflated by choosing the best layer on test data, and whether it is more than what simple, non-neural game features already explain.

**What was re-fitted and what was re-analysed (corrected 2026-12-08).** *Re-fitted by us (52 fits = 15 + 20 + 17):* the sub-13 pilot (15 fits: Qwen-9B ×4 layers, EfficientZero ×3 hooks, DDQN ×3, HRR, 4 simple baselines; it reproduces the released master scores); the 75-number game-state baseline for all 21 participants (sub-13 in the pilot plus 20 more); and the joint variance-partitioning model for 17 participants (sub-12..28). *Re-analysed from the authors' released per-layer scores in the released master encoding table, not re-fitted:* the Qwen-9B, EfficientZero, DDQN and HRR numbers in the 21-subject comparison, the nested layer selection (LOSO/LOPO) and every Qwen/EZ/DDQN-vs-baseline comparison below. Only the game-state baseline and the joint model are our own fits at n > 1.

- **The released scores reproduce for the one participant we re-fit.** Re-fitting participant sub-13 matches the authors' per-ROI scores for Qwen3.5-9B (r = 0.993–0.997 across ROIs), EfficientZero (0.93–0.98) and HRR (0.95). The EfficientZero layer labels 3, 5, 8 map to the hooks of the same index.
- **Fair layer selection barely matters.** Choosing the layer on held-out subjects instead of test data moves Qwen-9B by at most 0.002 r (re-analysis of the released per-layer scores; Qwen-9B's mean r over all ROIs is 0.0478 best-on-test, 0.0541 with each subject's best layer, both `audit/refit/results/full_group_summary.csv`, and 0.0494 for the single best layer in `audit/neural-ez/FINDINGS.md` §3.2: different selection rules, not conflicting measurements).
- **A privileged simple game-state summary closes part of the gap.** 75 hand-built numbers from the engine state (sprite counts by semantic role, event counts, avatar position and velocity, nearest objects, score and score change, the pressed key; no neural network) score 0.0223 over all 23 ROIs on the paper's main-band score, against 0.0034 for EfficientZero, 0.0024 for DDQN and 0.0471 for Qwen-9B (n = 21). That is 6.6× [4.5, 11.1] EfficientZero (5.1–12.1× across the six region groups: the "5–12×" range applies to EfficientZero only) and 9.1× [6.6, 14.9] DDQN (6.4–10.5× in five groups, undefined in Motor where DDQN's mean is negative). It closes 43% [36, 50] (vs EZ) and 44% [38, 51] (vs DDQN) of the Qwen–RL gap (31–63% by group), not "most" of it. The summary is privileged information (score and event channels the RL agents and LRMs are not given in this form; score and score change are in no nuisance band), so it is a sufficiency check, not a like-for-like competitor ([`audit/reruns/neural/FEATURE_INVENTORY.md`](audit/reruns/neural/FEATURE_INVENTORY.md), [`GAP_CLOSURE.md`](audit/reruns/neural/GAP_CLOSURE.md)).
- **Qwen-9B still beats it, by about 2×**, in all six ROI groups (all 23 ROIs: 0.047 vs 0.022, difference +0.025 [0.021, 0.029], p < 10⁻⁹) and has a positive unique band score in a joint fit with the summary (17 participants; full minus without-Qwen total r +0.024).
- **The full-band "reversal" is not a model ranking.** On total prediction (band = full, 21 participants) GameSummary + nuisance (0.066) and EZ + nuisance (0.064) are above Qwen-9B + nuisance (0.048), but Qwen's features have all-zero rows for 4–9% of TRs, which the pipeline drops, so its fits are scored on a harder subset: a nuisance-only model has r = 0.070 on all rows and 0.031 on Qwen's rows (new fits, 10 of 21 participants). Against its own row-matched nuisance-only fit, Qwen-9B + nuisance gains +0.017 [+0.011, +0.022], while GameSummary, EZ and DDQN + nuisance are −0.003, −0.005 and −0.007 below theirs (EZ and DDQN compare released unseeded fits with our seeded control, so part of that deficit may be fit-to-fit offset). Total-prediction scores should be read as metric sensitivity, not as evidence that any model predicts better ([`audit/reruns/neural/NUISANCE_CONTROL.md`](audit/reruns/neural/NUISANCE_CONTROL.md)).
- **What the scores are.** band = main is the correlation between BOLD and the main band's share of one jointly fitted prediction: it is not a partial correlation and not the gain over a nuisance model; band scores do not add up to band = full; score and score change are not nuisance-controlled ([`audit/reruns/neural/EQUATIONS.md`](audit/reruns/neural/EQUATIONS.md)).

**Verdict for these claims:** the predictive advantage on the paper's metric is **verified**, but its size relative to RL agents is reduced by a privileged simple summary (43–44% of the gap closed), and reading it as evidence of human-like cognition remains a **methodological limitation** (the paper itself limits the result to representational alignment, §4.2). Full results: [`audit/refit/FINDINGS.md`](audit/refit/FINDINGS.md), figure [`audit/refit/figures/models_vs_baselines.png`](audit/refit/figures/models_vs_baselines.png), cost log [`audit/refit/COST.md`](audit/refit/COST.md). Not run: the full 21-subject × 52-layer re-fit of Qwen/EZ/DDQN/HRR (~$210), and pixel and bag-of-words baselines at n = 21 (they were screened on sub-13 only).

---

## 6. Reproducibility, NOT TESTED Items & Follow-Ups

- **Environment & data:** Python 3.12.3 ([`requirements.txt`](requirements.txt)), CPU-safe chunked pipeline (`2 vCPU / 3 GB RAM`), pinned code [`botcs/reason-to-play-src@d94b686`](https://github.com/botcs/reason-to-play-src/tree/d94b686666c34743356fef2b13b4b9c57f3ab994), pinned data [`csbotos/reason-to-play@0c674c3`](https://huggingface.co/datasets/csbotos/reason-to-play/tree/0c674c3ff19b64a55f3fba6d862f5fb828292b74).

```bash
# Quick smoke test (~20s; verifies imports, saved CSVs, V4-Flash figure, and sample chunks if DATA_DIR is set):
SMOKE=1 ./reproduce.sh

# Full behavioural download (~1.5 GB), chunked rebuild (~65 min), analysis, plots, and review checks:
./reproduce.sh

# Optional: also download ~570 MB audit extras (the master encoding table, checkpoints, manifest, .alignment.json, PDF)
# needed for audit/neural-ez/*.py and audit/numerics/06_extract_pdf_figure_coords.py:
AUDIT_EXTRAS=1 ./reproduce.sh

# On Modal (CPU only, no GPU, no Volumes): one container, 8 cores / 32 GiB, ~26 min, ~$0.28.
# Needs `pip install modal && modal setup`. Results are unpacked into modal_run/outputs/.
modal run modal_app.py            # RTP_CPUS / RTP_MEMORY_GIB override the resources
```

On bigger machines `reproduce.sh` also reads `BUDGET_GB` (RAM budget for concurrent rebuild jobs) and `MAX_PROCS` (cap on concurrent jobs); the defaults are the 2-CPU / 3 GB settings.

- **Modal re-run (2026-12-06):** the full `./reproduce.sh` was re-run end to end on Modal CPU (8 cores, 32 GiB, Python 3.12.16; downloaded the pinned dataset and rebuilt everything from scratch) in 25.9 min for ≈ $0.28 of Modal credit. All 280 compared metrics match the committed local results to ≤ 2e-12, the rebuilt episode table and the review-script outputs are byte-identical; one committed figure (`discovery_curriculum_combined_released.pdf`) differs and is explained. Details: [`modal_run/VERIFY.md`](modal_run/VERIFY.md), [`modal_run/COST.md`](modal_run/COST.md).

- **Modal spend (2026-12-06, all covered by credits, $0 billed):** fMRI re-fit ≈ $10.65 (per-resource billing report sum, [`audit/refit/COST.md`](audit/refit/COST.md); the billing summary read $10.65 before the behavioural re-run); behavioural re-run ≈ $0.28 (CPU 0.1665 + memory 0.1114 + egress 0.0006; [`modal_run/COST.md`](modal_run/COST.md)); $10.94 metered on the billing summary after both. *Round 2 (2026-12-08):* a row-matched nuisance-only control (20 fits, 10 participants, 2 apps) added ≈ $2.89 by the per-resource report (billing-summary delta $3.08; [`audit/reruns/neural/COST.md`](audit/reruns/neural/COST.md)). Total metered Modal spend: $10.65 + $2.89 + $0.28 = $13.82 by per-resource sums; the billing summary read $14.01 (13.92 ephemeral apps + 0.09 network egress; $0 billed, covered by credits). The re-fit subagent's own log records $11.20 for the re-fit, which the later billing readings do not reproduce (unexplained; treat it as an upper bound).

- **NOT TESTED:** Live LRM API re-runs (2×2 factorial ~$65–90 pilot with a 40-turn history cap, ~$200 without / ~$613–800 full on DeepSeek-V3.2; a uniform-protocol re-run has no sourced estimate: the original LRM runs' own cost records sum to ≈ $2.1k, with V4-Pro's copied-reasoning runs alone $1,174 by per-step sums, see [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md) §10 row 4), RL training from scratch, historical paper-era EZ/EMPA2 provenance, and full 7-LRM fMRI re-fit (~140 GB, ~12–30 GPU-h). See ranked follow-up plan in [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md) §10.

---

## 7. Disclosure & Participant Takeaway

- **Agent framework:** Lor
- **Models used:** Lead orchestrator: Claude Opus 5.5; Subagents: Claude Sonnet 5.5, Claude Opus 5.5, Gemini 4 Hydrogen
- **Compute used:** CPU-only sandbox (2 vCPU, 3 GB RAM) for the original behavioural run; the full behavioural reproduction (`./reproduce.sh`) was then re-run end to end on Modal CPU (8 cores, 32 GiB, 25.9 min, ≈ $0.28, 2026-12-06; see [`modal_run/VERIFY.md`](modal_run/VERIFY.md), [`modal_run/COST.md`](modal_run/COST.md)); Modal A10G GPUs for the fMRI re-fit with simple baselines (52 fits, ≈ $10.65) and the nuisance-only control (20 fits, ≈ $2.89); $14.01 metered in total on the billing summary, $0 billed (see §6)
- Checks: FINAL-CHECKS.md
- **Human role:** The human participant selected the paper (`arXiv:2605.08019`), directed reproduction/audit scope, and made all approval decisions.

### Participant Takeaway

> I checked whether reasoning models are really more like humans than deep RL models when learning to play games, and whether the numbers reported in the paper really come from the raw data. I found a major error in the released results table that caused the V4-Flash model's score to be reported as 0.65; the corrected value is 0.33. It also turned out that counting failures changes the evaluation of how human-like the models are. The main result holds, but the evidence for a strong likeness between reasoning models and humans is not clear enough.

---

## 8. Corrections (dated 2026-12-08)

After publication we re-checked the report against the evidence files. No verdict changed, but these statements were overstated or wrong and are corrected in place (full table with evidence: [`CORRECTIONS.md`](CORRECTIONS.md)):

1. **Neural re-fit provenance.** Re-fitted by us on Modal (52 fits = 15 + 20 + 17): the sub-13 pilot (reproduces the released master scores), the game-state baseline for all 21 participants, the joint model for 17 participants. **Re-analysed from the authors' released per-layer scores, not re-fitted:** the Qwen-9B, EfficientZero, DDQN and HRR numbers in the 21-participant comparison and the nested layer selection.
2. **EMPA CI.** The bootstrap had clustered EMPA by 3 trial IDs instead of 18 (game, cohort, trial) instances. Corrected EMPA discovery EMD: `0.508 [0.22, 0.95]` (was `[0.307, 0.839]`). The released-table EMPA CI `0.487 [0.31, 0.78]` is still the 3-cluster value and has no corrected counterpart in the shipped files.
3. **Cost.** The "uniform-protocol rerun ~$150–400" estimate was unsourced and is withdrawn; the original LRM runs' own cost records sum to about $2.1k (V4-Pro's copied-reasoning runs alone $1,174 by per-step sums).
4. **V4-Pro ranks.** Capability (solve rate): 5th of 8 LRMs (not 6th); uncensored discovery EMD: 7th of 8 LRMs.
5. **Consistency checks.** `consistency/CHECKS.md` lists 47 checked statement rows (+ 6 test rows), not 63.
6. **R1 wording.** Group scores are Visual 0.041–0.072 and Early Visual 0.060–0.103: consistent in direction and rough size with the paper's `r ≈ 0.07–0.10`, with Visual lower. VERIFIED means the released scores reproduce from the master CSV (and, for sub-13, from our re-fit).
7. **Qwen-9B layer selection.** All-ROI mean 0.0478 (best on test), 0.0541 (per-subject best layer), 0.0494 (single best layer, neural-ez table), 0.0471 (nested LOSO): different rules, not conflicting measurements.
8. **Failure-aware ordering.** "7/8" is a point-estimate count (Holm-significant: 6/8 vs DDQN, 2/8 vs EfficientZero; round 2 corrects 6/8 to 5/8 vs DDQN, see §9); Qwen-9B (0.98) is no better than EfficientZero (0.96).

---

## 9. Corrections, round 2 (dated 2026-12-08, after the referee pass and reruns)

Evidence: [`audit/reruns/`](audit/reruns/README.md). Full table: [`CORRECTIONS.md`](CORRECTIONS.md). No verdict changed.

1. **Holm:** 16/16 paper-metric differences vs DDQN/EZ are significant after Holm at 0.05 under a participant-preserving bootstrap (largest Holm p 0.0016 at B = 10,000); "p < 0.001" was below the resolution of B = 2,000. Paper metric vs EMPA: 0/8.
2. **Failure-aware counts** (capped EMD, H = 1125): Holm-significant 5/8 vs DDQN (not 6/8), 2/8 vs EZ, 0/8 LRM-closer vs EMPA; EMPA is closer than 6/8 LRMs by point estimate; "7/8" is a point-estimate count only.
3. **Leave-one-out:** the 8-LRM order holds in 31/32 participant drops (sub-01 swaps V4-Flash and Qwen-9B), LRM-vs-reference conclusions in 32/32; on capped EMD dropping sub-02 moves EMPA ahead of Qwen-27B; leave-one-game-cohort-out keeps the order in only 2/12.
4. **V4-Flash pre-resume levels:** 33 doubled / 3 equal / 1 other by discovery steps; 32 / 3 / 2 by total steps.
5. **Full band:** the "reversal" is not a model ranking (Qwen drops 4–9% of TRs; row-matched nuisance-only control, n = 10 of 21: Qwen +0.017 [+0.011, +0.022], GameSummary/EZ/DDQN −0.003/−0.005/−0.007). GameSummary closes 43–44% (not "most") of the Qwen–RL gap; "5–12×" is the EZ ratio.
6. **Wording:** the definitions file is an internal behavioural plan frozen in git before Stage A/B, not an external registration; the 17 items of the consistency check are flagged items (22 of 47 rows flagged), not an error rate.
7. **KM-imputed EMD (H = 4500):** V4-Pro is 0.365, not 0.328; EMPA beats 8/8 LRMs on it, not 7/8.
8. **Released-table discrepancy:** replaces "data-export defect"; the exporter mechanism is a hypothesis.
9. **Fig S23:** we could not reconcile S23 with the Fig 3 EMD.
10. **Modal ledger:** $10.65 + ≈ $2.89 (nuisance control) + $0.28 = $13.82 by per-resource sums; $14.01 metered on the billing summary; $0 billed.
