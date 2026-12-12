# Deep audit of "Reason to Play" (arXiv 2605.08019v1)

> **Corrections (2026-12-08):** this report was corrected after publication: the neural re-fit provenance is now stated precisely (what was re-fitted vs re-analysed from released scores), the EMPA CI uses 18 clusters, V4-Pro's capability rank is 5th of 8 LRMs, the R1 wording, and one unsourced cost were fixed. See `CORRECTIONS.md`.

**Paper:** "Reason to Play: Behavioral and Brain Alignment Between Frontier LRMs and Human Game Learners", arXiv 2605.08019v1, 8 May 2026.
**Code:** github.com/botcs/reason-to-play-src @ `d94b686` (analysis code restored 2026-09-27).
**Data:** HF dataset `csbotos/reason-to-play` @ `0c674c3`.
**Audit date:** 6 Dec 2026. Lead: Lor (Claude Opus 5.5); subagents: Claude Sonnet 5.5, Claude Opus 5.5, Gemini 4 Hydrogen.
**Evidence:** every row cites a script/output under `audit/`, `run/`, or `review/`. Rows marked **[lead-checked]** were re-verified by the lead against the paper text or the primary files. All other rows were reproduced by a subagent's script but not re-run by the lead.

---

## 1. Executive summary

| Conclusion | Status |
|---|---|
| **Behavioural ordering:** LRMs discover game solutions more like humans than deep RL (DDQN, EfficientZero) | **Supported, with one qualification.** On the paper's metric, all 8 LRMs beat both deep-RL agents (16/16 differences significant after Holm at 0.05 under a participant-preserving bootstrap, largest Holm p 0.0016 at B = 10,000). With failures counted (capped EMD, H = 1125) all 8 are closer than DDQN and 7/8 than EfficientZero by point estimate, and the difference is Holm-significant for only 5/8 vs DDQN and 2/8 vs EfficientZero (counts depend on metric, cap and clock): Qwen3.5-9B, which solves only 11% of levels, is no better than EfficientZero (failure-aware EMD 0.98 vs 0.96). |
| LRMs are more human-like than the symbolic EMPA agent ("most LRMs") | **Unsupported (inconclusive).** On the paper's metric with corrected data, 8/8 point estimates are better, but **0/8** are significantly better after correction for multiple comparisons. On capped EMD (H = 1125) **EMPA is closer to humans than 6/8 LRMs by point estimate** (no LRM-closer contrast against EMPA is Holm-significant on any native-clock metric). |
| DeepSeek V4-Pro is the most human-like model; V4-Flash the least | **V4-Flash part falsified** (released-table discrepancy). **V4-Pro part not robust:** 95% rank interval [1, 7]; ranked 8/8 when step clocks are matched. |
| Brain alignment: LRM representations predict human fMRI better than RL agents | **Verified on the paper's metric, but much smaller than it looks.** A Modal re-fit of one participant (sub-13) reproduces the released scores; the Qwen-9B / EfficientZero / DDQN numbers at n = 21, including nested layer selection, are a re-analysis of the authors' released per-layer scores (`master_encoding_data.csv`), not a re-fit. A privileged 75-feature game-state summary, which we did re-fit for all 21 participants, scores 6.6× EfficientZero over all 23 ROIs (5.1–12.1× by group; 9.1× DDQN) and closes about 43–44% of the Qwen–RL gap on the main band; Qwen-9B beats that summary by about 2× (all six ROI groups significant). The apparent reversal on total (band = full) prediction is not a model ranking but a row-set effect: Qwen drops 4–9% of TRs, and against row-matched nuisance-only fits (10 of 21 participants) Qwen gains +0.017 while GameSummary, EZ and DDQN do not. **Reading the advantage as evidence of human-like cognition goes beyond these data** (the paper itself limits the encoding result to representational alignment, §4.2). |
| Reasoning causes the behavioural advantage (action-only ablation) | **Causal claim unsupported.** The ablation changes 7 variables at once, and thinking was *not* switched off for the DeepSeek V4 models. The "uniform collapse" description is **falsified**. |

**Separating old and new findings**
- **Established before this audit:** the Table S0 / §3.1 V4-Flash released-table discrepancy. Discovery steps in the released CSV are exactly double the replay counts for 33 of 37 pre-resume levels, equal for 3, and at another ratio for 1. The released table also merges attempts at the resume level and includes one run twice. The export mechanism remains unconfirmed. The released discovery EMD of 0.65 is 0.33 from the traces.
- **New in this audit:**
  - The discrepancy also reaches §3.2 and Figures S5, S7, S9 and S11. Figure S23's V4-Flash point is probably affected, but this is **unverified** (we could not reconcile S23 with the Fig 3 EMD; see B4).
  - Table S0a solve rates use an undisclosed reached-only macro-average and include levels > 8.
  - The released EfficientZero artifacts contradict the Methods (RGB input, 13-level curriculum, no per-game tuning).
  - The reasoning ablation is confounded, and thinking leaked on V4.
  - The evaluation protocol was not held constant, contrary to §2.
  - The behavioural CIs ignore clustering.
  - Smaller reporting errors (the Plaque Attack 49%, Figure S19, the Figure 5C caption, "> 100,000 reasoning traces", the KM censoring rule, the DDQN mastery rule).

---

## 2. Claim verification matrix

Status key: VERIFIED · FALSIFIED · REPORTING ERROR · METHODOLOGICAL LIMITATION · INCONCLUSIVE · NOT REPRODUCIBLE · NOT TESTED.

### Behaviour and numbers

| ID | Claim (paper) | Source | Original | Reproduced | Status | Conf. | Evidence |
|---|---|---|---|---|---|---|---|
| B1 | Every LRM's discovery EMD is closer to humans than DDQN/EZ | §3.1 p.6, Fig 3 | LRMs 0.28–0.65; DDQN 3.07; EZ 3.22 | From traces: LRMs 0.30–0.41; DDQN 3.39; EZ 3.25; 16/16 significant after Holm at 0.05 (participant-preserving bootstrap; largest Holm p 0.0016 at B = 10,000). Capped EMD H = 1125: 8/8 closer than DDQN, 7/8 than EZ by point estimate (Qwen-9B 0.98 is no better than EZ 0.96); Holm-significant 5/8 vs DDQN, 2/8 vs EZ | VERIFIED (paper metric); METHODOLOGICAL LIMITATION (failure-aware) | High | `run/RESULTS.md`; `audit/behavior-stats/out/inv5_metrics_summary.csv`, `inv6_pairwise_holm.csv` |
| B2 | 7/8 LRMs beat EMPA (0.49) | §3.1 | 7/8 | 8/8 point estimates; 0/8 significant (Holm); capped EMD H = 1125: EMPA closer than 6/8 by point estimate (0/8 LRM-closer significant) | INCONCLUSIVE (not supported) | High | `audit/reruns/stats/out/headline_contrasts_schemeA.csv` |
| B3 | V4-Flash discovery EMD 0.65, least human-like | §3.1, Fig 3, S7, S0a | 0.65 | 0.331 [0.14, 0.77] from traces; paper cells reproduce from the discrepant released CSV | **FALSIFIED** [lead-checked] | High | `review/check_lrm_steps.py`, `review/check_audit_claims.py` |
| B4 | V4-Flash discrepancy is limited to Table S0 | — | — | Also §3.2 exec EMD (0.96 → 0.63), Fig S5 (60 → 59%), S9, S11. **Fig S23: not verified.** S23 plots V4-Flash at x = 0.646, which is 1/(1+EMD) with EMD = 0.549, not the Fig 3 value 0.647 (that would give x = 0.607). Most other S23 points also differ from their Fig 3 EMDs, so we could not reconcile S23 with the Fig 3 EMD. V4-Flash is the leftmost LRM there, which would fit an inflated value, but we cannot confirm it. With the rebuilt Fig 3 EMD (0.331) the point would sit at x = 0.751 (illustration only) | FALSIFIED (spread to §3.2, S5, S9, S11); S23 UNVERIFIED | High | `audit/numerics/06_extract_pdf_figure_coords.py`, `06b_s23_implied_emd.py` (+ `.log`), `05_audit_paper_sweep.log` |
| B5 | Discrepancy absent in other models/conditions | §3, C.4 | — | 0/84 other copied-reasoning runs, 0/96 action-only, 0/1 minimal affected (only resumed V4-Flash runs) | VERIFIED | High | `audit/numerics/lrm_all_conditions_compare.csv` |
| B6 | V4-Pro most human-like | §3.1, Fig 3 | rank 1 | rank 1 (CI [1, 7]); 8/8 with matched engine frames; 7th of 8 LRMs uncensored (`EMD_noCens`, rebuilt traces); loses #1 when chase, lemmings or plaque attack is dropped | INCONCLUSIVE (not robust) | High | `audit/behavior-stats/out/inv5_bootstrap_ranks.csv`, `inv6_leave_one_game_out.csv` |
| N1 | Humans solve 1303/1728 (75%) | §3 p.5 | 75% | 1303/1728 = 75.4% (1303/1713 = 76.1% over played levels; 15 cells missing for sub-09/sub-11) | VERIFIED | High | `audit/numerics/03_audit_human_inventory.log` |
| N2 | Human per-game range "49% on Plaque Attack to 93% on Zelda" | §3 p.5 (l.380) | 49% Plaque Attack | Plaque Attack 88.9%; lowest is Chase 50.7% | REPORTING ERROR [lead-checked text] | High | `audit/numerics/02_audit_success_rates.log` |
| N3 | LRM solve rates 11/55/59/65% (9B/397B/Flash/V3.2) | §3.3 p.6 | as stated | 11.1/54.6/59.3/64.8% (solved / all available levels) | VERIFIED | High | `audit/numerics/solve_rates_all_definitions.csv` |
| N4 | Table S0a solve rates (9B 50%, Pro 85%, V3.2 87%, Flash 82%) | Table S0a p.31 | as stated | Reproduced to the integer only as macro-7 over *reached* levels, uncensored, levels > 8 kept; definition not stated | REPORTING ERROR | High | same |
| N5 | Table S0a EZ 80%/173, Human 76%/73 | Table S0a | as stated | Include EZ warm-up levels 9–12 (Avoid George has no eval levels) and human vgfmri3 levels 9–11; levels 0–8: EZ 72.5%, Human 76.9% | REPORTING ERROR | High | same |
| N6 | Table S0a "EMPA 2.0" 54%/312 | Table S0a | as stated | EMPA 2.0 not released; EMPA1 gives 63%/151 | NOT REPRODUCIBLE | High | same |
| N7 | DDQN 225/792 (28%), EMD 3.07 | §3.1, §3.3 | as stated | Matches sampled W&B rows (32,818 eps); full history (170,546 eps): 294/792 (37%), EMD 3.39 | REPORTING ERROR (input undisclosed) | High | `audit/numerics/05_audit_paper_sweep.log` |
| N8 | Table S0b: 32 subj × 9 levels; 1,857 pairs; Bait 312 | Table S0b p.35 | as stated | 1,857 = 1,713 (levels 0–8) + 144 (vgfmri3 levels 9–11); Bait 312 = 288 + 24 | REPORTING ERROR | High | `audit/numerics/table_s0b_reconstructed.csv` |
| N9 | Execution medians: LRMs 45–88 | §3.2 | 45–88 | 44.5–63; 88 not reproduced under any variant | REPORTING ERROR | Med | `audit/numerics/execution_variants.csv` |
| N10 | EMD is computed "between KDEs" | Fig 3 caption | KDE | Empirical W1 on log1p samples (`plots.py:1255 (_emd_inset)`) | REPORTING ERROR | High | `upstream/analysis/behavioral/plots.py` |
| N11 | Fig S8 10^0 spike = single-keypress wins | Fig S8 | — | 281 zero-keypress episodes (139 wins; 134 from sub-01, field unpopulated) clamped 0 → 1 | REPORTING ERROR | High | `review/check_human_steps.py` |
| N12 | At 1,600 steps LRMs reach "4–6 levels" | C.2, Figs S10–S11 | 4–6 | 4/8 LRMs < 4 (0.67–3.17); figure labels multiply levels by 100 (`plots.py:224`) | REPORTING ERROR | High | `review/check_audit_claims_output.txt` |
| N13 | Analyses restricted to 4 games | B.1 p.14 | 4 games | Code and §3 use 12 game-cohorts (7 games); the 4-game subset changes the #1 LRM to Qwen-122B | REPORTING ERROR | High | `audit/behavior-stats/out/inv6_aggregations.csv` |
| N14 | KM curves (Figs S4–S5) use standard right-censoring | C.1 | standard KM | `fix_censoring()` moves censored times to ≥ max event + 1, so the curve becomes P(win ≤ t) with failures at ∞ | REPORTING ERROR [lead-checked code] | High | `upstream/analysis/behavioral/plots.py:589` |
| N15 | Evaluation protocol held constant across LRMs ("holding the evaluation protocol constant") | §2 p.3 (l.178) | constant | max_tokens ∈ {4k, 8k, 16k, 32k, 65k}; API budgets $45–$360 or none; 9 git hashes; 12/12 Qwen-9B runs never completed (8 with a recorded crash reason); 11/12 V4-Pro runs never completed (4 with a recorded crash reason); 11/12 V4-Flash runs resumed | **FALSIFIED** (descriptive) [lead-checked] | High | `audit/ablation-claims/lrm_runs_summary.csv` |
| N16 | DDQN advances on mastery or 100k updates | B.3 | mastery or budget | Released `player.py` advances only on the step budget; DDQN data cover vgfmri4 only | REPORTING ERROR (released code) | Med | `upstream/agents/ddqn/player.py:~300` |
| S1 | Behavioural differences are statistically established | §3 | no CIs given | i.i.d. CIs are 1.4–2.5× too narrow vs cluster bootstrap; DDQN trajectory SEM 4× too small; 0/28 LRM–LRM pairs differ | METHODOLOGICAL LIMITATION | High | `audit/behavior-stats/out/inv6_pseudoreplication_cis.csv` |

### Reasoning ablation

| ID | Claim | Source | Original | Reproduced | Status | Conf. | Evidence |
|---|---|---|---|---|---|---|---|
| A1 | Conditions "differ only in what appears in the assistant message"; action-only disables reasoning | §2.4 p.4 | one variable | 7 variables differ: thinking flag, prior reasoning in context, system prompt, history truncation, token/API budgets, crash rates, code versions | METHODOLOGICAL LIMITATION | High | `audit/ablation-claims/FINDINGS.md` |
| A2 | Thinking disabled in action-only | §2.4, C.4 | 0 reasoning | V4-Flash 5.1M and V4-Pro 11.4M reasoning tokens in action-only runs (19–26% of steps) | REPORTING ERROR [lead-checked] | High | `audit/ablation-claims/lrm_runs_summary.csv` |
| A3 | "Dramatic and uniform collapse" without reasoning | C.4, Fig S16 | uniform | Qwen-9B improves (11.1 → 15.7%); action-only ≥ copied-reasoning on 31/96 model × game pairs | **FALSIFIED** | High | `audit/ablation-claims/ablation_metrics.csv` |
| A4 | No action-only model > 50% on any game-cohort pair | C.4 p.29 | ≤ 50% | V4-Pro, Zelda vgfmri4: 5/9 = 55.6% | REPORTING ERROR [lead-checked] | High | `audit/numerics/05_audit_paper_sweep.log` |
| A5 | > 100,000 reasoning traces | §1 p.3 | > 100k | 162,873 decisions in total (committed run summary), of which 70,023 copied-reasoning | REPORTING ERROR | High | `audit/ablation-claims/lrm_runs_summary.csv` (sum of `n_decisions`) |
| A6 | Causal role of reasoning content vs history vs compute | §2.4, C.4 | reasoning | 2×2 designed, not run (user decision) | NOT TESTED | — | `audit/ablation-claims/factorial_cost_estimates.csv` |

### EfficientZero and neural

| ID | Claim | Source | Original | Reproduced | Status | Conf. | Evidence |
|---|---|---|---|---|---|---|---|
| E1 | EZ ingests per-sprite binary channels (same as DDQN) | B.4 p.18 | binary channels | All 6 released Train.logs: RGB `obs_shape [3, 96, 96]`, `gray_scale False` | REPORTING ERROR / NOT REPRODUCIBLE (paper-era ckpt unknown) [lead-checked] | High | `audit/neural-ez/ez_ddqn_architecture.json` |
| E2 | 12-level EZ curriculum (3 warm-up levels) | B.4 | 12 levels | Train.log: `[9, 10, 11, 12, 0..8]` = 13 levels [lead-checked]; warm-up counts 1–4 per game | REPORTING ERROR | High | same |
| E3 | Per-game 256-config Hyperband sweep | B.4 | tuned per game | 6 released ckpts share identical hyperparameters; 0/6 vgfmri3 EZ ckpts and 11/12 DDQN ckpts missing | NOT REPRODUCIBLE (contradicted by released artifacts) | High | same |
| E4 | 11 EZ layer labels map to network modules | §4, Fig 5A | implicit | Modal re-fit of one participant (sub-13 pilot): hooks 3, 5, 8 uniquely match master `layer_idx` 3, 5, 8 (r = 0.93–0.98 across ROIs) | VERIFIED (sampled hooks) | Med | `audit/refit/results/pilot_ez_hook_matching.csv` |
| E5 | Sole DDQN ckpt matches the analysed DDQN | — | — | Released ckpt architecture matches neither `GridDQN` nor `DQN` | NOT REPRODUCIBLE | Med | same |
| R1 | LRMs r ≈ 0.07–0.10 (visual); EZ < 0.015; 35B best | §4.1, Fig 5A–B | as stated | Our group scores (best layer per model, from the released master CSV): Visual 0.041–0.072, Early Visual 0.060–0.103; EZ group max 0.0128. The paper's "≈ 0.07–0.10" is consistent in direction and rough size, but our Visual values are lower | VERIFIED (released scores reproduce from the master CSV and, for sub-13, from our re-fit; this does not mean the paper's numeric range matches in every group) | High | `audit/neural-ez/headline_group_scores.csv` |
| R2 | Trained LRMs 6.4–6.9× above random init (t > 14) | Intro, C.7.3 | as stated | 6.61–7.06×, t = 15.6–16.9 (band = main; 1.5–1.7× for band = full) | VERIFIED (metric caveat) | High | `audit/neural-ez/deep_checks.py` |
| R3 | Temporal-order shuffles reduce encoding | §4.2, Fig 5C | drop | Confirmed for Qwen-9B L16 | VERIFIED | High | `audit/neural-ez/controls_summary.csv` |
| R4 | Fig 5C controls on Qwen3.5-35B-A3B's best layer | Fig 5 caption | 35B | Data and axis labels are Qwen3.5-9B L16; no 35B shuffles exist | REPORTING ERROR | High | same |
| R5 | EZ per-ROI r < 0.01 everywhere | Fig S19 | < 0.01 | 12/23 ROIs > 0.01 (max 0.0216 CUN) per subject; 3/23 at group level | REPORTING ERROR | High | `audit/neural-ez/verify_paper_numbers_and_ci.py` |
| R6 | Best layer chosen without test leakage; equal dimensionality | B.6, §4 | CV; equal dims | `plots.py` selects best layer on test scores; EZ FC layers skip PCA (≤ 128 vs 928 features). Nested selection (computed from the authors' released per-layer scores, not re-fitted) changes Qwen-9B by ≤ 0.002 r (all ROIs 0.0478 → 0.0471, LOSO), so the LRM advantage over RL survives. Qwen-9B mean r over all ROIs depends on the selection rule: 0.0478 best-on-test (`refit/full_group_summary.csv`, n = 21), 0.0541 per-subject best layer (same file, `per_subj_best`), 0.0494 single best layer over all subjects × partitions (`neural-ez/FINDINGS.md` §3.2 `best_all`, 0.04936); these are different rules, not conflicting measurements | METHODOLOGICAL LIMITATION (small effect) | High | `audit/neural-ez/layer_selection_sensitivity.csv`, `audit/refit/results/full_group_summary.csv` |
| R7 | LRM representations predict brain activity "an order of magnitude better" than RL agents, supporting LRMs as "compelling computational accounts" of human learning (the paper itself says the encoding reflects representational alignment, not higher-order processes, §4.2, and lists the missing noise ceiling as a caveat, §5) | Abstract, §4.1, §5 | order of magnitude | n = 21: a 75-dim game-state summary (no neural network; **re-fitted by us** for all 21 participants) scores 6.6× EZ and 9.1× DDQN over all 23 ROIs (5.1–12.1× EZ by group), closing 43–44% of the Qwen–RL gap on the paper's band = main score; the Qwen-9B / EZ / DDQN scores in this comparison are the **authors' released per-layer scores (re-analysed, not re-fitted)**. Qwen-9B still beats the summary in all 6 ROI groups (all 23 ROIs 0.047 vs 0.022, Δ +0.025 [0.021, 0.029]) and has a positive unique band score in a joint fit (**re-fitted**, n = 17). The band = full numbers (GameSummary + nuisance 0.066, EZ + nuisance 0.064, Qwen-9B + nuisance 0.048) are **not a model ranking**: Qwen drops 4–9% of TRs, nuisance-only r falls from 0.070 to 0.031 on its rows, and against row-matched nuisance-only fits (new fits, 10 of 21 participants) Qwen + nuisance is +0.017 [+0.011, +0.022] above its own, GameSummary/EZ/DDQN −0.003/−0.005/−0.007 (`audit/reruns/neural/NUISANCE_CONTROL.md`; score definitions in `EQUATIONS.md`; scores and score deltas are not nuisance-controlled). No noise ceiling; passive forward passes; Qwen vs DeepSeek confounded with action compression | METHODOLOGICAL LIMITATION (overclaim) | High | `audit/refit/FINDINGS.md`, `audit/refit/results/full_pairwise_comparisons.csv` |
| R8 | vgfmri3 ≈ vgfmri4 encoding (Fig S24) | Fig S24 | n.s. | No sub-01..11 rows in master CSV | NOT REPRODUCIBLE | High | `audit/neural-ez/master_csv_summary.json` |
| M1 | Only 2 missing headline cells | release docs | 2 | 2 confirmed; plus undisclosed V4-Flash sub-14 gap (2/6 games, 33% of TRs zero-filled); Qwen-27B 'sugorc' stops at L32/64; rankings unchanged when excluded | REPORTING ERROR (minor) | High | `audit/neural-ez/alignment_coverage_summary.csv` |
| M2 | Neural results reproduce from raw BOLD + features | — | — | Modal re-fit of sub-13 (15 fits) reproduces master per-ROI r for Qwen-9B (r = 0.993–0.997 across ROIs), EZ (0.93–0.98), HRR (0.95), DDQN (0.69–0.98). Re-fitted beyond sub-13: only the game-state baseline (n = 21) and the joint model (n = 17); no Qwen/EZ/DDQN/HRR model was re-fitted for any other participant. Full 21 × 52-layer re-fit not run (~$210) | VERIFIED (1 subject); NOT TESTED (all) | Med | `audit/refit/results/pilot_vs_master.csv` |

---

## 3. Confirmed errors (with effect)

1. **V4-Flash released-table discrepancy** (B3, B4).
   - **Correct values:** EMD 0.33, not 0.65. All 8 LRMs are below EMPA on point estimates.
   - **Verified by:** two independent scripts (`review/check_lrm_steps.py`, `audit/numerics/01_*`).
   - **Effect on conclusions:** it removes "V4-Flash least human-like" and alters Figs 3, S5, S7, S9, S11 and Table S0a (Fig S23 is probably affected too but could not be verified). It does not change B1.
2. **Table S0a definitions** (N4, N5).
   - **The problem:** reached-only macro averages, with levels > 8 included.
   - **Correct values:** 0–8 available-level rates in `audit/numerics/solve_rates_all_definitions.csv`.
   - **Effect on conclusions:** V4-Pro moves from "2nd most capable" (85%) to 5th of 8 LRMs (41%; 6th if EMPA is counted; `solve_rates_all_definitions.csv`). The capability narrative in §3.3 should use one definition.
3. **Protocol not constant** (N15).
   - **Effect on conclusions:** cross-model comparisons of capability and discovery are partly confounded with budgets and crashes. This affects B6 and A3 most.
4. **Thinking leaked in V4 action-only runs** (A2).
   - **Effect on conclusions:** the V4 half of the ablation does not test what it says.
5. **"Uniform collapse"** (A3).
   - **Effect on conclusions:** wrong as stated. A typical drop exists for most models, but not for all.
6. **EfficientZero Methods vs released artifacts** (E1–E3).
   - **Effect on conclusions:** the "same perceptual input as DDQN" fairness argument cannot be confirmed from the release.
7. **Smaller reporting errors:** N2, N7, N8, N9, N10, N11, N12, N13, N14, N16, A4, A5, R4, R5, M1.
   - **Effect on conclusions:** none on the main conclusions individually.

## 4. Methodological weaknesses (substantiated, not falsifications)

- **Survivorship in the discovery EMD.** Only solved levels enter, so low-success agents can look human-like. Qwen-9B solves 11% but ranks #2/11; with failures counted it falls to #10/11.
- **Pseudoreplication.** Episodes are pooled across participants and runs. The paper gives no CIs, and cluster-correct CIs are 1.4–2.5× wider.
- **Incommensurable clocks.**
  - Humans are measured in keypress frames, LRMs in decisions (4 frames each), and RL agents in environment steps.
  - Matching the clocks reorders the LRMs (Kendall τ = −0.64 vs the paper's ranking).
  - LRM pretraining and inference compute are not counted in any learning-efficiency comparison.
- **Confounded reasoning ablation** (A1).
- **Neural protocol.**
  - The best layer is selected on test scores.
  - There is no noise ceiling and there are no simple feature baselines.
  - Model family is confounded with action compression.
  - Predictive alignment is presented as cognitive similarity.

## 5. Statistical reanalysis (key numbers)

Cluster bootstrap with B = 2,000 (clusters: participants, runs, game-cohorts). Full table: `audit/behavior-stats/FINDINGS.md` §2.

| Agent | EMD (paper metric, traces) | EMD, failure-aware (cap 1,125) | P(win ≤ 1,125) |
|---|---|---|---|
| Human | — | — | 0.41 |
| V4-Pro | 0.30 [0.13, 0.64] | 0.13 [0.09, 0.76] | 0.41 |
| Qwen-27B | 0.41 | 0.24 | 0.47 |
| EMPA | 0.51 [0.22, 0.95] | 0.24 [0.13, 0.77] | 0.51 |
| Qwen-122B / 35B / 397B | 0.34 / 0.40 / 0.38 | 0.31 / 0.31 / 0.42 | 0.35 / 0.35 / 0.55 |
| V4-Flash | 0.33 | 0.53 | 0.59 |
| V3.2 | 0.37 | 0.68 | 0.65 |
| EZ (+warm-up) | 3.25 | 0.96 | 0.19 |
| Qwen-9B | 0.31 | 0.98 | 0.11 |
| DDQN | 3.39 | 1.17 | 0.11 |

- **Rank stability:** LRM rankings are unstable across metrics and clocks. The Kendall τ of −0.64 (p = 0.031) is the clock change alone (paper metric on the engine-frame clock); failure-aware native-clock variants give τ between −0.29 and 0 (none significant, all p ≥ 0.39; `reruns/stats/NOTES.md` §5). The earlier "−0.64 to −0.14" mixed the two.
- **Leave-one-out:**
  - Leave-one-game-out keeps 8/8 LRMs below EMPA on point estimates but moves the #1 model.
  - Leave-one-participant-out (32 drops): the paper-metric 8-LRM order is unchanged in 31/32 (sub-01 swaps V4-Flash and Qwen-9B); every LRM-vs-reference conclusion holds in 32/32. On capped EMD H = 1125, dropping sub-02 moves EMPA ahead of Qwen-27B. Leave-one-game-cohort-out keeps the 8-LRM order in only 2/12 (all 8 LRMs still closer than DDQN, EZ and EMPA in 12/12). (The earlier "changes nothing" was false; `reruns/stats/NOTES.md` §3.)
- **Weighting and exclusions:**
  - Equal weight per participant shifts EMDs by about 0.05; LRM-vs-reference conclusions unchanged.
  - Dropping zero-keypress episodes lowers EMDs by about 0.10–0.13.

## 6. Reproducibility report

- **Environment:** Python 3.12 venv `run/.venv` (pip freeze in `space/requirements.txt`). Upstream installed with `[analysis]`; CPU-only sandbox (2 vCPU, 3 GB RAM).
- **Data downloaded:** `behavior/`, `results/behavioral/`, `checkpoints/`, `results/neural/master_encoding_data.csv`, the manifest, and a few small per-subject alignment files (about 2.2 GB in total, at pinned revision `0c674c3`).
- **Commands:** `run/COMMANDS.md` and `audit/*/COMMANDS.md`. Logs (including OOM failures and retries) are in `run/logs/` and `audit/*/`.
- **Random seeds:** bootstrap seeds are recorded in the scripts.
- **Re-run:** `space/reproduce.sh` regenerates the behavioural numbers.
- **Modal re-fit (6 Dec 2026):** 52 GPU fits = 15 (sub-13 pilot: 11 model fits + 4 simple baselines) + 20 (game-state baseline, remaining participants) + 17 (joint model, sub-12..28) (A10G, upstream `GroupRidgeCV`, `--max-level 8 --include-nuisance-bands --seed 23`). Spend about $10.65: the per-resource billing report sums to $10.65 (`audit/refit/COST.md`) and Modal's billing summary read $10.65 before the later behavioural re-run (`space/modal_run/COST.md`). The re-fit subagent's own log records $11.20 from a billing summary, which the later readings do not reproduce (unexplained; an upper bound). The behavioural re-run added ≈ $0.28 (itemised), for $10.94 metered on the billing summary that day. Round 2 (2026-12-08): a row-matched nuisance-only control (20 fits, 10 participants) added ≈ $2.89 per resource (billing-summary delta $3.08); total metered $14.01 on the billing summary (13.92 apps + 0.09 egress; per-resource sums 10.65 + 2.89 + 0.28 = 13.82), $0 billed. All covered by credits ($0 billed). No apps or volumes left. Scripts: `audit/refit/scripts/`; cost log: `audit/refit/COST.md`.
- **Not executed:** full 21-subject × 52-layer re-fit (~$210), LRM gameplay, RL training.

## 7. Newly discovered issues outside the original list

- **Figure S23** (V4-Flash at x = 0.646, implied EMD 0.549) does not use the Fig 3 EMD (0.647) and most of its points differ from their Fig 3 values, so we could not reconcile it with the Fig 3 EMD. Whether its V4-Flash point inherits the released-table discrepancy is unverified (`06b_s23_implied_emd.py`).
- **Figure 5A code lists DeepSeek V3.2** where the figure shows V4-Pro (`analysis/neural/plots.py:83`).
- **The promised appendix of behavioural suggestion-level ablations is absent.** §4.2 omits the oracle condition plotted in Fig S25.
- **The KM censoring rewrite** (N14).
- **The DDQN advancement rule** (N16).
- **83 prompted-rationale rows** in the retained CSV have no released replays.
- **V4-Flash sub-14 neural gap** (M1).
- **One release bug in our own pipeline**, found and fixed by the behaviour-stats audit: `run/scripts/analyze.py` grouped EMPA by 3 trial IDs instead of 18 (game, cohort, trial) instances, so earlier EMPA CIs were too narrow (3-cluster CI [0.307, 0.839] instead of the corrected 18-cluster CI [0.22, 0.95]). EMPA point estimates are unaffected. The bootstrap files shipped under `results/` are corrected for the rebuilt-table EMPA row only (see `CORRECTIONS.md`); the released-table EMPA CI [0.31, 0.78] is still the 3-cluster value and has no corrected counterpart.

## 8. Scientific impact assessment

| Finding | Impact class |
|---|---|
| V4-Flash released-table discrepancy (B3, B4) | **Specific central claim falsified** (V4-Flash ranking and numbers); main ordering intact |
| "Most LRMs beat EMPA" (B2) | **Major conclusion weakened** (not supported statistically; reversed under failure-aware metrics) |
| V4-Pro most human-like (B6) | Major conclusion weakened |
| Reasoning ablation (A1–A3) | **Major conclusion weakened** (causal claim unsupported; uniform collapse falsified) |
| Brain prediction as evidence for human-like cognition (R6, R7) | Substantial methodological concern (predictive result stands) |
| Protocol not constant (N15) | Substantial methodological concern |
| EZ Methods vs artifacts (E1–E3) | Substantial methodological concern / reproducibility |
| Table S0a/S0b definitions (N4, N5, N8) | Localized result correction |
| N2, N7, N9–N14, N16, A4, A5, R4, R5, M1 | Minor reporting issues |
| LRMs vs deep RL ordering (B1) | Verified (qualified for Qwen-9B under failure-aware metrics) |

## 9. Recommended verdict for the challenge

**Verdict: FALSIFIED, partial and precisely scoped.** The organizers' card claim (Table S0) contains V4-Flash results that come from a released-table discrepancy and do not hold on the released traces. The principal behavioural ordering (LRMs over deep RL) is verified.

- **Is the Table S0 V4-Flash result falsified?** Yes (B3, B4).
- **Are additional numerical results falsified?** Yes, as statements:
  - "uniform collapse" (A3)
  - "holding the evaluation protocol constant" (N15)
  - Several numbers are reporting errors: N2, N4–N9, N12, A4, A5, R4, R5.
- **Does the principal behavioural ordering remain supported?** Yes on the paper's metric. With failures counted (capped EMD H = 1125) all 8 LRMs are closer than DDQN and 7/8 than EZ by point estimate (Holm-significant 5/8 vs DDQN, 2/8 vs EZ), and Qwen-9B is no better than EZ.
- **Does the brain-alignment conclusion remain supported?** The predictive advantage does on the paper's metric, including against a simple game-state baseline (Qwen-9B ≈ 2× the baseline), but a privileged simple baseline closes about 43–44% of the gap to the RL agents, and the apparent reversal on total prediction is a row-set effect, not a model ranking. The step from better prediction to human-like cognition does not follow from the encoding evidence (the paper itself limits it to representational alignment, §4.2).
- **Are any causal conclusions about reasoning unsupported?** Yes. The ablation is confounded, and the V4 models kept thinking.
- **Which claims are conclusively falsified?**
  - the V4-Flash EMD, ranking and Table S0a cells
  - "dramatic and uniform collapse"
  - "holding the evaluation protocol constant"
- **What remains uncertain?**
  - LRM vs EMPA
  - V4-Pro's rank
  - whether Figure S23's V4-Flash point inherits the released-table discrepancy (we could not reconcile S23 with the Fig 3 EMD)
  - whether the paper-era EZ was trained as described
  - neural results under a full re-fit with simple baselines
  - the causal role of reasoning content vs history vs compute

## 10. Follow-up experiments (ranked)

| Rank | Experiment | Resolves | Cost | Needs | Expected impact |
|---|---|---|---|---|---|
| 1 | Authors confirm the V4-Flash export path and EZ paper-era configs/checkpoints | B3 cause; E1–E3 | $0 | Author contact | Settles the provenance questions |
| 2 | ~~Targeted fMRI re-fit with simple baselines and nested layer selection~~ **Done 6 Dec 2026** (see R6, R7, E4, M2). Remaining: pixel and BoW baselines at n = 21, joint model for all 21 subjects, a noise ceiling | R7 | ~$5–15 on Modal | Modal | Medium |
| 3 | 2×2 reasoning factorial pilot (DeepSeek V3.2, 3 games × 2 seeds × 4 cells) | A1, A6 | ~$65–90 (OpenRouter list prices, 6 Dec 2026) | OpenRouter key | High for the causal claim |
| 4 | Re-run LRMs with a uniform protocol (fixed max_tokens, budget, no resumes) on the 3 most affected models | N15, B6 | Not estimated. Scale from the original runs' own cost records (`behavior-stats/out/inv4_lrm_run_metadata.csv`, `ablation-claims/lrm_runs_summary.csv`): all LRM replays sum to ≈ $2.1k (header totals) or ≈ $3.2k (per-step sums); copied-reasoning per-step sums: V4-Pro $1,174, V4-Flash $207, Qwen-9B $11. `behavior-stats/FINDINGS.md` gives ~$1.5–2k for a harmonised re-run of all LRMs. An earlier "~$150–400" figure in this row was unsourced and is withdrawn | OpenRouter key | Medium |
| 5 | Full fMRI re-fit, all 7 LRMs + baselines | M2 | ~140 GB; 12–30 GPU-h (≈ $32–81 on Modal) | GPU VM | Medium |
| 6 | Full 2×2 with 24 runs/cell | A6 | ~$600–800 | OpenRouter key | High, but expensive |
