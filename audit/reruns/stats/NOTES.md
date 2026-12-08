# reruns/stats — crossed bootstrap, failure-aware grid, leave-one-out, V4-Flash level counts, Kendall tau

Everything here is reproducible with `./run_all.sh` (≈25 min on 2 CPUs; Python = `~/work/rtp-repro/run/.venv/bin/python`).
Inputs: `~/work/rtp-repro/run/out/episodes_rebuilt_ez_warmup.csv` (rebuilt table with EZ warm-up rows), `~/work/rtp-repro/space/results/v4_flash_level_comparison.csv`;
the audit2 outputs are used only for validation/comparison (read-only). No paid APIs. Draw files (`cache/`, ~35 MB) are git-ignored; CSVs in `out/` are committed.

| step | script | main outputs (`out/`) |
|---|---|---|
| slot table + all point estimates + validation | `01_point_estimates.py`, `rtp_lib.py` | `slots.csv`, `point_estimates.csv`, `validation_vs_audit2.csv`, `slot_status_counts.csv` |
| KM round-off check of audit2 | `01b_kmimp_roundoff_check.py` | `kmimp_roundoff_check.csv` |
| bootstrap draws | `02_bootstrap.py` | `cache/draws_*.npz` (not committed) |
| leave-one-out | `03_leave_one_out.py` | `loo_{participant,gamecohort,game}_{summary,metrics,reversals}.csv`, `loo_full_reference.csv` |
| V4-Flash levels | `04_v4flash_levels.py` | `v4flash_summary_table.csv`, `v4flash_preresume_classification.csv`, `v4flash_at_resume_levels.csv` |
| inference | `05_inference.py` | `headline_contrasts_schemeA.csv`, `contrasts_grid_schemeA.csv`, `counts_grid_schemeA.csv`, `agent_cis_schemeA_B10000.csv`, `compare_with_old_inv6.csv`, `kendall_tau_vs_paper_metric.csv`, sensitivity-scheme files |
| grid tables | `06_grid_tables.py` | `grid_agent_table.csv`, `grid_counts_table.{csv,md}`, `grid_counts_pivot.csv` |

**Validation.** `rtp_lib.py` re-implements the blocked-curriculum slot logic of audit2 `inv5` (2 consecutive wins to master a level; every later level is censored). Point estimates match audit2 to ≤3.6e-15 for EMD_PC, EMD_cens_{300,1125,1600,4500}, P(win≤H), RMST_log1p, |RMST gap| and the engine-frame EMD (inv4), for all 11 agents (`validation_vs_audit2.csv`). One exception, an audit2 bug: see "Old numbers that were wrong".

## 1. Crossed (participant-preserving) bootstrap — exact scheme

Scheme **A** (primary, full grid, B=10000; "B=2000" = the first 2000 draws of the same stream, draw *b* has its own `SeedSequence([20261208, 1, b])`):
* Humans: the 32 participants are resampled **once per draw** with replacement. A drawn participant carries all of his/her game-cohort slots (6 games each; 11 in vgfmri3, 21 in vgfmri4), so repeated-measures dependence across games is kept, and **the same drawn participants serve every agent and every comparison in that draw** (human-side quantities are computed once per draw).
* Agents, independently of one another (inv5 design A): each LRM — its 12 game-cohort units (1 run each); EZ+warmup — 12 game-cohort units (1 run each); DDQN — 88 runs; EMPA — 18 instances (game|cohort|trial). All draws usable (0 NaN).
* Humans and agents are correlated only through the shared human draw; LRM and reference are independent given the humans.
Sensitivity schemes (headline metrics only, B=10000): **A_strat** = participants resampled within cohort (11 + 21); **B** = fully crossed participants × game-cohorts: the 12 game-cohorts are resampled once per draw and shared by humans and agents (human weight = participant count × cell count; agent runs resampled within a cell, × cell count); 9997/10000 draws usable (DDQN has 6 games only, so a draw can miss all of them).
p-value: `p_one=(1+#{draws on the opposite side of 0 from the point difference, ties counted})/(n+1)`; `p=min(1,2·p_one)` (the "min of both sides" variant is also stored, `p_raw_minside`; differs in 2/48 headline rows). Holm step-down within each **family = 8 LRMs for one reference agent and one metric**. 95% CI = percentile. Resolution: smallest p is 2/10001 = 2e-4 (Holm ×8 = 1.6e-3); at B=2000 2/2001, Holm 8e-3, so "p<0.001" is not supportable at B=2000; at B=10000 the best statement is "p_Holm ≤ 0.0016".
Metric definitions (log1p, as in the paper): paper metric `EMD_PC` = W1 of log1p(discovery steps) over solved slots only (blocked censoring); capped EMD at H = W1 of log1p(min(t,H)) where **every non-solved slot (unsolved, blocked, absent) is placed at H** for both humans and agents.

**Headline (B=10000; `headline_contrasts_schemeA.csv`, per-LRM diff/CI/p/Holm).** Difference = LRM − reference (negative = LRM closer to humans).

| metric | reference | LRMs closer (point) | Holm-significant (α=0.05) | max Holm p | CI excludes 0 |
|---|---|---|---|---|---|
| paper EMD_PC | DDQN | 8/8 | **8/8** | 0.0016 | 8/8 |
| paper EMD_PC | EZ+warmup | 8/8 | **8/8** | 0.0016 | 8/8 |
| paper EMD_PC | EMPA | 8/8 | **0/8** (min raw p 0.156) | 1.0 | 0/8 |
| capped EMD H=1125 | DDQN | 8/8 | **5/8** (V4-Pro, 27B, 35B, 122B, 397B; V4-Flash Holm p=0.093, 9B 0.094, V3.2 0.102) | 0.102 | 7/8 |
| capped EMD H=1125 | EZ+warmup | 7/8 (Qwen-9B not closer: +0.020) | **2/8** (35B p_H=0.013, 122B 0.020) | 0.93 | 4/8 |
| capped EMD H=1125 | EMPA | **2/8** (V4-Pro, Qwen-27B) | **0/8** LRM-closer; EMPA closer in 6/8 by point, nominally (unadjusted) significant only for Qwen-9B (raw 0.020, Holm 0.16) | 1.0 | 0/8 LRM-closer, 1 ref-closer |

* **16/16 paper-metric contrasts (8 LRMs × {DDQN, EZ}) survive Holm at 0.05 under the crossed bootstrap** (B=2000: max Holm p 0.008; B=10000: 0.0016), also under A_strat and B. The old "p_Holm<0.001" is a resolution artefact; say "16/16 at 0.05, all bootstrap differences the same sign, min raw p 2e-4 at B=10000".
* **Failure-aware H=1125: old inv6 gave 6/8 vs DDQN and 2/8 vs EZ; the crossed bootstrap gives 5/8 vs DDQN (V4-Flash drops out: raw p 0.031, Holm 0.093; old 0.008/0.032) and 2/8 vs EZ.** 0/8 vs EMPA unchanged. Scheme B: 4/8 vs DDQN, 2/8 vs EZ, 0/8 vs EMPA; A_strat: 5/8, 2/8, 0/8 (`counts_headline_sensitivity_schemes.csv`).
* Old-vs-new per LRM (diff, CI, p, Holm): `compare_with_old_inv6.csv`. Old inv6 resampled 12 game-cohorts jointly but drew humans **independently within each game-cohort** (verified in `inv6_robustness.py`: `rng2.integers(0, len(lst_p), …)` per cell), i.e. it did not keep participants across games, despite the comment; it also gave p=0.000 from uncorrected sign tails.
* Limitations (state in the paper): each LRM/EZ has **one fixed-seed run per game-cohort** so the CIs describe sampling of tasks/runs-present and humans, not rerun variability of the models; only 12 game-cohorts (7 games; the same game recurs in two cohorts) and 18 EMPA instances (1–2 per cell); Qwen-9B has 12 solved slots; DDQN has 6 games (vgfmri4 only); participants are nested in cohorts (A_strat covers this); percentile CIs with few clusters are anti-conservative for some quantities; the Holm family is the 8 LRMs per reference, not the 48 contrasts.

## 2. Failure-aware grid (`grid_agent_table.csv`, `grid_counts_table.md`, `contrasts_grid_schemeA.csv`, B=10000)

Slot handling (per `slot_status_counts.csv`; each agent has 9 level-slots per run): **solved** = first win under blocked curriculum; **unsolved** = level played, no win (before any non-mastered level); **blocked** = level row exists but an earlier level was not mastered (curriculum-censored); **absent** = no row. **never-reached = blocked ∪ absent.** At cap H: solved slots with t>H are set to H; unsolved, blocked and absent slots are all set to H, for humans and agents alike (primary "capped EMD"). Variant: `EMD_capexcl_*` drops never-reached slots on both sides (keeps solved + reached-unsolved at H). Share never-reached: Human 55.3% (941 blocked + 15 absent), DDQN 74.5%, EZ 64.8%, EMPA 45.7%, LRMs 29.6–81.5% (V4-Pro 54.6%, Qwen-9B 81.5%).
Other metrics: **RMST_log1p(H)** = ∫₀^log1p(H) S(eˣ−1)dx for the sub-distribution KM (non-solved never exit the risk set) — numerically identical to the mean of log1p(capped times) (so |RMST gap| ≤ capped EMD; they coincide when one distribution stochastically dominates, e.g. DDQN at H=300); **P(win≤H)** = share of all slots solved by H. "Closer to humans" = smaller capped/KM EMD, smaller |RMST gap|, smaller |P gap|.
**KM imputation** (`EMD_KM_*`): each non-solved slot is replaced by E[log1p(min(T,H)) | T>c] under that agent's own pooled KM curve (humans' own for humans), c = censoring time (unsolved: steps played on that level; blocked/absent: the run's total steps — whole-trajectory time, not at-risk time on that level). Assumes non-informative censoring conditional on pooled agent-level survival (no game/level heterogeneity, no dependence between failure and later levels, which blocked-curriculum censoring violates), and substitutes a point mass at the conditional mean (understates within-tail dispersion). Treat as an illustrative sensitivity, not ground truth. Time clocks: **native** = released-table steps (human non-idle keypress frames, LRM decisions, DDQN/EZ/EMPA env steps); **frames** = engine frames (human/LRM from episode_frames, LRM ≈4 frames/decision, baselines frames=steps); on the frames clock the numeric H (300…4500) is in frames, 4500 frames = the matched analogue of the 1125-decision LRM budget (the paper's H=1125 is that budget ÷4).

Point-estimate counts "# LRMs closer than the reference (and # Holm-significant LRM-closer, α=.05)" — full table incl. all variants in `grid_counts_table.md`:

| metric | clock | H | vs DDQN | vs EZ+warmup | vs EMPA |
|---|---|---|---|---|---|
| paper EMD_PC | native / frames | – | 8 (8) / 8 (8) | 8 (8) / 8 (8) | 8 (0) / 8 (8) |
| capped EMD | native | 300 | 8 (8) | 8 (5) | **1** (0) |
| | | 1125 | 8 (5) | **7** (2) | **2** (0) |
| | | 1600 | 8 (5) | 7 (2) | 2 (0) |
| | | 4500 | 8 (4) | 7 (0) | 2 (0) |
| | frames | 300 | **6** (0) | **5** (0) | 8 (8) |
| | | 1125 / 1600 | 8 (2) | 5 (0) | 8 (2) |
| | | 4500 | **7** (2) | **6** (0) | 8 (1) |
| KM-imputed EMD | native | 300 / 1125 / 1600 / 4500 | 8 (8/5/5/3) | 8 (3) / 8 (2) / 8 (2) / **7** (1) | **0** (0) at all H |
| | frames | 300 | 5 (0) | 5 (0) | 8 (8) |
| | | 1125–4500 | 8 (2) | 5 (0) | 8 (2) |
| \|RMST gap\| | native | 300 / 1125 / 1600 / 4500 | 8 (8/6/5/5) | 8 (5) / 7 (4) / 7 (2) / 7 (0) | 1 / 1 / 2 / 2 (0) |
| \|P(win≤H) gap\| | native | 300 / 1125 / 1600 / 4500 | 8 / 7 / 7 / 7 (4/3/2/2) | 7 / 6 / 6 / 6 (0) | 2 / 4 / 4 / 4 (0) |
| capped EMD, never-reached excluded | native | 300 / 1125 / 1600 / 4500 | 8 (8/8/8/8) | 8 (8/7/7/7) | 4 / 3 / 3 / 2 (0) |

So **7/8 vs deep RL is not uniform**: vs DDQN 8/8 on all native-clock capped metrics, 5–8 on the frames clock; vs EZ (capped EMD) 8/8 only at H=300 (native), 7/8 at H≥1125 (Qwen-9B is the exception: capped 0.982 vs EZ 0.963), and 5–6/8 on the frames clock. **vs EMPA** the point counts are 2/8 (H=1125–4500), 1/8 (H=300), 0/8 on KM-imputed, but 8/8 on the frames clock and 8/8 for the paper metric (so "EMPA beats 6/8" holds only for native-clock capped EMD at H≥1125). On the failure-aware metrics only a minority of these point orderings are Holm-significant (cells in parentheses). **No LRM-vs-EMPA contrast is Holm-significant in the LRM-closer direction on any native-clock metric/H** (all 76 such significant cells are frames-clock or paper-metric-on-frames, — a clock effect; our hypothesis, not tested, is that EMPA's env steps and the LRMs' 4-frame decisions are not commensurable). Of the 1,008 grid contrasts (42 metrics × 3 references × 8 LRMs) the only one in which the reference is significantly closer after Holm is |RMST gap| at H=300 native, EMPA vs Qwen-9B (Holm p=0.030). Per-agent capped EMD / KM EMD / RMST / P with CIs: `grid_agent_table.csv`.

## 3. Leave-one-out (`loo_*`)

Leave-one-**participant**-out (32 drops; 55 pairs among 11 agents): 
* Paper metric: the 8-LRM order and the 11-agent order are unchanged in **31/32** drops; the single exception is **sub-01**, which swaps **Qwen3.5-9B and DeepSeek V4-Flash** (V4-Flash 0.1833 vs Qwen-9B 0.1916; full data 0.3306 vs 0.3078; both fall because sub-01 is far from all agents). Order of the three references (EMPA < EZ+warmup < DDQN) unchanged 32/32; V4-Pro is top LRM in 32/32; all 8 LRMs closer than DDQN, EZ and EMPA in 32/32 (point estimates).
* Capped EMD H=1125: 8-LRM order unchanged 32/32; 11-agent order unchanged 31/32 (**sub-02** moves EMPA ahead of Qwen-27B: 0.2522 vs 0.2547, so "LRMs closer than EMPA" falls 2→1); vs DDQN 8/8 and vs EZ 7/8 (same Qwen-9B exception) in 32/32 drops; V4-Pro top LRM 32/32.
Leave-one-**game-cohort**-out (12 drops): the 8-LRM paper-metric order is preserved in only **2/12** (the top LRM is V4-Pro in 7/12; Qwen-122B 2, V4-Flash 2, Qwen-9B 1), but **all 8 LRMs stay closer than DDQN, EZ and EMPA in 12/12** and no LRM-vs-reference pair reverses on the paper metric. Capped EMD: 8-LRM order preserved 7/12; vs DDQN 8/8 (12/12); vs EZ 7/8 (7 drops) or 8/8 (5 drops: those removing a cell where Qwen-9B is poor: chase×2, helper-vgfmri4, zelda×2); vs EMPA between 1/8 and 4/8 (never ≥5). Leave-one-**game**-out (7): paper-metric LRM order preserved 1/7; all 8 closer than all references 7/7; capped: vs DDQN 8/8, vs EZ 7–8, vs EMPA 2–4. Top LRM when dropping chase / lemmings / plaqueattack changes (V4-Flash/V4-Flash/Qwen-122B) as in audit2.
So the claim must be "LRM-vs-baseline conclusions (point estimates) are invariant; the fine order among the 8 LRMs is not" and never "rankings unchanged for every participant deletion".

## 4. V4-Flash pre-resume levels (`v4flash_summary_table.csv`)

From `space/results/v4_flash_level_comparison.csv` (released/trace; 12 game-cohorts, 11 resumed; zelda/vgfmri3 not resumed). **37 pre-resume levels** (category `before_resume`): by discovery-step ratio — **33 exactly 2×, 3 equal (chase/vgfmri3 L1 and L2, lemmings/vgfmri4 L1), 1 other (lemmings/vgfmri4 L0: discovery 62→73 = ×1.177, total 124→135 = ×1.089)**. By total-step ratio the split is 32 / 3 / **2** because chase/vgfmri3 L0 has total 22→33 (×1.5) while its discovery is exactly 2× (11→22). Both 2× rule and the 33/3/1 statement need the classification variable named. At the **11 at-resume levels** the released table has fewer episodes in 11/11 (52 trace episodes vs 30 released; avoidgeorge L1 13→7, chase/vgfmri3 L3 7→4, …); total steps equal in 11/11 but discovery differs in 5 of the 10 with a value (bait-vgfmri3 L5 ×2.03, chase-vgfmri3 L3 ×0.379, chase-vgfmri4 L3 ×2.48, helper ×1.94 and ×2.15), equal in 5, missing in 1. 18 after-resume levels: total steps and episode counts equal in 18/18, discovery equal in 11/11 with a value.

## 5. Kendall τ vs the paper-metric ranking (`kendall_tau_vs_paper_metric.csv`; τ-b, 8 LRMs; also 11 agents)

* **Clock change only — paper metric on the engine-frame clock (`EMD_PC_frames`): τ = −0.6429 (p=0.031)**. This is the −0.64 value; it is *not* failure-aware.
* **Failure-aware, native clock:** capped EMD H=300/1125/1600/4500: **−0.2143** each (= audit2 `EMD_noCens/EMD_cens_*`); KM-imputed EMD 0 / −0.0714 / −0.1429 / −0.1429 (H=300/1125/1600/4500); |RMST gap| −0.0714 / −0.2857 / −0.2857 / −0.2143; |P gap| −0.2857 (H=300), −0.1091 (others); RMST level −0.0714 (H=1125), P level −0.1091. So the failure-aware range is **−0.2857 to 0 (0.0000 for KM-imputed H=300)**; the referee's −0.2857…−0.1429 refers to the audit2 reported set (EMD_cens, EMD_KM_imp_4500, |RMST gap|, |P gap|, Cap_L1_1600). None is significant (all p≥0.39).
* Failure-aware, frames clock: −0.14 to −0.50 (capped), −0.64 for capped-excluding-never-reached at H=1125 frames; capped excl. never-reached on the native clock has *positive* τ (+0.21…+0.29).
* The 11-agent τ (incl. deep RL/EMPA) is positive (0.05–0.49) for all native-clock variants, because the three baselines sit far from the LRMs on every metric.
* Caveat on audit2: ties (e.g. Qwen-35B/122B have identical P=38/108) were broken by float noise in audit2 (P from KM products), giving −0.1429 for |P gap|/P; with exact ties τ-b is −0.1091.

## Old numbers that were wrong / need relabelling (audit2)
1. **`EMD_KM_imp_4500`** (inv5) carries a float round-off bug: `km_impute_log1p` evaluates the KM step function at `expm1(log1p(t))`, which can land one step early (t−3e-14), overstating imputed values (≤0.1 per slot). Corrected EMDs differ by +0.006…+0.037 (V4-Pro 0.328→**0.365**, Qwen-27B 0.591→0.604, humans' side shifts all by ~0.008; `kmimp_roundoff_check.csv`, `validation_vs_audit2.csv`). Consequence: EMPA (0.359) now beats **8/8** LRMs on KM-imputed EMD H=4500 (audit2 said 7/8: V4-Pro was 0.328<EMPA 0.351; now 0.365>0.359). Ranks/τ barely change.
2. "p_Holm<0.001" (inv6, B=2000) is below the resolution of a 2000-draw test (≥1e-3 two-sided; Holm ×8 ≥ 8e-3).
3. inv6 "joint" bootstrap did not preserve participants (see §1); headline paper-metric result survives (16/16), the failure-aware 6/8 vs DDQN becomes 5/8.
4. "Rankings unchanged for every participant deletion": false (sub-01 on EMD_PC; sub-02 on capped EMD H=1125).
5. 33/3/1 is right only for discovery-step ratios (see §4).
6. Kendall τ labels: −0.64 = clock change; failure-aware native −0.2857…0 (not "−0.64 to −0.14").
