# Matched nuisance-only control for band = full (new fits, n = 10 of 21 participants)

## What was fitted
- 20 new voxelwise `GroupRidgeCV` fits (10 participants × 2 row-sets) on Modal A10G, upstream code `d94b686` unmodified, `--max-level 8 --include-nuisance-bands`, `seed=23`, same data revision, same ROI aggregation as the earlier re-fit (`scripts/modal_null.py`; results `results/null_*_roi.csv`, timings incl. valid-row counts `results/null_*_timings.csv`).
- **Formulation ("nuisance bands only").** The upstream encoder always has a `main` band (`DEFAULT_BANDS=["main"]`, `encoding.py:85`) and has no option to omit it. We pass a degenerate `main` band: one constant column. `zscore_by_train` maps a zero-variance column to exactly 0 (`encoding.py:447-457`), so that band predicts 0 (measured: band=main r = 0.0 in every fit) and `band=full` is the prediction of identity + button + time bands only, from the same fold structure, lags, inner-CV random search (4 groups, one of them empty), seed. The 13-d `base_nuisance_reward` was **not** used as the control because it is itself a feature band that duplicates button/time and adds score information (see sub-13 numbers below).
- **Two row-sets, because rows differ across models.** Rows whose feature vector sums to 0 are dropped from train and test (`encoding.py:313`). EZ, DDQN and GameSummary have no such rows (1470/1470 for sub-13); Qwen-9B drops 4–9% of TRs (sub-13: 1378/1470; sub-16…31: 1349–1403 of 1462–1480 TRs; HRR keeps 1232). We therefore fitted the control on (a) **all rows** (matched to GameSummary/EZ/DDQN) and (b) **Qwen's rows** (the constant is 1 only where Qwen-9B layer-16 has a non-zero row; matched to Qwen). HRR has a third row-set and is not matched.
- Participants: sub-13 plus 9 drawn with `numpy.random.default_rng(20261208)` from the other 20 (sub-16, 17, 18, 19, 24, 25, 28, 30, 31); `results/chosen_subjects.txt`. **n = 10 of 21; cost allowed no more.** Qwen/EZ/DDQN/HRR+nuisance = released scores (re-analysed; nested LOSO layer selection over all 21 participants' band=full scores, then restricted to the 10), GameSummary+nuisance = our fits of the earlier re-fit (same pipeline and seed as the control).
- Statistics: subject bootstrap (B = 5000, 10 participants), paired t and Wilcoxon (exact, n = 10; p-values are descriptive: n is small and ROI means are not independent of each other). Scripts: `scripts/nuisance_compare.py`.

## Results (band = full total r, mean over 23 ROIs; 95% subject-bootstrap CI)
| | all 23 ROIs | Early Visual | Visual | Parietal | Motor | Frontal | Striatal |
|---|---|---|---|---|---|---|---|
| nuisance-only, all rows | .0701 [.0607,.0782] | .1682 | .0750 | .0710 | .0545 | .0339 | .0301 |
| nuisance-only, Qwen rows | .0306 [.0267,.0341] | .0673 | .0361 | .0347 | .0228 | .0143 | .0104 |
| GameSummary + nuisance | .0669 [.0573,.0752] | .1667 | .0714 | .0669 | .0510 | .0305 | .0283 |
| EZ + nuisance (nested LOSO) | .0649 [.0559,.0728] | .1601 | .0711 | .0650 | .0496 | .0302 | .0242 |
| DDQN + nuisance (nested LOSO) | .0636 [.0551,.0707] | .1616 | .0689 | .0631 | .0474 | .0285 | .0241 |
| Qwen-9B + nuisance (nested LOSO) | .0475 [.0398,.0540] | .1115 | .0638 | .0436 | .0301 | .0230 | .0149 |

Per-subject values: `results/null_full_per_subject_all23.csv`; all groups with CIs: `results/null_full_means.csv`.

**Paired differences vs the *matched* nuisance-only control** (`results/null_full_paired.csv`; all 23 ROIs):
- Qwen-9B + nuisance − nuisance-only (Qwen rows): **+0.0169 [+0.0114, +0.0218]**, higher in 9/10 participants (Wilcoxon p = 0.004). By group: Early Visual +0.044, Visual +0.028 (10/10), Parietal +0.009, Motor +0.007, Frontal +0.009 (10/10), Striatal +0.0045 (CI [+0.0003, +0.0093], p = 0.10).
- GameSummary + nuisance − nuisance-only (all rows; same pipeline/seed): **−0.0032 [−0.0039, −0.0025]**, lower in 10/10.
- EZ + nuisance − nuisance-only: −0.0051 [−0.0065, −0.0040], 10/10 lower; DDQN: −0.0065 [−0.0079, −0.0051], 10/10 lower. **These two compare released fits (unseeded) with our seeded control**; in the sub-13 pilot our re-fits of EZ/DDQN were 0.0004–0.005 *higher* than the released band=full scores (`PILOT_CALIBRATION.md`), so part of this deficit may be fit-to-fit offset; the GameSummary contrast is the clean same-pipeline one.

**Uncontrolled contrasts on the same 10 participants** (what the band=full "reversal" is made of; `results/null_full_naive_contrasts.csv`): Qwen+nuisance − GameSummary+nuisance = −0.0194 [−0.0237, −0.0144] (10/10 below; the released 21-subject analysis gave 0.048 vs 0.066), and Qwen+nuisance − nuisance-only(all rows) = −0.0225 [−0.0269, −0.0175] (10/10 below).

**Gain over the matched control, differences between models** (`results/null_gain_over_matched.csv`; all 23 ROIs): Qwen gain − GameSummary gain = +0.0201 [+0.0147, +0.0246]; − EZ gain = +0.0221 [+0.0159, +0.0275]; − DDQN gain = +0.0234 [+0.0172, +0.0290]. GameSummary gain − EZ gain = +0.0019 [+0.0006, +0.0034] (small; group-level CIs exclude 0 only in Early Visual, Striatal and (marginally, lower bound +0.0001) Parietal).

## Why the raw reversal appears: sample composition
Qwen's zero rows are almost entirely the first TRs of plays: 87–100% of the invalid rows lie in the first 3 TRs of a play (versus ≈ 40% of all TRs), nine participants checked (`results/qwen_invalid_rows_diagnostic.csv`; sub-13's mask was not stored). Removing them cuts the nuisance-only total r from 0.0701 to 0.0306 (−56%; same fit, same seed; 10/10 participants). Both sides of the gap are of that order: the raw GS-minus-Qwen total-r gap (0.019) is smaller than the effect of the row set on the nuisance model alone (0.040). (Cause of the zero rows — frame-subsampled LLM features leaving the first TRs without a state — is a hypothesis; the file's own coverage record lists only 4 zero-filled TRs for sub-13, not the ≈92 dropped.)

## What this implies for the band = full "reversal"
1. Statement "GameSummary+nuisance (0.066) and EZ+nuisance (0.064) beat Qwen-9B+nuisance (0.048) on band=full" is reproduced on 10 participants (0.067, 0.065 vs 0.048), **but it is not evidence that those models predict better**: against the matched nuisance-only control Qwen+nuisance is *above* it (+0.017), while GameSummary/EZ/DDQN + nuisance are slightly *below* theirs (−0.003…−0.007). The extra band does not "hurt" Qwen; the Qwen fits are evaluated on a harder row subset on which the nuisance model itself predicts much less.
2. Corollary for the other direction: for GameSummary/EZ/DDQN the band=full total r is essentially the nuisance model's r (91–95% of it; the feature band adds no total predictive gain in these fits, and for GameSummary lowers it slightly, consistent with an extra noisy 300-d band in a shared regularisation search — hypothesis). So band=full should not be presented as a ranking of models; compare model-specific *gain over a row-matched nuisance-only fit*.
3. In those gain terms Qwen-9B is clearly ahead of GameSummary/EZ/DDQN (differences of gains above, 10 participants), i.e. the band=main ordering is not reversed. This is a different estimand from band=main (see `EQUATIONS.md`), and it is still computed on different row-sets for Qwen vs the others (each against its own control); it does not remove row-set differences in the *numerator* (e.g., GameSummary was not refitted on Qwen's rows).

## Caveats / not done
n = 10 of 21 (budget); HRR not matched; GameSummary not re-fitted on Qwen's rows (would be needed to compare band=main like-for-like — the headline band=main Qwen-vs-GameSummary comparison is also not row-matched; unverified how much that matters); one seed; released fits unseeded; control built with one empty band rather than literally three bands; no end-to-end replication of EZ/DDQN/Qwen layers.
