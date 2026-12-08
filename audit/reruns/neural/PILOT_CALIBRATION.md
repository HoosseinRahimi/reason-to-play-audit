# Pilot calibration: our A10G re-fit vs released scores (sub-13 only)

**n_subjects = 1.** The 51 ROI-sides are spatial units of one participant (same BOLD, folds, TRs; neighbouring ROIs spatially correlated), so correlations across them and any p-value computed on them are not inference about replicability across subjects; they are descriptive. Seed 23 in our fits vs unseeded random search in the released run, so some difference is expected from the hyper-parameter search alone. Data: `audit2/refit/results/pilot_roi.csv` vs `data/master_subset.csv`; script `scripts/pilot_calibration.py`; full table `results/pilot_calibration.csv` (band main and full).

Per (ROI, side) value = mean over the 3 partitions of the voxel-mean r. Bias = mean(refit − released). Slope = OLS slope of refit on released over the 51 ROI-sides (intercept free).

## band = main (the quantity in the headline tables)
| model (layers fitted) | released mean r | bias | MAE | MAE / SD(released across ROI-sides) | slope | Pearson r |
|---|---|---|---|---|---|---|
| Qwen-9B (L1, 11, 16, 27) | 0.022–0.056 | −0.0002…+0.0013 | 0.0022–0.0026 | 0.06–0.09 | 0.97–1.02 | 0.993–0.997 |
| EZ (hooks 3, 5, 8; matched by index) | −0.0005…0.0038 | −0.0001…+0.0006 | 0.0011–0.0023 | 0.14–0.33 | 0.88–1.10 | 0.934–0.983 |
| DDQN (conv1, conv2, fc1) | −0.0047…0.0020 | −0.0008…+0.0024 | 0.0013–0.0034 | 0.17–0.55 | 0.66–0.96 | 0.69–0.98 |
| HRR | 0.0032 | −0.0001 | 0.0014 | 0.26 | 0.98 | 0.948 |

Reading: for Qwen the re-fit is close in scale (slope ≈1, bias ≈ 0.001 at most, MAE ≈ 0.0023, i.e. ~6–9% of the across-ROI SD). For EZ/DDQN/HRR the true signal is near zero (SD across ROI-sides 0.005–0.012), so an absolute error of 0.001–0.003 is 15–55% of the spread: the high correlations (0.93–0.98) coexist with a noticeable relative error, and the DDQN conv1 layer is only 0.69 correlated with slope 0.66 and a +0.0024 offset. "r ≈ 0.99" should not be read as "same numbers"; it supports reproduction of the pattern across ROIs for this one participant.

## band = full (the quantity in the band=full reversal)
Bias is larger and positive for DDQN (+0.003…+0.005 on a mean of 0.073–0.075, MAE 0.005–0.006) and EZ (+0.0004…+0.0019, MAE 0.003–0.004), HRR +0.0007; Qwen: −0.0015…+0.0002 (L16 −0.0015 on 0.0536, i.e. our L16 full score is ~3% lower). Slopes 0.94–1.06, r ≥ 0.992. So between-model band=full differences of ≤0.005 are within one-participant re-fit noise; the Qwen-vs-others gap at L16 for this participant (0.052–0.054 vs 0.074–0.079, mean over ROI-sides, released and re-fit) is much larger than the re-fit error.

Not calibrated: the other 20 subjects (no re-fit), the other 28 Qwen layers, EZ hooks other than 3/5/8, and DeepSeek/other LRMs. GameSummary/nuisance_reward/sprite_grid/bow have no released counterpart.
