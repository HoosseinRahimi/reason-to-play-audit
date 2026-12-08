# Gap closure by GameSummary (band = main, n = 21 subjects, nested LOSO for Qwen/EZ/DDQN)

Script `scripts/gap_closure.py`; table `results/gap_closure_main.csv`. Qwen-9B/EZ/DDQN: released per-layer scores with nested LOSO layer selection (re-analysis, not re-fit); GameSummary: our fresh fit, all 21 subjects. Definition: closed = (GS − RL) / (Qwen − RL) computed on subject means; CI = percentile 95% interval of the same ratio over B = 5000 resamples of the 21 subjects (ratio recomputed per resample). Ratio = GS / RL, same bootstrap. Where the RL mean is close to zero (or negative) the ratio is unstable; CIs show it.

| group | Qwen | GS | EZ | DDQN | closed vs EZ [95% CI] | closed vs DDQN [95% CI] | GS/EZ [CI] | GS/DDQN [CI] |
|---|---|---|---|---|---|---|---|---|
| Early Visual | .0999 | .0665 | .0123 | .0088 | 61.9% [50.4, 75.7] | 63.3% [51.3, 77.5] | 5.4 [4.2, 7.4] | 7.5 [4.9, 15.0] |
| Visual | .0663 | .0241 | .0020 | .0023 | 34.4% [28.2, 40.4] | 34.1% [28.7, 39.7] | 12.1 [6.2, 45.9] | 10.5 [6.5, 31.3] |
| Parietal | .0408 | .0202 | .0026 | .0032 | 46.2% [35.8, 56.6] | 45.4% [35.0, 56.5] | 7.8 [3.1, 47.2] | 6.4 [3.8, 14.8] |
| Motor | .0326 | .0128 | .0025 | −.0003 | 34.2% [22.4, 46.5] | 39.8% [29.9, 51.7] | 5.1 [2.5, 23.9] | undefined (DDQN mean < 0; boot. CI −301…325) |
| Frontal | .0230 | .0082 | .0013 | .0009 | 31.6% [21.3, 40.4] | 33.0% [22.6, 42.9] | 6.3 [3.6, 14.8] | 9.5 [−83, 87] (unstable) |
| Striatal | .0221 | .0097 | .0017 | .0012 | 39.3% [26.8, 54.1] | 40.7% [27.9, 56.3] | 5.9 [−19, 38] (unstable) | 8.2 [−21, 49] (unstable) |
| **All 23 ROIs** | .0471 | .0223 | .0034 | .0024 | **43.2% [36.3, 49.9]** | **44.4% [37.8, 51.1]** | **6.6 [4.5, 11.1]** | **9.1 [6.6, 14.9]** |

Statements supported: GameSummary closes ~43% (vs EZ) and ~44% (vs DDQN) of the Qwen−RL gap over all 23 ROIs (CIs 36–50% and 38–51%), 31–63% by group; it does not close "most" of it. The "5–12×" range is the GS/EZ ratio by group (5.1–12.1 point estimates), not a DDQN statement: GS/DDQN is 6.4–10.5 in the five groups with a positive DDQN mean (Early Visual 7.5, Visual 10.5, Parietal 6.4, Frontal 9.5, Striatal 8.2; the last two are unstable), undefined in Motor (DDQN mean r < 0), and the CIs of the group ratios are wide (lower bounds 2.5–6.5 where defined, ≤0 or unbounded for Frontal/Striatal/Motor). The all-ROI ratios (6.6 vs EZ, 9.1 vs DDQN) are the stable ones.

Caveat on interpretation: band=main is not a partial correlation (`EQUATIONS.md`), and GameSummary contains score/event/key information (`FEATURE_INVENTORY.md`).
