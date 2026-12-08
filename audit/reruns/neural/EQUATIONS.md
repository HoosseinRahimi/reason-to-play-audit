# Encoding score equations as implemented (upstream `botcs/reason-to-play-src@d94b686`)

All line numbers: `analysis/neural/encoding.py` (`enc`) and `analysis/neural/roi.py` (`roi`) at that commit. Read, and the two properties marked [checked] were also checked numerically on synthetic data with the installed himalaya (`numpy` backend; not on the real fits).

## Model and CV
- Folds: leave-one-**partition**-out, partition = `tr_level_idx // 3` (levels 0–2, 3–5, 6–8; `enc:390`, `PartitionCV` `enc:574-591`); `--max-level 8` keeps levels 0–8 (`enc:395-439`). 3 outer folds; inner CV for hyper-parameters is the same partition scheme on the 2 training partitions (`enc:915-919`).
- Per fold, per band b: raw features z-scored with training mean/std (zero-variance columns → exactly 0, `enc:442-460`), PCA on raw features only if n_raw×4 > n_train (`enc:833-870`), then lagged by 2,3,4,5 TRs into the past with play-boundary padding (`enc:81,99-132,887`). Targets are z-scored with training statistics (`enc:897-904`). TRs whose feature row sums to 0 are dropped from train and test (`valid_mask`, `enc:313`).
- Estimator: `himalaya.GroupRidgeCV(groups="input", solver="random_search", n_iter=100, alphas=logspace(-5,10,20), local_alpha=True, fit_intercept=False)` (`enc:931-949`). One weight vector w_b per band and per voxel; the band-specific regularisation exponents ("deltas") are searched by random sampling of a Dirichlet-like simplex per voxel; scorer inside the search is Pearson r.
- Bands: `main` (model features) + with `--include-nuisance-bands`: `identity` (game and level one-hots), `button` (5 keystates), `time` (time_in_play, time_in_experiment) (`enc:84-88,335-386`). **Score and score-delta are not in any band.**

## Scores (per voxel v, held-out fold k, test TRs T_k)
Let Ŷ_b = X_b^{test} w_b (the band-b contribution of the single joint fit; `model.predict(X_test_bands, split=True)`, `enc:959`) and Ŷ = Σ_b Ŷ_b (`enc:960`). [checked: Σ_b Ŷ_b = Ŷ up to 2e-6.]

- band=main score: r_main(v,k) = corr_{t∈T_k}( y_v(t), Ŷ_main,v(t) )  (`enc:989-1006`)
- band=full score: r_full(v,k) = corr_{t∈T_k}( y_v(t), Σ_b Ŷ_b,v(t) )  (`enc:1009-1023`)
- The same for identity / button / time (`performances_<band>`).
- Pearson r with test-set recentring (intercept is not fitted, so the offset is removed only in the correlation), clipped to [−1,1], NaN→0, zero-variance → 0 (`enc:992-1004`).

Consequences:
1. `band=main` is the **correlation between BOLD and the main band's share of one jointly fitted prediction**. It is *not* a partial correlation, and *not* the gain in r from adding the band to a nuisance model: the other bands' predictions are not partialled out of y or of Ŷ_main, and the ridge weights of `main` were fitted jointly with, and compete with, the nuisance bands for the same variance. A feature set that duplicates nuisance information (e.g. keys, time) can therefore obtain a positive `main` score although it adds nothing to `full`; a feature set that adds nothing can obtain `main` ≈ 0 while its presence changes `full` through the shared hyper-parameter search.
2. Band scores do **not** add up to `band=full`: r_full ≠ Σ_b r_b and r_full² ≠ Σ_b r_b² unless the Ŷ_b are mutually uncorrelated [checked on synthetic data: r_bands 0.449+0.833+0.014 vs r_full 0.963]. `main` + nuisance ≠ `full`.
3. `band=full` is a *total* prediction of main + nuisance bands and depends on how the Dirichlet-weighted random search allocates regularisation among all bands (see the nuisance-only control in `NUISANCE_CONTROL.md`).

## Aggregation to ROI scores
- Voxel → ROI (`roi:856-960`): the subject's voxel-wise r array (n_voxels × 3 folds) is re-indexed to the study common mask (`roi:737-818`); for each (ROI, side) and each partition the **unweighted arithmetic mean over that ROI-side's voxels** is stored (`roi:938-953`; the provenance string says "Arithmetic mean per ROI, band and recorded partition", `roi:1051`). Atlas: AAL (SPM12) ROI_MNI_V4 with the released lateral coding.
- Analyses used in the paper/our re-analysis then average over the two sides, over the three partitions, over ROIs within a group (unweighted: groups Frontal 5, Motor 4, Parietal 4, Visual 5, Early Visual 3, Striatal 2 ROIs; "all 23 ROIs" = mean of the 23 ROI means), then across subjects. `plots.py` (`per_subject_best_layer_roi`, lines 185-198) takes, per subject and ROI, the layer with the highest mean r **on the evaluated test r itself** (band=main only; `plots.py:953,982`), which is the leak that nested LOSO/LOPO removes in our re-analysis. Our nested selection is performed separately per band and per ROI (not per ROI group): see `LAYER_SELECTION.md`.
- Consequence for ratios: because all ROI-level r are averages of ~0.00x–0.1 correlations over spatially smooth voxels, "r" here is a small-effect-size scale; group means near zero (EZ/DDQN) make ratios unstable.
