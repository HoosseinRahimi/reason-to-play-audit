# Neural Encoding Re-fit, Nested Layer Selection, & Simple Non-Neural Baselines (`audit2/refit`)

> **Round-2 corrections (2026-12-08):** (a) The `band=full` "reversal" (GameSummary/EZ + nuisance above Qwen-9B + nuisance) is withdrawn as a model ranking: Qwen's features have all-zero rows for 4–9% of TRs, which are dropped, so its fits are scored on a harder row subset; see the row-matched nuisance-only control in `../reruns/neural/NUISANCE_CONTROL.md` (n = 10 of 21). (b) GameSummary closes about 43–44% (not "most") of the Qwen–RL gap on the main band; the "5–12×" range is the EfficientZero ratio (`../reruns/neural/GAP_CLOSURE.md`); GameSummary is privileged information (`FEATURE_INVENTORY.md`). (c) Score definitions: `../reruns/neural/EQUATIONS.md` (band = main is not a partial correlation). (d) "Unique variance in a joint model" means a band-score difference within one fit.


**Scope & Compute:** 52 voxelwise `GroupRidgeCV` encoding fits executed on Modal `A10G` GPUs (`torch_cuda`, `seed=23`, `--max-level 8 --include-nuisance-bands`, pinned code `botcs/reason-to-play-src @ d94b686`, pinned HF dataset `csbotos/reason-to-play @ 0c674c3`), aggregated to AAL ROIs using the released atlas (`ROI_MNI_V4.nii`) and study common mask (`common-mask.npz`). Modal spend: about **`$10.65`** by the per-resource billing report (`COST.md`; this log also recorded `$11.20` from a billing summary, which later billing readings did not reproduce) (`$0.00` billed, covered by credits) across 15 stopped ephemeral apps; 0 persistent volumes used.

**Provenance (corrected 2026-12-08).** *Re-fitted by us on Modal (52 fits = 15 + 20 + 17):* the `sub-13` pilot (15 fits, reproduces `master_encoding_data.csv`), `Base: GameSummary` for all 21 `vgfmri4` participants (`sub-13` in the pilot + 20), and the Joint variance-partitioning model on 17 participants. *Re-analysed from the authors' released per-layer scores in `master_encoding_data.csv`, NOT re-fitted:* the Qwen-9B, EZ, DDQN and HRR numbers in §4 (all `n=21` tables, nested LOSO/LOPO selection, and every Qwen/EZ/DDQN-vs-GameSummary comparison; see `scripts/analyze_refit.py`, which concatenates the master CSV with the GameSummary re-fit). Where a table row says "refit", read it as the GameSummary/Joint fits only.

---

## 1. Updated Claim Matrix (`CONTEXT.md` status labels)

| ID | Claim | Source location | Original | Reproduced | Status | Confidence | Evidence file |
|---|---|---|---|---|---|---|---|
| **R1** | LRMs reach `r ≈ 0.07–0.10` in Visual & Early Visual (`band=main`); EZ `< 0.015`; 35B best | §4.1 p.8–9, Fig 5A–B | Visual `0.07–0.10`; EZ `< 0.015` | `sub-13` pilot refit reproduces `master_encoding_data.csv` (`r = 0.993–0.997` for Qwen-9B); across `n=21` on `band=main` (re-analysis of the released scores, not re-fitted): Qwen-9B reaches `0.0999` Early Visual / `0.0669` Visual (`EZ 0.0128`/`0.0041`) | **VERIFIED** (released scores reproduce from the master CSV and, for `sub-13`, from our re-fit; group scores are in line with the paper's range in direction and rough size, Visual being lower: `0.041–0.072` vs `≈ 0.07–0.10`; see R7 for `band=full` inversion) | High | `audit2/refit/results/pilot_vs_master.csv`, `audit2/refit/results/full_group_summary.csv` |
| **R6** | Best layer chosen without test leakage; equal dimensionality across models | §4, App. B.6 | Best layer via CV; equal PCA dims | `plots.py` picks best layer on test `r`, inflating Qwen-9B by `+0.000–0.002` vs nested LOSO/LOPO (`All 23 ROIs`: `0.0478` vs `0.0471` LOSO / `0.0486` LOPO). Under honest nested LOSO, Qwen-9B still beats RL (`14–19×` over EZ/DDQN) and `GameSummary` (`1.5–2.8×`) | **METHODOLOGICAL LIMITATION** (leakage confirmed, but `band=main` ordering survives nested CV) | High | `audit2/refit/results/full_group_summary.csv`, `audit2/refit/results/full_pairwise_comparisons.csv` |
| **R7** | LRM > RL encoding ("an order of magnitude better") as support for LRMs as "compelling computational accounts" of human learning (paper §4.2: encoding = representational alignment, not higher-order processes) | Abstract, §4.1, §5 | LRM > RL; no simple-feature baseline | On `band=main` (`n=21`), simple 75-d `Base: GameSummary` achieves `0.0665` Early Visual / `0.0241` Visual (`5–12×` EZ), closing 31–63% of the RL–LRM gap by group (43–44% over all 23 ROIs; `audit2/reruns/neural/GAP_CLOSURE.md`), though Qwen-9B (nested LOSO) still beats `GameSummary` by `+0.0124..+0.0422` (`p ≤ 7.8e-4`) and adds `+0.0107..+0.0437` (`p ≤ 5.4e-4`, `n=17`) in a Joint model. **Round-2 correction (2026-12-08):** the total-prediction (`band=full`) numbers (`Qwen-9B + nuisance` `0.022–0.111` vs `GameSummary + nuisance` `0.030–0.157`, `EZ + nuisance` `0.030–0.156`) are **not a model ranking**: Qwen drops 4–9% of TRs (zero feature rows), on which a nuisance-only fit scores `0.031` vs `0.070` on all rows; against row-matched nuisance-only fits (`n=10` of 21) Qwen + nuisance is `+0.017` [`+0.011`, `+0.022`] above its own, GameSummary/EZ/DDQN `−0.003`/`−0.005`/`−0.007` (`audit2/reruns/neural/NUISANCE_CONTROL.md`) | **METHODOLOGICAL LIMITATION** (predictive `band=main` gain over `GameSummary` verified, but total `band=full` prediction is lower than `GameSummary + nuisance` & `EZ + nuisance`; cognitive-process interpretation unsupported) | High | `audit2/refit/results/full_pairwise_comparisons.csv`, `audit2/refit/results/joint_variance_partitioning.csv`, `audit2/refit/figures/models_vs_baselines.png` |
| **E4** | 11 EZ analysis layers (`0..10`) map deterministically to EZ extractor hooks | §4 p.7, Fig 5A, App. B.4 | Numeric `layer_idx 0..10` | `sub-13` refits of named hooks `3` (`ez_representation_resblocks_0`), `5` (`ez_value_policy_fc_values_0_0`), and `8` (`ez_value_policy_fc_policy_0`) uniquely match `master_encoding_data.csv` `layer_idx = 3, 5, 8` (`r = 0.9338, 0.9823, 0.9829` vs `≤ 0.847` off-diagonal) | **VERIFIED** (empirically verified on `sub-13` for hooks 3, 5, 8; consistent with `prepare_inputs.py` order `0..10`) | High | `audit2/refit/results/pilot_ez_hook_matching.csv` |
| **M2** | Neural results reproduce from raw/preprocessed BOLD + aligned features | — | — | `sub-13` pilot refit (15 fits) reproduces `master_encoding_data.csv` across 51 ROI×sides (`Qwen-9B r = 0.993–0.997, MAE = 0.0022–0.0026`; `EZ r = 0.934–0.983`; `DDQN r = 0.691–0.980`; `HRR r = 0.948`). Full 1,092-fit 21-subject sweep projected at `~$210` (> `$15` cap), so `20` subjects of `GameSummary` + `17` subjects of Joint model were refitted | **VERIFIED** (pilot `sub-13`, `n=1`); **NOT TESTED** (full 21-subject × 52-layer refit due to `$15` compute cap) | High (`sub-13`) / — (full) | `audit2/refit/results/pilot_vs_master.csv`, `audit2/refit/COST.md` |

---

## 2. Simple Non-Neural Baseline Construction & Alignment

Implemented in `audit2/refit/scripts/build_baselines.py` for all 21 headline `vgfmri4` subjects (`sub-12..32`, 0 missing plays, 100% SHA-256 `reason-to-play/alignment-binding` v2 verified by `data.neural.load_inputs`):
1. **Exact Timing Alignment:** Each play's per-frame features from `run/data/behavior/human/{subject}/{game}/elaborate.human.replay.json.gz` are mapped to scanner volumes using upstream `get_play_timing(play, scanner, tr=2.0, 10**9, ar1_corrected=True)` and `align_features_to_trs(..., method="average")` into the exact `samples.npz` play slice `[play_boundaries[i], play_boundaries[i+1])`. Verified on `sub-13` to reproduce `nuisance.npz` (`scores`, `keystates`) with `0.0` maximum absolute difference.
2. **Four Non-Neural Feature Sets (`simple_baselines.npz`):**
   - `base_nuisance_reward` (13 dims): `keystates` (5), `any_keypress` (1), `keystate_sum` (1), `scores` (1), `score_deltas` (1), `score_delta_pos` (1), `score_delta_neg` (1), `time_in_play` (1), `time_in_experiment` (1).
   - `base_gamestate_summary` (75 dims; 0 zero rows across all 21 subjects): 6 semantic sprite-category counts (`wall`, `avatar`, `goal_item`, `enemy_hazard`, `movable_neutral`, `passive_npc`), 8 avatar position/velocity/edge-distance scalars, 20 nearest-object `(present, dx, dy, manhattan_dist, inv_dist)` vectors across 4 target categories, 8 VGDL `effectListByClass` event counts, 6 score/activity/delta scalars, and 27 exact VGDL sprite-type counts. Does **not** duplicate `keystates` or `time_in_play`/`time_in_experiment`.
   - `base_sprite_grid` (1,638 dims = `21×13×6`): binary spatial occupancy across the 6 semantic channels on the `21×13` game grid (triggers the same `encoding.py` PCA-before-lagging as LRM features).
   - `base_bow_text` (512 dims): deterministic `HashingVectorizer` (unigrams + bigrams, L2-normalized) over per-frame structured game-state text (`Grid`, `Score`, `delta`, `Key`, non-wall sprite `COLOR at x y`).

---

## 3. Pilot Reproduction & Baseline Screening (`sub-13`, `n=1`, 15 fits)

All 15 fits completed on Modal `A10G` (`seed=23`, `torch_cuda`, `$2.90` = `$0.193/fit`):
- **Reproduction vs `master_encoding_data.csv` (`51` ROI×sides, `band=main`):**
  - `qwen35_9b` layers `1, 11, 16, 27`: `r = 0.9932, 0.9962, 0.9966, 0.9952`; `MAE = 0.0022–0.0026`; `diff_mean = -0.0002..+0.0013`.
  - `ez` hooks `3, 5, 8` vs `master` `layer_idx = 3, 5, 8`: `r = 0.9338, 0.9823, 0.9829`; `MAE = 0.0011–0.0023`.
  - `ddqn` `conv1, conv2, fc1`: `r = 0.6912, 0.8997, 0.9803`; `hrr`: `r = 0.9484`.
- **`sub-13` Simple Baseline Screening (`band=main`, Early Visual / Visual / Parietal / Frontal):**
  - `base_nuisance_reward`: `0.1014 / 0.0424 / 0.0239 / 0.0096`
  - `base_gamestate_summary`: `0.0938 / 0.0356 / 0.0216 / 0.0137`
  - `base_sprite_grid`: `0.0403 / 0.0051 / 0.0024 / -0.0008`
  - `base_bow_text`: `0.0284 / 0.0051 / 0.0117 / -0.0015`
  - (`qwen35_9b` L16 on `sub-13`: `0.1162 / 0.0927 / 0.0578 / 0.0271`; `ez` L3: `0.0214 / 0.0040 / 0.0055 / -0.0010`).

Because `base_gamestate_summary` was the strongest non-duplicating baseline (and `GroupRidgeCV` took ~490–550s/fit, projecting ~$210 for a full 1,092-fit sweep vs the $15 cap), we scaled `base_gamestate_summary` to all remaining 20 subjects (`n=21` complete) and ran a Joint variance-partitioning model on `sub-12..28` (`n=17`).

---

## 4. 21-Subject Comparison: Nested Selection vs Simple Baselines (`n=21`, 95% Subject Bootstrap CIs)

### 4.1 Partial `main` band (`band=main`, paper's primary metric)

| Model / Rule | Early Visual | Visual | Parietal | Motor | Frontal | Striatal | All 23 ROIs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen-9B (best-on-test)` | `0.0999` `[0.087, 0.113]` | `0.0669` `[0.058, 0.077]` | `0.0419` `[0.035, 0.048]` | `0.0326` `[0.026, 0.039]` | `0.0246` `[0.020, 0.030]` | `0.0221` `[0.015, 0.029]` | `0.0478` `[0.042, 0.054]` |
| `Qwen-9B (nested LOSO)` | `0.0999` `[0.087, 0.113]` | `0.0663` `[0.057, 0.076]` | `0.0408` `[0.034, 0.047]` | `0.0326` `[0.026, 0.039]` | `0.0230` `[0.018, 0.028]` | `0.0221` `[0.015, 0.029]` | `0.0471` `[0.041, 0.053]` |
| `Qwen-9B (nested LOPO)` | `0.1011` `[0.089, 0.113]` | `0.0675` `[0.058, 0.077]` | `0.0433` `[0.037, 0.050]` | `0.0319` `[0.026, 0.038]` | `0.0261` `[0.021, 0.031]` | `0.0226` `[0.016, 0.029]` | `0.0486` `[0.043, 0.055]` |
| `Base: GameSummary` (75-d refit) | `0.0665` `[0.055, 0.077]` | `0.0241` `[0.020, 0.028]` | `0.0202` `[0.016, 0.025]` | `0.0128` `[0.010, 0.016]` | `0.0082` `[0.005, 0.011]` | `0.0097` `[0.007, 0.013]` | `0.0223` `[0.018, 0.026]` |
| `EZ (nested LOSO)` | `0.0123` `[0.009, 0.016]` | `0.0020` `[0.000, 0.004]` | `0.0026` `[0.000, 0.005]` | `0.0025` `[0.000, 0.005]` | `0.0013` `[0.001, 0.002]` | `0.0017` `[-0.000, 0.003]` | `0.0034` `[0.002, 0.005]` |
| `DDQN (nested LOSO)` | `0.0088` `[0.004, 0.013]` | `0.0023` `[0.001, 0.004]` | `0.0032` `[0.001, 0.005]` | `-0.0003` `[-0.001, 0.001]` | `0.0009` `[-0.001, 0.003]` | `0.0012` `[-0.000, 0.002]` | `0.0024` `[0.002, 0.003]` |
| `HRR` | `0.0085` `[0.006, 0.012]` | `0.0055` `[0.004, 0.007]` | `0.0028` `[0.001, 0.005]` | `0.0013` `[0.000, 0.002]` | `0.0025` `[0.002, 0.003]` | `0.0019` `[0.000, 0.004]` | `0.0037` `[0.003, 0.005]` |

**Key `band=main` paired differences (`n=21`):**
- **`Qwen-9B (nested LOSO) − Base: GameSummary`**: `+0.0334` Early Visual (`[0.0188, 0.0472], p=1.7e-4`), `+0.0422` Visual (`[0.0345, 0.0510], p=6.2e-9`), `+0.0205` Parietal (`p=6.3e-7`), `+0.0198` Motor (`p=7.0e-6`), `+0.0148` Frontal (`p=3.8e-8`), `+0.0124` Striatal (`p=7.8e-4`), `+0.0249` All 23 ROIs (`[0.0205, 0.0293], t=10.76, p=9.1e-10`).
- **`Base: GameSummary − EZ (nested LOSO)`**: `+0.0542` Early Visual (`p=1.8e-9`), `+0.0221` Visual (`p=9.8e-9`), `+0.0189` All 23 ROIs (`[0.0149, 0.0226], t=9.35, p=9.6e-9`).

### 4.2 Total Full-Model Accuracy (`band=full`) & Joint Variance Partitioning (`n=17`, `sub-12..28`)

| Model / Slice | Early Visual | Visual | Parietal | Motor | Frontal | Striatal | All 23 ROIs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base: GameSummary` (`band=full`, `n=21`) | `0.1566` `[0.141, 0.173]` | `0.0712` `[0.062, 0.080]` | `0.0631` `[0.055, 0.072]` | `0.0545` `[0.045, 0.064]` | `0.0301` `[0.023, 0.037]` | `0.0401` `[0.029, 0.053]` | `0.0664` `[0.059, 0.074]` |
| `EZ (best-on-test)` (`band=full`, `n=21`) | `0.1560` `[0.142, 0.172]` | `0.0719` `[0.064, 0.080]` | `0.0620` `[0.054, 0.071]` | `0.0533` `[0.045, 0.062]` | `0.0304` `[0.024, 0.037]` | `0.0380` `[0.027, 0.050]` | `0.0659` `[0.059, 0.073]` |
| `Qwen-9B (nested LOSO)` (`band=full`, `n=21`) | `0.1110` `[0.097, 0.125]` | `0.0656` `[0.057, 0.076]` | `0.0413` `[0.035, 0.047]` | `0.0323` `[0.026, 0.038]` | `0.0231` `[0.019, 0.028]` | `0.0216` `[0.014, 0.029]` | `0.0484` `[0.042, 0.054]` |
| `Joint Full` (`n=17`) | `0.0982` `[0.084, 0.112]` | `0.0597` `[0.052, 0.068]` | `0.0359` `[0.029, 0.042]` | `0.0283` `[0.022, 0.034]` | `0.0195` `[0.015, 0.024]` | `0.0167` `[0.011, 0.023]` | `0.0426` `[0.037, 0.048]` |
| `Joint Qwen-L16 band` (`n=17`) | `0.0760` `[0.062, 0.089]` | `0.0581` `[0.049, 0.066]` | `0.0352` `[0.028, 0.042]` | `0.0292` `[0.022, 0.036]` | `0.0220` `[0.018, 0.027]` | `0.0177` `[0.012, 0.024]` | `0.0401` `[0.034, 0.046]` |
| `Joint GameSummary band` (`n=17`) | `0.0423` `[0.035, 0.050]` | `0.0168` `[0.013, 0.021]` | `0.0105` `[0.008, 0.013]` | `0.0064` `[0.004, 0.009]` | `0.0026` `[0.001, 0.004]` | `0.0030` `[0.000, 0.006]` | `0.0129` `[0.010, 0.016]` |
| `Unique Qwen in Joint` (`full - no_qwen`, `n=17`) | `+0.0437` (`p=2.5e-6`) | `+0.0357` (`p=2.5e-9`) | `+0.0199` (`p=2.6e-6`) | `+0.0160` (`p=1.0e-5`) | `+0.0138` (`p=7.2e-7`) | `+0.0107` (`p=5.4e-4`) | `+0.0236` (`p=5.7e-9`) |

**Interpretation:**
- On `band=main` and inside the Joint model (`Joint Qwen-L16 band` and `full - no_qwen`), Qwen-9B clearly carries non-trivial predictive variance beyond our 75-dim `GameSummary` baseline (`+0.024` across all 23 ROIs, strongest in Visual `+0.036` and Early Visual `+0.044`).
- **Round-2 correction (2026-12-08):** the earlier reading of `band=full` as a model comparison ("`GameSummary + nuisance` significantly outperforms `Qwen-9B + nuisance`") and its mechanism (the random search shifting weight away from the nuisance bands) are withdrawn. `band=full` totals are computed on different TR sets (Qwen drops 4–9% of TRs) and are not a ranking; see the row-matched nuisance-only control in `audit2/reruns/neural/NUISANCE_CONTROL.md` and the score definitions in `EQUATIONS.md`. The `Joint` rows are band-score differences within one fit, not controlled estimates.

---

## 5. NOT TESTED Items (with Compute Requirements)

1. Full 21-subject × 52-layer refit from raw/aligned inputs (`~$200–$210` on Modal A10G, exceeds `$15` cap).
2. Scaling `base_nuisance_reward`, `base_sprite_grid`, and `base_bow_text` beyond `sub-13` (`20 × 3 = 60` fits ≈ `$10.50`, exceeded remaining budget after `GameSummary` + Joint models).
3. Remaining 4 subjects (`sub-29..32`) in the Joint model (`n=17/21` completed under the `$12` stop threshold; 4 fits ≈ `$0.84`).
4. Optional Step 6 (`space/reproduce.sh` behavioural rerun on Modal CPU): skipped per brief rule requiring `≥ $1.50` remaining after Step 5.
