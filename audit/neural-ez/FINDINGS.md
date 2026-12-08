# Audit Report: EfficientZero (Inv 3), Brain Alignment Results (Inv 7), and Missing/Zero-Filled Features (Inv 8)

> **Note:** For authoritative final status classifications, see [`../AUDIT_REPORT.md`](../AUDIT_REPORT.md). Paths below correspond to `space/` layout (`data/`, `out/`, `audit/`).

**Scope & boundary:** Static code/config/manifest inspection, CPU checkpoint loading, `.alignment.json` metadata audit (all 592 files), `sub-13`/`sub-14` NPZ inspection, and chunked results-level verification of `results/neural/master_encoding_data.csv` (SHA-256 `d05df357a1f4fdf24deac0f3e8cca9f6d568f3f15a090d4be6446064def9ea70`, 3,390,174 rows). No encoding models were re-fit (requires ~39–139 GB aligned inputs + GPU/high-RAM VM; see §5).

---

## 1. Claim Matrix

| ID | Claim | Source location | Original | Reproduced | Status | Confidence | Evidence file |
|---|---|---|---|---|---|---|---|
| EZ-1 | EZ ingests per-sprite-type binary channels (same as DDQN) | App. B.4 p.18 | Per-sprite binary channels, native H×W | All 6 released `Train.log`s: `obs_shape=[3,96,96]`, `gray_scale=False`, `n_stack=4` (RGB); `observations.py` renders RGB | **FALSIFIED** (for released checkpoints & code) | High | `audit/neural-ez/ez_ddqn_architecture.json` |
| EZ-2 | EZ uses a 12-level schedule (3 warmup + 9 eval) | App. B.4 p.18 | 12 levels (3 warmup) | All 6 `Train.log`s: `curriculum.levels=[9,10,11,12,0..8]` (13 levels, 4 warmup) | **FALSIFIED** (for released checkpoints) | High | `audit/neural-ez/ez_ddqn_architecture.json` |
| EZ-3 | Independent per-game 256-config Hyperband sweep for EZ (12 game-cohorts) | App. B.4 p.18 | Per-game tuned hparams across 12 game-cohorts | Only 6 `vgfmri4` checkpoints exist (0 `vgfmri3`); all 6 `Train.log`s have identical hparams (`lr=0.001`, `discount=0.988053892081`, `seed=0`) | **FALSIFIED** (for released checkpoints) / **NOT REPRODUCIBLE** (`vgfmri3` missing) | High | `audit/neural-ez/ez_ddqn_architecture.json` |
| EZ-4 | 11 EZ analysis layers map deterministically to 15 extractor hooks & producing checkpoints | §4 p.7, Fig. 5A, App. B.4 | 11 numeric layers `0..10` (`n_layers=15`) | 11 hooks in `sub-13/efficientzero.npz` = 4 rep + 7 initial value/policy (`trace_layers.json`); layer 0–10 ROI profile fits that order (peak `L3` Early Visual `r=0.0124`), but archived EZ `.npz` results are absent | **NOT REPRODUCIBLE** / **INCONCLUSIVE** | High | `audit/neural-ez/ez_ddqn_architecture.json`, `audit/neural-ez/master_csv_summary.json` |
| NE-1 | LRMs reach `r ≈ 0.07–0.10` in Visual & Early Visual; EZ < 0.015; 35B-A3B strongest | §4.1 p.8–9, Fig. 5A–B | Visual/Early Visual `0.07–0.10`; EZ `<0.015`; Qwen3.5-35B best | Visual `0.042–0.072`, Early Visual `0.060–0.103` (35B `0.0719`/`0.1025`, 9B `0.0669`/`0.0999`, 27B `0.0629`/`0.0953`); EZ group max `0.01275` | **VERIFIED** (from released CSV) | High | `audit/neural-ez/headline_group_scores.csv` |
| NE-2 | EZ per-ROI encoding accuracy is uniformly `r < 0.01` | Fig. S19 caption p.36 | `r < 0.01` across all 23 ROIs | 12/23 ROIs exceed `0.01` under Fig. S19's per-subject best-layer rule (CUN `0.0216`, CAL `0.0208`, IPG `0.0190`, LING `0.0185`); 3/23 exceed `0.01` even at group-best layer | **FALSIFIED** / **REPORTING ERROR** | High | `audit/neural-ez/verify_paper_numbers_and_ci.py` |
| NE-3 | Fig. 5C shuffle/untrained controls computed on Qwen3.5-35B-A3B's best layer | Fig. 5C caption p.8 | Caption: `Qwen3.5-35B-A3B`'s best layer; plot labels: `Q-9B (L16)` | `master_encoding_data.csv` contains ONLY `qwen35_9b` layer 16 shuffles (0 `35B` shuffles); `plots.py` `plot_permutation` actually plots max across 32 layers (`9B`) and 7 layers (`9B_random`), not L16 | **REPORTING ERROR** | High | `audit/neural-ez/controls_summary.csv` |
| NE-4 | Trained LRMs exceed random-init by `6.4–6.9×` (`paired t > 14, p < 10^-11, n=21`) | Intro p.3, App. C.7.3 p.32, Fig. S27 | `6.4–6.9×`, `t > 14`, `p < 10^-11` | On matched 7 layers per-ROI best (`band=main`): `6.61–7.06×`, `t=15.55–16.86`, `p ≤ 1.24e-12` (note: under `band=full`, only `1.50–1.70×`) | **VERIFIED** (with metric caveat) | High | `audit/neural-ez/deep_checks.py` |
| NE-5 | Temporal-shuffle controls substantially reduce encoding accuracy | §4.2 p.9, Fig. 5C | Substantial drop across regions | On `9B` L16 (`band=main`): `shuf_games` `-0.0008..0.0035`, `shuf_levels` `-0.0008..0.0018`, `shuf_plays` `0.0043..0.0301` vs `9B` `0.0197..0.0947` | **VERIFIED** (for `9B` L16) | High | `audit/neural-ez/controls_summary.csv` |
| NE-6 | HRR > DDQN in 19/23 ROIs (one-sided sign test `p < 0.002`) | Fig. S22 p.38 | 19/23 ROIs, `p < 0.002` (DDQN `fc1`) | Exact match at DDQN `layer_idx=2` (`19/23, p=0.00130`), proving `layer_idx=2` is `fc1`; fails vs DDQN best-layer-per-ROI (`14/23, p=0.202`) | **VERIFIED** (for `fc1`; sensitive to layer choice) | High | `audit/neural-ez/deep_checks.py` |
| NE-7 | `vgfmri3` vs `vgfmri4` encoding accuracy indistinguishable (`n=11` vs `n=21`) | Fig. S24 p.39 | 18 n.s. Welch t-tests | `master_encoding_data.csv` has 0 `sub-01..11` rows; `results/neural/encoding/sub-01..11` has only 3 L16 files/subject (not all 7 layers of 9B/27B/35B) | **NOT REPRODUCIBLE** (from released CSV) | High | `audit/neural-ez/master_csv_summary.json` |
| NE-8 | Best-layer encoding protocol isolates cognitive processes & matches dimensionality across models | §4–5, App. B.6 | Best layer via CV; equal PCA dims (`N_TRs/4`) | `plots.py` selects best layer on held-out test `r` without nested CV; EZ FC layers (dim 6–32) bypass PCA; no visual/object/reward/BoW baselines; `fit_condition` unrecorded in CSV | **METHODOLOGICAL LIMITATION** | High | `audit/neural-ez/layer_selection_sensitivity.csv`, `budget_parity_and_partitions.csv` |
| NE-9 | Complete coverage except 2 headline cells (`qwen35_27b/sub-20/L23`, `dsv32/sub-31/L61`) | `archived-encoding-table.json`, `reproduction-limits.md` | 2 missing cells; zero-filled intervals explicit | 2 missing headline cells confirmed; `dsv4_flash` also lacks 2 raw `.pt` games on `sub-14` (`485/1461 = 33.2%` TRs zero-filled/excluded); `qwen35_27b_sugorc` stops at L32/64; excluding affected subjects preserves rankings | **VERIFIED** (2 cells) / **REPORTING ERROR** (`dsv4_flash` `sub-14` omission unreported) | High | `audit/neural-ez/alignment_coverage_summary.csv`, `deep_checks.py` |

---

## 2. Investigation 3 — EfficientZero (and DDQN Checkpoints)

### 2.1 Checkpoint inventory, hashes, and provenance
- **EfficientZero (`data/checkpoints/efficientzero/`):** Exactly **6** checkpoints exist (`avoidGeorge_vgfmri4` step 120k, `bait_vgfmri4` 180k, `chase_vgfmri4` 190k, `helper_vgfmri4` 180k, `lemmings_vgfmri4` 180k, `zelda_vgfmri4` 180k), all `seed=0` from `2026-01-13`–`14`. All 6 match their `manifest.jsonl.gz` SHA-256 hashes and load cleanly on CPU (`7,835,080` parameters each). **Zero `vgfmri3` EZ checkpoints** exist, despite 2,592 `features/efficientzero/vgfmri3-minimal-complete/` trace files and `sub-01..11` aligned `.npz` files being in the dataset.
- **DDQN (`data/checkpoints/ddqn/`):** Only **1** checkpoint exists (`avoidGeorge_vgfmri4/trial-01/sequential.pt`, SHA-256 verified). Loading it on CPU shows `cnn.0` `(32, 24, 3, 3)` + `BatchNorm2d(32)` + `cnn.3` `(64, 32, 3, 3)` + `BatchNorm2d(64)` + `classifier.0` `(512, 1024)` + `classifier.2` `(6, 512)`. This matches **neither** `GridDQN` (`GroupNorm`, `bias=False`, `256`-dim `fc1` — which `sub-13/model-features/ddqn.npz` actually uses: `ddqn_layer_dims=[8064, 16128, 256, 6]`) **nor** legacy `DQN` (3 conv layers). All other 11 game-cohort DDQN checkpoints are absent.

### 2.2 Architecture, hooks, and layer mapping
Loading the EZ architecture on CPU (`inspect_ez_checkpoints.py`) yields **100 `named_modules`** and **69 traceable leaf hooks** (`ActivationTraceRecorder`). `trace_layers.json` selects **15** hooks (`n_layers=15` in `master_encoding_data.csv`), and `prepare_inputs.py` / `align_efficientzero.py` / `sub-13/efficientzero.npz` split them into **11 `initial`-phase hooks** (4 `representation` + 7 `value_policy`) and 4 omitted `recurrent`-phase `dynamics/reward` hooks:
- `0..3` (`representation.*`): `downsample_net.resblocks1.0` (73,728), `resblocks2.0` (36,864), `resblocks3.0` (9,216), `resblocks.0` (2,304)
- `4..10` (`value_policy.*`): `resblocks.0` (2,304), `fc_values.0.{0,1,3}` (32, 32, 601), `fc_policy.{0,1,3}` (32, 32, 6)

In `master_encoding_data.csv`, `ez` has `layer_idx = 0..10` (`layer_depth = layer_idx / 14`). Layers `0–4` show Early Visual `r = 0.0072–0.0124` (peaking at `layer_idx = 3`, matching §4.1 *"EfficientZero's representation network"*), `5–7` drop to `0.0009–0.0045`, and `8–10` have negative Early Visual/Visual `r` (`-0.0012..-0.0037`) while peaking in Motor (`0.0030` at `layer_idx = 9`). This empirical profile is consistent with the 11-hook order above, **but** because `results/neural/encoding/` contains zero EZ/DDQN/HRR `.npz` files, the numeric label mapping for EZ remains unverified (`NOT REPRODUCIBLE`). For DDQN (`layer_idx = 0,1,2`, `n_layers = 4`), Figure S22 (`HRR > DDQN` in `19/23` ROIs, `p = 0.0013`) matches `layer_idx = 2` uniquely, identifying `0,1,2 = conv1, conv2, fc1` (`q_values` omitted).

### 2.3 Configs vs Methods B.4 & Bias Assessment
All 6 EZ `Train.log` files contradict Appendix B.4 on three points: (1) **RGB pixels** (`[3, 96, 96]` × 4 stack) instead of per-sprite binary channels (`observations.py` also renders RGB); (2) **13-level curriculum** (`[9,10,11,12,0..8]`, 4 warmup levels) instead of 12 (3 warmup); (3) **identical un-tuned hyperparameters** across all 6 games (`lr=0.001`, `discount=0.988053892081`, `seed=0`) instead of independent 256-config Hyperband sweeps. Using resized RGB + untuned defaults could depress EZ's learned representations relative to a tuned sprite-channel EZ, while having 11 vs 32–64 layers gives EZ fewer layer-selection opportunities; however, even under matched `k=3` or median-layer budgets, EZ (`r = 0.0022–0.0045`) remains ~7–15× below LRMs (`0.025–0.050`).

---

## 3. Investigation 7 — Brain Alignment at the Results Level

### 3.1 Protocol & Leakage Findings (`process_bold.py`, `encoding.py`, `plots.py`)
- **Targets & preprocessing:** Voxelwise BOLD (`~60k–70k` voxels in MNI 2 mm; TR = 2.0 s), 8 mm FWHM smoothing, 14 fMRIPrep confounds + 1/128 Hz high-pass + linear detrending, **global scalar AR(1) whitening** (median `rho` across all voxels, dropping volume 0), within-run voxel z-scoring.
- **CV & fold leakage:** 3 outer partitions (`levels 0–2`, `3–5`, `6–8`). Inspecting `sub-13/samples.npz` shows each partition sits in **separate scanner runs** (Runs 1–2 = P0, 3–4 = P1, 5–6 = P2), preventing cross-partition hemodynamic bleed. Within each fold, `zscore_by_train` and PCA (`n_components = int(0.95 * n_train) // 4`, e.g., `232` components -> `928` lagged features for `LAGS=[2,3,4,5]`) are fit on outer train only and reused across inner `GroupRidgeCV` folds (`alphas = logspace(-5, 10, 20)`, 100 random-search iterations). Note: EZ FC layers (`dim ≤ 32`) bypass PCA (`≤ 128` lagged features), violating B.6's equal-dimensionality claim.
- **No noise ceiling** (C.8.1) and **no simple baselines** in release/code: `nuisance.npz` contains `keystates`, `scores`, `score_deltas`, `time_in_play`, `time_in_experiment`, yet `scores`/`score_deltas` are unused; there are **no** pixel/motion-energy, object-position, or bag-of-words/text baselines.
- **In-sample best-layer leakage in `plots.py`:** `plot_groups` (`_per_subject_selected_layer_roi`, Figs. 5A–B) picks the best layer per ROI using **all 21 subjects × 3 test partitions**; `plot_aggregate`/`plot_rois`/`plot_permutation` pick each subject's max-`r` layer on held-out test scores (`per_subject_best_layer_rois`).

### 3.2 Quantitative Layer-Selection Sensitivity, Hierarchical Uncertainty & Controls (23 ROIs, `n=21`, `band=main`)
| Model | `k` | `best_all` (95% CI, subj) | `best_k11` | `best_k3` | `mid_k1` | `median_all` | `LOSO` | `LOPO` | Partition range (`min..max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ddqn` | 3 | `0.00393` (`0.0032–0.0046`) | `0.00393` | `0.00393` | `0.00148` | `0.00142` | `0.00269` | `0.00254` | `0.00151..0.00428` |
| `ez` | 11 | `0.00682` (`0.0054–0.0083`) | `0.00682` | `0.00445` | `0.00130` | `0.00224` | `0.00390` | `0.00452` | `0.00207..0.00500` |
| `hrr` | 1 | `0.00373` (`0.0028–0.0048`) | `0.00373` | `0.00373` | `0.00373` | `0.00373` | `0.00373` | `0.00373` | `0.00117..0.00608` |
| `qwen35_9b` | 32 | `0.04936` (`0.0434–0.0547`) | `0.04731` | `0.04481` | `0.04367` | `0.03838` | `0.04711` | `0.04800` | `0.04560..0.04943` |
| `qwen35_27b` | 64 | `0.04578` (`0.0409–0.0507`) | `0.04426` | `0.04062` | `0.04002` | `0.03719` | `0.04213` | `0.04347` | `0.04131..0.04530` |
| `qwen35_35b_a3b` | 40 | `0.05428` (`0.0485–0.0607`) | `0.05223` | `0.05037` | `0.05037` | `0.04536` | `0.05169` | `0.05231` | `0.05026..0.05388` |
| `qwen35_122b_a10b` | 48 | `0.03599` (`0.0314–0.0400`) | `0.03494` | `0.03158` | `0.03151` | `0.02191` | `0.03432` | `0.03427` | `0.03143..0.03929` |
| `dsv32` | 61 | `0.02937` (`0.0252–0.0337`) | `0.02729` | `0.02594` | `0.02542` | `0.02042` | `0.02740` | `0.02698` | `0.02191..0.03338` |
| `dsv4_flash` | 43 | `0.03803` (`0.0343–0.0423`) | `0.03722` | `0.03353` | `0.03302` | `0.03149` | `0.03583` | `0.03551` | `0.03169..0.03866` |
| `dsv4_pro` | 61 | `0.02989` (`0.0259–0.0340`) | `0.02859` | `0.02789` | `0.02789` | `0.02043` | `0.02818` | `0.02643` | `0.02156..0.03293` |

- **Layer selection inflates absolute `r`** by `+0.0065..+0.0141` (`best_all` vs `median_all`) and `+0.0017..+0.0037` (`best_all` vs `LOSO`) for LRMs (and `+75%` relative for EZ, `0.00682` vs `0.00390`). However, **equalizing layer-selection budgets** (`k=3` or `k=1` or `median_all` or nested `LOSO`/`LOPO`) preserves a **6–15× LRM advantage** over RL baselines.
- **Process vs Representation:** Better fMRI prediction here **does NOT support "more human-like cognitive processes"**; it establishes **stronger linear predictive alignment of static, passively observed game-state representations** under this protocol (as §4.2–5 partially concede: context is reset per step with zero generated reasoning, invariant to prompt knowledge and 90% history truncation, largest gap in Early Visual `0.103` vs `0.013`, and unbenchmarked against pixel/object-coordinate/BoW baselines).

---

## 4. Investigation 8 — Missing and Zero-Filled Features

1. **Results CSV (`master_encoding_data.csv`):**
   - Headline 21-subject `main` band: `2 / 6,468` cells missing (`qwen35_27b/sub-20/L23`, `dsv32/sub-31/L61`); both absent from `results/neural/encoding/` too.
   - Non-headline anomalies: `qwen35_27b_sugorc` has only 7 layers `[1,5,11,16,21,27,32]` (missing top half 43, 53, 64 present in `sugmin`); `qwen35_35b_a3b` `attn`/`mlp` (`n=4`) miss 11/160 and 9/160 cells; `ds32b_mt` `attn`/`mlp` (`n=4`) miss 7/256 and 64/256 cells. `sub-01..11` are absent from the CSV.
2. **Feature archives (all 592 `.alignment.json` files):**
   - **LRMs (`sub-12..32`, 21 subjects):** 6 of 7 headline LRMs + all ablations/controls share the **exact same** missingness: **105 plays / 272 samples out of 30,918 (`0.880%`)**, verified 100% (`105/105`) to be zero-keypress human episodes (`actions == []`).
   - **`deepseek-v4-flash` outlier:** **182 missing plays / 752 missing samples (`2.432%`, 2.76× higher, `p << 10^-10`)** because raw `helper_vgfmri4.pt` and `lemmings_vgfmri4.pt` are absent for `sub-14` (`485 / 1,461 = 33.2%` of `sub-14` zero-filled and excluded via `valid_mask`). On `sub-14`, every other LRM scores `+1.44..+1.97 SD` above its 20-subject mean, whereas `dsv4_flash` drops to `+0.96 SD` (`0.0469`, below `dsv4_pro` `0.0478`).
   - **Baselines:** `efficientzero` = `0 / 46,581` missing across all 32 subjects; `ddqn` = `unknown` on `sub-12..32` (`sub-13` checked: 0 zero rows) and `30.52%` missing (`4,780 / 15,663`, `plaqueAttack` 100% absent) on `sub-01..11`; `hrr` = `100%` missing on `sub-02` (`1,482/1,482`), `unknown` on 29 subjects.
3. **Code path & ranking robustness:** `align_llm.py` zero-fills missing plays and leading empty TRs; `encoding.py` drops zero-sum rows (`valid_mask`) from `train_mask`/`test_mask` (so different models test on slightly different `Y_test` sets, and `sub-14` `dsv4_flash` omits 2 of 6 games). Excluding `sub-14`, `sub-20`, `sub-31` or missing layers `L23`/`L61` **does not change** the 10-model ranking (`35B > 9B > 27B > V4-Flash > 122B > V4-Pro > V3.2 >> EZ > DDQN > HRR`).

---

## 5. NOT TESTED / Re-fit Resource Estimate

The following require re-fitting `encoding.py` (`bold.npz` + `model-features`) and remain **NOT TESTED**:
1. Exact numerical reproduction of `master_encoding_data.csv` (and verifying its unknown `fit_condition` and EZ/DDQN numeric layer mapping).
2. Re-fitting EZ with sprite-channel observations / tuned hyperparameters, and testing simple non-neural baselines (pixels, object coordinates, `scores`/`score_deltas`, BoW) against LRMs on identical `Y_test` TR masks (fixing `sub-14` V4-Flash's missing-game asymmetry and nested LOPO layer selection).

**VM / Compute Quote (verified from `manifest.jsonl.gz`):**
- **Targeted 21-subject re-fit** (BOLD `26.25 GB` + samples/nuisance `0.62 MB` + EZ `1.55 GB` + DDQN `1.90 GB` + HRR `0.01 GB` + `qwen3.5-9b` `9.72 GB` + new simple baselines): **~39.5 GB download**, **~1,008 fits** (~48 layers × 21 subjects). Needs **1× GPU VM (≥24 GB VRAM, ≥32 GB RAM, ≥120 GB disk)** using `himalaya` `torch_cuda`: **~1.5–4 GPU-hours** (vs ~150–400 CPU-hours).
- **Full 7-LRM + 3-baseline re-fit** (all 364 layers × 21 subjects): **139.11 GB download**, **7,642 fits**, **≥250 GB disk**, **~12–30 GPU-hours**.
