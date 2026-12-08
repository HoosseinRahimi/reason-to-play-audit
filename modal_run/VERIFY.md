# Verification: Modal re-run vs the committed local run

> **Note (2026-12-08):** this verification compares the Modal re-run with the committed results as they were on 2026-12-06. Afterwards `scripts/analyze.py` was fixed (EMPA is now bootstrapped over its 18 (game, cohort, trial) clusters, not 3) and the EMPA CI row of `results/rebuilt/bootstrap_emd.csv` was replaced by the corrected interval, so the EMPA `ci_lo`/`ci_hi` rows below no longer match the committed file by design; `modal_run/outputs/` is a verbatim snapshot of the pre-fix run. See `CORRECTIONS.md`.

Question: does `./reproduce.sh` (full mode), run from scratch on Modal CPU, regenerate the committed `space/results/`?
Local = `space/results/` and `space/figures/` (produced on the 2-CPU sandbox). Modal = `space/modal_run/outputs/`.
The Modal container started from a copy of `space/` **without** `data/`, `out/`, `results/`, `figures/`, `logs/`, so every output was regenerated (dataset re-downloaded at the pinned revision, upstream re-cloned at the pinned commit via `requirements.txt`).

## Result

**Everything matches.** All 280 compared metric values agree to ≤ 2e-12 (floating-point last digits). The rebuilt episode table `out/episodes_rebuilt.csv` is byte-identical to the local one, and so are all four independent check-script outputs. The bootstrap uses a fixed seed (`analyze.py --seed 0`), so CIs are reproduced exactly (to ~1e-15), not just within Monte-Carlo noise.

| Artefact | Result |
|---|---|
| `out/episodes_rebuilt.csv` (385-chunk rebuild) | byte-identical |
| `results/{controls_emd, diff_ddqn, diff_human, lrm_rows_compare, table_diff_summary, v4_flash_level_comparison}.csv` | byte-identical |
| `results/{rebuilt,released}/{frames_per_step, solve_rates}.csv` | byte-identical |
| `results/{rebuilt,released}/{discovery_emd, bootstrap_emd, bootstrap_diff, execution}.csv` | not byte-identical; same shape and labels, max abs. difference 1.8e-12 (in a large-magnitude column; ≤ 7e-15 elsewhere), i.e. last-digit floating-point rounding (guess: different CPU/BLAS) |
| `logs/review/check_{emd,lrm_steps,human_steps,audit_claims}_output.txt` | byte-identical |
| `figures/v4_flash_released_vs_trace.png` | byte-identical |
| `figures/discovery_curriculum_combined_{rebuilt,rebuilt_ez_warmup}.pdf` | identical drawing streams (files differ only in the embedded creation date) |
| `figures/discovery_curriculum_combined_released.pdf` | **differs from the committed copy** (see below) |

## Headline metrics (selection; full 280-row table in [`verify_full_table.md`](verify_full_table.md))

| metric | local | Modal | abs. diff | match? |
|---|---|---|---|---|
| discovery EMD [rebuilt] DDQN / EMD_PC_warm | 3.389505881 | 3.389505881 | 0.0e+00 | yes |
| discovery EMD [rebuilt] EfficientZero / EMD_PC_warm | 3.244940286 | 3.244940286 | 4.4e-16 | yes |
| discovery EMD [rebuilt] EMPA / EMD_PC_warm | 0.5081967832 | 0.5081967832 | 1.1e-16 | yes |
| discovery EMD [rebuilt] DeepSeek-V3.2 / EMD_PC_warm | 0.3706087615 | 0.3706087615 | 5.6e-17 | yes |
| discovery EMD [rebuilt] DeepSeek V4-Pro / EMD_PC_warm | 0.3023270531 | 0.3023270531 | 0.0e+00 | yes |
| discovery EMD [rebuilt] DeepSeek V4-Flash / EMD_PC_warm | 0.3306389741 | 0.3306389741 | 0.0e+00 | yes |
| discovery EMD [rebuilt] Qwen3.5-9B / EMD_PC_warm | 0.307795098 | 0.307795098 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-27B / EMD_PC_warm | 0.4132473864 | 0.4132473864 | 1.1e-16 | yes |
| discovery EMD [rebuilt] Qwen3.5-35B / EMD_PC_warm | 0.3981806157 | 0.3981806157 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-122B / EMD_PC_warm | 0.340499018 | 0.340499018 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-397B / EMD_PC_warm | 0.3780558914 | 0.3780558914 | 5.6e-17 | yes |
| discovery EMD [released] DDQN / EMD_PC_warm | 3.06544643 | 3.06544643 | 0.0e+00 | yes |
| discovery EMD [released] EfficientZero / EMD_PC_warm | 3.223275886 | 3.223275886 | 0.0e+00 | yes |
| discovery EMD [released] EMPA / EMD_PC_warm | 0.4865323828 | 0.4865323828 | 5.6e-17 | yes |
| discovery EMD [released] DeepSeek-V3.2 / EMD_PC_warm | 0.3489443611 | 0.3489443611 | 5.6e-17 | yes |
| discovery EMD [released] DeepSeek V4-Pro / EMD_PC_warm | 0.2806626527 | 0.2806626527 | 0.0e+00 | yes |
| discovery EMD [released] DeepSeek V4-Flash / EMD_PC_warm | 0.6466653138 | 0.6466653138 | 1.1e-16 | yes |
| discovery EMD [released] Qwen3.5-9B / EMD_PC_warm | 0.2861306977 | 0.2861306977 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-27B / EMD_PC_warm | 0.391582986 | 0.391582986 | 5.6e-17 | yes |
| discovery EMD [released] Qwen3.5-35B / EMD_PC_warm | 0.3765162154 | 0.3765162154 | 5.6e-17 | yes |
| discovery EMD [released] Qwen3.5-122B / EMD_PC_warm | 0.3188346177 | 0.3188346177 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-397B / EMD_PC_warm | 0.356391491 | 0.356391491 | 0.0e+00 | yes |
| solve rate [rebuilt] Human / solve_rate_available | 0.7540509259 | 0.7540509259 | 0.0e+00 | yes |
| solve rate [rebuilt] DDQN / solve_rate_available | 0.3712121212 | 0.3712121212 | 0.0e+00 | yes |
| solve rate [rebuilt] EfficientZero / solve_rate_available | 0.5050505051 | 0.5050505051 | 0.0e+00 | yes |
| solve rate [rebuilt] EMPA / solve_rate_available | 0.6419753086 | 0.6419753086 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek-V3.2 / solve_rate_available | 0.6481481481 | 0.6481481481 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek V4-Pro / solve_rate_available | 0.4074074074 | 0.4074074074 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek V4-Flash / solve_rate_available | 0.5925925926 | 0.5925925926 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-9B / solve_rate_available | 0.1111111111 | 0.1111111111 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-27B / solve_rate_available | 0.4722222222 | 0.4722222222 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-35B / solve_rate_available | 0.3518518519 | 0.3518518519 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-122B / solve_rate_available | 0.3518518519 | 0.3518518519 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-397B / solve_rate_available | 0.5462962963 | 0.5462962963 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Pro / ci_lo | 0.1252635645 | 0.1252635645 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Pro / ci_hi | 0.5686392715 | 0.5686392715 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Flash / ci_lo | 0.3501988908 | 0.3501988908 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Flash / ci_hi | 1.051187874 | 1.051187874 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-9B / ci_lo | 0.1894255563 | 0.1894255563 | 5.6e-17 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-9B / ci_hi | 0.6579256339 | 0.6579256339 | 0.0e+00 | yes |
Further numbers behind the paper's claim, all identical between runs (see the `results/` CSVs): the V4-Flash released-vs-trace table (73 level rows, byte-identical), the controls table (V4-Flash released EMD 0.647 vs rebuilt 0.309–0.331), the table-diff summary (human steps equal in 1570/1713 rows; EZ 67/67 and EMPA 162/162 exact; no LRM key matches, as in the local run), and the check scripts' output (e.g. Max |diff| = 0 against `discovery_emd.csv`).

## One difference, investigated: `discovery_curriculum_combined_released.pdf`

The Modal copy of this figure differs from the one committed in `space/figures/` (about 290 bytes in the plot's drawing stream; some curve paths and the x-axis tick positions of the EZ-curriculum panel shift slightly).
What I checked:

- The input table is the same (all released-table metrics above match to 1e-12), and the upstream code commit is the same (`d94b686`).
- I re-ran the identical plotting command locally today three times on the local copy of the released table. All three give a drawing stream identical to each other **and identical to the Modal one**, and different from the committed PDF.
- So the Modal run reproduces what the pinned code generates now; the committed copy (generated 2026-12-05) came from an earlier state of the working tree that I could not identify. (Unverified guess: the figure was made while the EZ-curriculum inputs differed, e.g. before the EZ warm-up rows were finalised.) The other two figures made the same way are identical.
- Action: the committed figure was not modified here. The plotted data tables behind it (`results/released/*.csv`) are unaffected. Regenerating the committed PDF from the Modal output (`modal_run/outputs/figures/`) would remove the discrepancy; I left that decision to the owner.

## Not verified

- Live LRM API runs, RL training and the fMRI refit are out of scope for this reproduction (the behavioural claim re-analyses released traces).
- Only one Modal run was made, so run-to-run determinism on Modal itself is untested (it is deterministic locally: three identical local plot runs).

## Resolution (6 Dec 2026)
The committed `figures/discovery_curriculum_combined_released.pdf` was replaced with the regenerated one. It is reproduced identically by the Modal run and three fresh local runs; the earlier copy came from an unidentified earlier tree state. The data behind it was unaffected.
