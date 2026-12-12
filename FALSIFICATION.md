# Falsification Entries: arXiv 2605.08019 ("Reason to Play")

> **Corrections (2026-12-08):** see `CORRECTIONS.md`. Nothing in this dossier's verdicts changed; the corrections concern the neural re-fit provenance, the EMPA CI, one cost figure and rank wording elsewhere in the report.

**Paper:** *Reason to Play: Behavioral and Brain Alignment Between Frontier LRMs and Human Game Learners* ([arXiv:2605.08019v1](https://arxiv.org/abs/2605.08019), 8 May 2026)  
**Overall verdict:** **FALSIFIED (partial, precisely scoped)** — Table S0/§3.1 DeepSeek V4-Flash results come from a released-table discrepancy tied to checkpoint-resumed runs (and spread to §3.2, Figs S5/S7/S9/S11 and Table S0a; Fig S23 is probably affected too but could not be verified); two additional descriptive claims ("dramatic and uniform collapse" in C.4; "holding the evaluation protocol constant" in §2) are also falsified on the released replays. The paper's main behavioural ordering (LRMs closer to humans than deep RL) remains supported on the paper's metric.  
**Main script that shows the problem:** [`scripts/check_lrm_steps.py`](scripts/check_lrm_steps.py) (with [`scripts/check_audit_claims.py`](scripts/check_audit_claims.py), [`scripts/06_controls.py`](scripts/06_controls.py), [`scripts/plot_v4_flash_defect.py`](scripts/plot_v4_flash_defect.py), and [`audit/numerics/01_audit_lrm_and_csv.py`](audit/numerics/01_audit_lrm_and_csv.py))  
**Secondary falsification scripts:** [`audit/ablation-claims/ablation_metrics.py`](audit/ablation-claims/ablation_metrics.py) · [`audit/ablation-claims/audit_lrm_replays.py`](audit/ablation-claims/audit_lrm_replays.py) · [`audit/numerics/06_extract_pdf_figure_coords.py`](audit/numerics/06_extract_pdf_figure_coords.py) · [`audit/numerics/06b_s23_implied_emd.py`](audit/numerics/06b_s23_implied_emd.py)

---

## Primary Falsification: DeepSeek V4-Flash Released-Table Discrepancy

**What kind of problem it is:** A discrepancy between the authors' released summary CSV (`retained-episode-table.csv`) and the released replays, found only in checkpoint-resumed runs (`meta.resumed_at_level` set on 11/12 DeepSeek V4-Flash `copied-reasoning/elaborate` runs; 0/84 other headline runs, 0/96 `action-only` runs, 0/1 `minimal` runs). **Mechanism is a hypothesis, not established:** the exporter at `d94b686` reproduces the replays, so an earlier export path may have counted the copied pre-resume history twice and keyed episodes by `(level, attempt)`; no paper-era table or exporter was available to confirm this, and which figures consumed this exact file is likewise inferred from matching values.

### 1. The Paper's Claims Affected
- **§3.1 (p. 6), Fig 3 (p. 5), Fig S7 (p. 21):** DeepSeek V4-Flash discovery EMD to humans = **`0.65`** (`0.6467` in PDF vector bars), calling V4-Flash the **"least human-like"** of all 8 LRMs and concluding that EMPA (`0.49`) is **"worse than every LRM except DeepSeek V4-Flash"**.
- **§3.2 (p. 6), Fig S9 (p. 22):** V4-Flash execution median **`64.5`** and execution EMD **`0.96`** (`ln`; `0.9009` in Fig S9 PDF bars).
- **Fig S5 (p. 21), Fig S11 (p. 23):** V4-Flash KM survival inset **`60%`** (`70/117` from duplicate `zelda_vgfmri3`) and 1,600-step capability endpoint **`530.8`** (`5.31 × 100`).
- **Fig S23 (p. 38):** V4-Flash behavioural similarity `1/(1+EMD)` (the caption's axis definition) is plotted at **`x = 0.6457`**, i.e. an implied `EMD = 0.549`, the leftmost (least similar) LRM; the EMPA/HRR point sits at `x = 0.7509` (`0.332`). See the S23 note below: this is **not** the Fig 3 value and we could not verify that S23 inherits the discrepancy.
- **Appendix C.6, Table S0a (p. 31):** Every V4-Flash per-game discovery median (Bait `76`, Chase `86`, Helper `120`, Lemmings `168`, Zelda `54`, Plaque Attack `142`, Avoid George `200`, AVG `121`) and Zelda denominator (`91% = 21/23`).

### 2. What Actually Happens in the Raw Gameplay Traces
Rebuilding the episode table directly from the raw replays (`csbotos/reason-to-play@0c674c3`, `behavior/lrm/`) using both the authors' exporter (`analysis.behavioral.episodes`) and an independent parser ([`scripts/check_lrm_steps.py`](scripts/check_lrm_steps.py)) overturns every V4-Flash number:

- **Discovery EMD drops by half:** `0.647 [0.350, 1.051]` (released CSV) &rarr; **`0.331 [0.142, 0.765]`** (rebuilt from raw traces).
- **Ordering reverses:** V4-Flash moves from **8/8 (worst LRM)** to **3rd of 8 LRMs**, below EMPA (`0.508`) in point estimate (**8/8 LRMs** < EMPA, not 7/8).
- **Spread across §3.2 and supplementary figures:**
  - **§3.2 / Fig S9:** Rebuilt V4-Flash execution median is **`57.0`**, execution EMD **`0.626`** (down from `0.96` / `0.901`).
  - **Fig S5 / Fig S11:** Rebuilt V4-Flash KM survival is **`59%`** (`64/108`), capability @1600 steps is **`5.25`** levels (`525.0` under `plots.py:224`'s `×100` label bug).
  - **Fig S23 (not verified):** see the note below the table of per-game cells.
- **Table S0a per-game V4-Flash cells** (all generated from the discrepant released CSV; for the other 7 LRMs in the `copied-reasoning/elaborate` condition, discovery steps match the raw traces on **312/312** solved levels, and 369 of 370 released level rows are identical to the traces; the one exception is an extra Qwen3.5-9B row, `bait_vgfmri4` level 2, 1 step, incomplete, which has no replay and no effect on EMD):

| Game | Paper Table S0a | Released CSV (`retained-episode-table.csv`) | Rebuilt from Raw Traces |
|---|---|---|---|
| **Bait** | `94% / 76 (61–106)` | `94.1% (16/17) / 76.0 (60.8–106.5)` | `94.1% (16/17) / 42.0 (34.8–59.2)` |
| **Chase** | `80% / 86 (46–124)` | `80.0% (8/10) / 86.0 (45.5–124.5)` | `80.0% (8/10) / 64.5 (22.8–112.2)` |
| **Helper** | `91% / 120 (99–149)` | `90.9% (10/11) / 120.0 (98.8–149.2)` | `90.9% (10/11) / 65.5 (58.5–83.8)` |
| **Lemmings** | `82% / 168 (158–185)` | `81.8% (9/11) / 168.0 (158.0–185.0)` | `81.8% (9/11) / 163.0 (79.0–185.0)` |
| **Zelda** | `91% / 54 (49–68)` | `91.3% (21/23) / 54.0 (49.0–68.0)` *(dup!)* | `93.8% (15/16) / 43.0 (35.5–53.5)` |
| **Plaque Attack** | `83% / 142 (121–170)` | `83.3% (5/6) / 142.0 (121.0–170.0)` | `83.3% (5/6) / 121.0 (93.0–121.0)` |
| **Avoid George** | `50% / 200 (200–200)` | `50.0% (1/2) / 200.0 (200.0–200.0)` | `50.0% (1/2) / 100.0 (100.0–100.0)` |

**Note on Fig S23 (not verified).** S23 plots behavioural similarity `1/(1+EMD)` ("log-space Wasserstein on discovery times, observed wins only") against fMRI encoding accuracy. Reading the marker positions from the PDF ([`audit/numerics/06b_s23_implied_emd.py`](audit/numerics/06b_s23_implied_emd.py), [log](audit/numerics/06b_s23_implied_emd.log)) gives these implied EMDs:

| Point | DDQN | EfficientZero | EMPA/HRR | V3.2 | **V4-Flash** | V4-Pro | Q-9B | Q-27B | Q-35B | Q-122B |
|---|---|---|---|---|---|---|---|---|---|---|
| S23, implied EMD | 2.908 | 3.066 | 0.332 | 0.248 | **0.549** | 0.334 | 0.332 | 0.271 | 0.368 | 0.182 |
| Fig 3 / §3.1 EMD (released table) | 3.065 | 3.223 | 0.487 | 0.349 | **0.647** | 0.281 | 0.286 | 0.392 | 0.377 | 0.319 |

S23 therefore does not use the Fig 3 EMD (V4-Flash would sit at `x = 0.607` with `0.647`), and most of its other points do not match their Fig 3 values either, so we could not reconcile S23 with the Fig 3 EMD. V4-Flash is the leftmost LRM in S23, which would fit an inflated value, but we cannot confirm that S23 inherits the released-table discrepancy. For illustration only: with the rebuilt Fig 3 EMD `0.331` the point would be at `1/(1+0.331) = 0.751`, level with V4-Pro and Qwen-9B.

### 3. Root Cause & Controlled Substitutions
[`scripts/check_lrm_steps.py`](scripts/check_lrm_steps.py) and [`audit/numerics/01_audit_lrm_and_csv.py`](audit/numerics/01_audit_lrm_and_csv.py) compare all 193 raw LRM replay files against `retained-episode-table.csv`:
1. **Pre-resume steps doubled (`2.000×`):** Across the 11 resumed V4-Flash runs, **33 of the 37** levels strictly before `resumed_at_level` (all 37 are solved levels) have exactly `2.0000×` the raw trace discovery steps (classification by discovery steps: **33 doubled / 3 equal / 1 other**). The 3 equal (`1.0000×`) are `lemmings_vgfmri4` L1 and `chase_vgfmri3` L1–L2; the 1 other is `lemmings_vgfmri4` L0 (`1.1774×`). By total steps per level the split is **32 / 3 / 2**: `chase_vgfmri3` L0 is `1.5×` (its discovery steps are exactly `2.0×`) and `lemmings_vgfmri4` L0 is `1.089×`. The earlier wording "the other four are equal" was wrong.
2. **`(level, attempt)` merging at `resumed_at_level`:** Resuming restarts attempt indices, merging separate episodes sharing `(level, attempt)` (all 11 resume-level rows have a different episode count; 5 of the 10 solved ones also have different discovery steps, ratios `0.3785×`–`2.4779×`; total steps per level are equal in all 11). In `chase_vgfmri3` L3, merging changed the outcome sequence from `['loss','loss','incomplete','win','loss','win','win']` (disc=317) to `['win','loss','win','win']` (disc=120).
3. **Duplicate `zelda_vgfmri3` row:** `retained-episode-table.csv` includes `zelda_vgfmri3` twice (`93n9qn3u` from S3 and `z8u8dz54` from W&B, differing at L6 `[46]` vs `[1]` incomplete).
4. **Controlled substitution ([`scripts/06_controls.py`](scripts/06_controls.py), [control results](results/controls_emd.csv)).** Dropping the duplicate Zelda row raises V4-Flash discovery EMD from `0.647` to `0.695`. Replacing only the V4-Flash rows with trace-rebuilt rows lowers it from `0.647` to **`0.309`**. With the rebuilt human data, including unclamped zero-keypress rows, the EMD is `0.331`. Replacing the Flash rows explains most of the discrepancy. The export mechanism remains unconfirmed.

![DeepSeek V4-Flash Released vs. Trace Discovery Steps](figures/v4_flash_released_vs_trace.png)

---

## Secondary Falsification 1: "Dramatic and Uniform Collapse" Without Reasoning (C.4, Fig S16)

- **Paper claim (Appendix C.4, p. 29; Fig S16):** Removing reasoning traces in `action-only` causes a *"dramatic and uniform collapse across all models and games"* (13%–31% solve rate vs 11%–65% in `copied-reasoning`), with *"no model exceed[ing] 50% on any game-cohort pair"*.
- **Script that shows the problem:** [`audit/ablation-claims/ablation_metrics.py`](audit/ablation-claims/ablation_metrics.py) (backed by [`audit/ablation-claims/ablation_metrics.csv`](audit/ablation-claims/ablation_metrics.csv) and [`audit/numerics/05_audit_paper_sweep.py`](audit/numerics/05_audit_paper_sweep.py)).
- **What kind of problem it is:** Descriptive overstatement contradicted by the authors' own replay data (plus an arithmetic/reporting error on the ≤50% bound and unacknowledged thinking leakage in DeepSeek V4).
- **Evidence & impact:**
  - **Not uniform:** Qwen3.5-9B **improves** in `action-only` (`11.1%` &rarr; `15.7%`, and reaches `27.8%` in the unreleased `prompted-rationale` rows of `retained-episode-table.csv`), plausibly because none of the `12/12` Qwen3.5-9B `copied-reasoning` runs completed (median 119 decisions; 7 stopped after repeated token-saturated retries, 1 on a parse-retry budget, 4 unfinished with no recorded reason). Across all **96** `(model, game-cohort)` pairs, `action-only` beats `copied-reasoning` on **12/96** pairs and ties on **19/96** (`action-only ≥ copied-reasoning` on **31/96** pairs).
  - **>50% bound wrong:** DeepSeek V4-Pro `action-only` solves **`5/9 = 55.6%`** on `zelda_vgfmri4` (vs `0/9` in `copied-reasoning`, where step 1 crashed).
  - **Thinking not disabled on DeepSeek V4:** In `action-only`, V4-Pro generated `11.4M` reasoning tokens (`26.2%` of steps, mean `988.4` tok/step) and V4-Flash generated `5.1M` (`18.8%` of steps, mean `432.4` tok/step). The causal effect of reasoning content vs context history vs test-time compute remains **NOT TESTED**.

---

## Secondary Falsification 2: "Holding the Evaluation Protocol Constant" Across LRMs (§2, p. 3)

- **Paper claim (§2, p. 3 l.178; §2.3–2.4):** the model suite spans scales and architectures *"while holding the evaluation protocol constant"*.
- **Script that shows the problem:** [`audit/ablation-claims/audit_lrm_replays.py`](audit/ablation-claims/audit_lrm_replays.py) (CSV [`audit/ablation-claims/lrm_runs_summary.csv`](audit/ablation-claims/lrm_runs_summary.csv); cross-checked in [`audit/behavior-stats/inv4_protocol_and_budgets.py`](audit/behavior-stats/inv4_protocol_and_budgets.py)).
- **What kind of problem it is:** Protocol and reporting discrepancy between Methods text and actual replay metadata.
- **Evidence & impact:**
  - Across the 96 `copied-reasoning/elaborate` runs: `max_tokens` varied across `{4096, 8192, 16384, 32768, 65536}`; `api_budget` varied across `{$45, $180, $360, None}`; **9 git hashes** were used across runs; `12/12` Qwen3.5-9B runs and `11/12` V4-Pro runs never completed (all recorded as `outcome="running"`; 8 and 4 of them with a recorded crash reason; V4-Pro logged only `4,865` decisions vs `12,008` for V3.2); and `11/12` V4-Flash runs were resumed from checkpoints.
  - Across `action-only/elaborate`: Qwen3.5-9B used `total_frame_budget=2700` and `max_tokens=4096` instead of `4500` / `16384`.
  - **Impact:** Cross-model capability comparisons (`11%` Qwen-9B, `41%` V4-Pro) and discovery ranks are partly confounded with heterogeneous token/API budgets and crashes.

---

## How to Reproduce These Falsifications

```bash
# Quick check from saved comparison table (no raw data needed):
python scripts/plot_v4_flash_defect.py --from-csv

# Full trace-level verification (run from Space root after ./reproduce.sh):
python scripts/check_lrm_steps.py
python scripts/check_audit_claims.py
python scripts/06_controls.py
python scripts/plot_v4_flash_defect.py

# Secondary falsifications & spread checks (after ./reproduce.sh; 06 needs AUDIT_EXTRAS=1):
python audit/numerics/01_audit_lrm_and_csv.py
python audit/ablation-claims/audit_lrm_replays.py
python audit/ablation-claims/ablation_metrics.py
python audit/numerics/05_audit_paper_sweep.py
python audit/numerics/06_extract_pdf_figure_coords.py
```

Supporting committed evidence:
- [`logs/review/check_lrm_steps_output.txt`](logs/review/check_lrm_steps_output.txt) · [`logs/review/check_audit_claims_output.txt`](logs/review/check_audit_claims_output.txt) · [`results/controls_emd.csv`](results/controls_emd.csv) · [`results/v4_flash_level_comparison.csv`](results/v4_flash_level_comparison.csv)
- [`audit/ablation-claims/ablation_metrics.csv`](audit/ablation-claims/ablation_metrics.csv) · [`audit/ablation-claims/lrm_runs_summary.csv`](audit/ablation-claims/lrm_runs_summary.csv) · [`audit/numerics/05_audit_paper_sweep.log`](audit/numerics/05_audit_paper_sweep.log)
