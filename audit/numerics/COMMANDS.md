# Commands — `audit/numerics/`

Run all commands from the Space root after `./reproduce.sh` (which downloads `data/` and builds `out/`). Scripts `06` and `07` (inset bars only) also use the paper PDF downloaded by `AUDIT_EXTRAS=1 ./reproduce.sh`.

```bash
# 1. Inventory of retained-episode-table.csv vs rebuilt CSV and all 193 LRM raw traces
set -o pipefail; nice -n 10 .venv/bin/python -u audit/numerics/01_audit_lrm_and_csv.py 2>&1 | tee audit/numerics/01_audit_lrm_and_csv.log

# 2. Solve rates across all definitions & Table S0a exact reconstruction
.venv/bin/python audit/numerics/02_audit_success_rates.py | tee audit/numerics/02_audit_success_rates.log

# 3. Full human replay inventory (192 files), Table S0b (p. 35), and Fig S17 prefix trie
nice -n 10 .venv/bin/python -u audit/numerics/03_audit_human_inventory.py 2>&1 | tee audit/numerics/03_audit_human_inventory.log

# 4. Execution medians/EMDs (§3.2) and human clustering/0-keypress/missingness sensitivity
.venv/bin/python audit/numerics/04_audit_execution_and_human_stats.py | tee audit/numerics/04_audit_execution_and_human_stats.log

# 5. Paper sweep: Fig S4/S5 KM insets, C.4 action-only >50%, DDQN history, C.5 V3.2 minimal trace
.venv/bin/python audit/numerics/05_audit_paper_sweep.py | tee audit/numerics/05_audit_paper_sweep.log

# 6. Extract vector coordinates/bars from PDF figures (Fig S7, S9, S23) — requires AUDIT_EXTRAS=1
.venv/bin/python audit/numerics/06_extract_pdf_figure_coords.py
.venv/bin/python audit/numerics/06b_s23_implied_emd.py | tee audit/numerics/06b_s23_implied_emd.log   # Fig S23: implied EMD per marker

# 7. Verify all 99 EZ rows (0..12), Qwen-9B bait_vgfmri4 W&B row, and (if PDF present) Fig 3 inset bars
.venv/bin/python audit/numerics/07_audit_fig3_and_ez_empa.py | tee audit/numerics/07_audit_fig3_and_ez_empa.log
```
