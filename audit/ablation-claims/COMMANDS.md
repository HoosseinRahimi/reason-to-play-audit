# Commands & Provenance (`audit/ablation-claims/`)

Run from the Space root after `./reproduce.sh` (which downloads `data/behavior/lrm/`, `data/results/behavioral/retained-episode-table.csv`, and builds `out/episodes_rebuilt.csv`).

## 1. Stream-parse all 193 LRM replays (metadata, prompts, token counts, costs, crashes)
```bash
nice -n 10 .venv/bin/python audit/ablation-claims/audit_lrm_replays.py
```
Outputs:
- `audit/ablation-claims/lrm_runs_summary.csv` (193 rows, one per replay file)
- `audit/ablation-claims/lrm_condition_comparison.csv` (17 aggregated rows)
- `audit/ablation-claims/lrm_metadata_audit.json` (parameter sets, system prompts, git hashes, crash list)

## 2. Compute discovery/execution/solve metrics and paired variance across 12 game-cohorts
```bash
.venv/bin/python audit/ablation-claims/ablation_metrics.py
```
Outputs:
- `audit/ablation-claims/ablation_metrics.csv`

## 3. Compute power analysis and OpenRouter cost estimates (2x2 factorial & pilot)
Pricing fetched on `2026-12-06` from the free unauthenticated OpenRouter `/api/v1/models` endpoint:
```bash
.venv/bin/python audit/ablation-claims/factorial_power_cost.py
```
Outputs:
- `audit/ablation-claims/factorial_cost_estimates.csv`
