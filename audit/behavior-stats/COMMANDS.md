# Commands — Investigation 4, 5, 6 (`audit/behavior-stats/`)

Run from the Space root after `./reproduce.sh` (which downloads `data/behavior/` and builds `out/episodes_rebuilt_ez_warmup.csv`). Runs with `nice -n 10` on 2 CPUs / 3 GB RAM (<186 MB peak RSS via streaming JSON parsing).

## 1. Investigation 4: Protocol Audit, Trace Metadata & Budget Sensitivity
```bash
mkdir -p audit/behavior-stats/out
nice -n 10 .venv/bin/python audit/behavior-stats/inv4_protocol_and_budgets.py > audit/behavior-stats/out/inv4.log 2>&1
nice -n 10 .venv/bin/python audit/behavior-stats/inv4_followup.py > audit/behavior-stats/out/inv4_followup.log 2>&1
nice -n 10 .venv/bin/python audit/behavior-stats/inv4_exact_fixes.py > audit/behavior-stats/out/inv4_exact_fixes.log 2>&1
```

## 2. Investigation 5: Survivorship, Censoring & Failure-Aware Ranking
```bash
nice -n 10 .venv/bin/python audit/behavior-stats/inv5_survival_censoring.py > audit/behavior-stats/out/inv5.log 2>&1
```

## 3. Investigation 6: Statistical Robustness, Pseudoreplication & LOO
```bash
nice -n 10 .venv/bin/python audit/behavior-stats/inv6_robustness.py > audit/behavior-stats/out/inv6.log 2>&1
```
