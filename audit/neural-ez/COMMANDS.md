# Commands — `audit/neural-ez/`

These scripts require the extra neural/checkpoint downloads (`results/neural/master_encoding_data.csv` 354 MB, `manifest.jsonl.gz` 5.9 MB, `checkpoints/**` 191 MB, `neural/**/*.alignment.json` ~9 MB, `catalog/**` 6.7 MB). Fetch them into `data/` using:

```bash
AUDIT_EXTRAS=1 ./reproduce.sh
# or directly:
.venv/bin/python scripts/00_download.py --audit-extras
```

## 1. Inspect EZ and DDQN checkpoints on CPU (requires `torch` and `omegaconf`)
```bash
uv venv /tmp/ez_venv
nice -n 10 uv pip install --python /tmp/ez_venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch numpy
nice -n 10 uv pip install --python /tmp/ez_venv/bin/python omegaconf
nice -n 10 /tmp/ez_venv/bin/python audit/neural-ez/inspect_ez_checkpoints.py
```

## 2. Stream-inspect `master_encoding_data.csv`, run analyses, and audit `.alignment.json` files
Run from the Space root:
```bash
nice -n 10 .venv/bin/python audit/neural-ez/inspect_master_csv.py
nice -n 10 .venv/bin/python audit/neural-ez/inspect_alignment_missingness.py
nice -n 10 .venv/bin/python audit/neural-ez/analyze_master_csv.py
nice -n 10 .venv/bin/python audit/neural-ez/deep_checks.py
nice -n 10 .venv/bin/python audit/neural-ez/verify_paper_numbers_and_ci.py
```
