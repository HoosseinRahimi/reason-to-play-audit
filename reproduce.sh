#!/usr/bin/env bash
# End-to-end reproduction script for arXiv 2605.08019 ("Reason to Play", behavioural claim)
# Memory-safe on a 2-CPU / 3 GB RAM machine (chunked per-file rebuild + serial fallback).
#
# Usage:
#   ./reproduce.sh                 # Full end-to-end download (~1.5 GB), chunked rebuild, analysis, checks, figures
#   AUDIT_EXTRAS=1 ./reproduce.sh  # Also download ~570 MB audit extras (master_encoding_data.csv, checkpoints, manifest, .alignment.json, paper PDF)
#   SMOKE=1 ./reproduce.sh         # Fast smoke test (~20s; uses DATA_DIR if present, else verifies from saved CSVs)
#   SKIP_REBUILD=1 ./reproduce.sh  # Re-run analysis/checks/figures using existing out/episodes_rebuilt.csv
#   DRY_RUN=1 ./reproduce.sh       # Local-only check (no download, no install, no network, no paid work): verifies that the
#                                  # pipeline's files are present and its Python scripts parse, then prints DRY RUN OK
set -euo pipefail

cd "$(dirname "$0")"

# ---- Dry run: local-only; installs nothing, downloads nothing, starts no remote or paid work ----
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "=== DRY RUN (arXiv 2605.08019 Reason to Play): checking the pipeline's files; nothing is downloaded or run ==="
  missing=0
  for f in requirements.txt modal_app.py scripts/00_download.py scripts/02_chunked_episodes.py scripts/03_baselines.sh \
           scripts/04_merge.py scripts/05_compare_tables.py scripts/06_controls.py scripts/07_compare_lrm.py \
           scripts/analyze.py scripts/make_summary.py scripts/metrics.py scripts/ez_warmup_rows.py scripts/plot_v4_flash_defect.py \
           scripts/check_lrm_steps.py scripts/check_emd.py scripts/check_human_steps.py \
           results/v4_flash_level_comparison.csv results/rebuilt/discovery_emd.csv results/released/discovery_emd.csv; do
    if [[ ! -f "$f" ]]; then echo "MISSING: $f"; missing=1; fi
  done
  [[ "$missing" == "0" ]] || { echo "DRY RUN FAILED: files missing"; exit 1; }
  python3 - <<'PY'
import ast, glob, sys
bad = 0
for p in sorted(glob.glob("scripts/*.py")) + ["modal_app.py"]:
    try:
        ast.parse(open(p, encoding="utf-8").read(), filename=p)
    except SyntaxError as e:
        print("SYNTAX ERROR:", p, e); bad = 1
sys.exit(bad)
PY
  echo "DRY RUN OK"
  exit 0
fi

UPSTREAM_COMMIT="d94b686666c34743356fef2b13b4b9c57f3ab994"
UPSTREAM_REPO="https://github.com/botcs/reason-to-play-src.git"
SMOKE="${SMOKE:-0}"
SKIP_REBUILD="${SKIP_REBUILD:-0}"
AUDIT_EXTRAS="${AUDIT_EXTRAS:-0}"
if [[ "${1:-}" == "--smoke" ]]; then SMOKE=1; fi
if [[ "${1:-}" == "--audit-extras" ]]; then AUDIT_EXTRAS=1; fi

# Locate Python environment (reuse existing .venv or system python, or bootstrap uv venv)
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
  fi
  PY=".venv/bin/python"
fi
export PYTHON="$PY"
export MPLBACKEND="Agg"

# Ensure upstream code is available at pinned commit if not already installed/cloned
if [[ -d "upstream" ]]; then
  export PYTHONPATH="$(pwd)/upstream${PYTHONPATH:+:$PYTHONPATH}"
elif ! "$PY" -c "import analysis.behavioral.plots" >/dev/null 2>&1; then
  git clone --no-checkout "$UPSTREAM_REPO" upstream
  git -C upstream checkout "$UPSTREAM_COMMIT"
  export PYTHONPATH="$(pwd)/upstream${PYTHONPATH:+:$PYTHONPATH}"
fi

# ---- Fast smoke-test mode ----
if [[ "$SMOKE" == "1" ]]; then
  echo "=== SMOKE TEST (arXiv 2605.08019 Reason to Play) ==="
  SMOKE_OUT="$(mktemp -d /tmp/rtp_smoke.XXXXXX)"
  trap 'rm -rf "$SMOKE_OUT"' EXIT

  "$PY" -c "import numpy, pandas, scipy, matplotlib, analysis.behavioral.plots; print('Imports OK')"
  "$PY" scripts/plot_v4_flash_defect.py --from-csv --csv results/v4_flash_level_comparison.csv --out "$SMOKE_OUT/v4_flash_smoke.png"

  DATA_DIR="${DATA_DIR:-data}"
  if [[ -f "$DATA_DIR/results/behavioral/retained-episode-table.csv" ]]; then
    echo "Running smoke analysis on $DATA_DIR/results/behavioral/retained-episode-table.csv (--boot 50)..."
    "$PY" scripts/analyze.py "$DATA_DIR/results/behavioral/retained-episode-table.csv" "$SMOKE_OUT/analysis_rel" --boot 50 >/dev/null
    "$PY" scripts/ez_warmup_rows.py "$DATA_DIR/behavior/efficientzero" "$SMOKE_OUT/ez_warm.csv"
    # Test 1 human chunk + 1 LRM chunk via official CLI
    H1="$(find "$DATA_DIR/behavior/human" -name 'elaborate.human.replay.json.gz' | sort | head -n 1)"
    L1="$(find "$DATA_DIR/behavior/lrm/deepseek-v4-flash" -name '*.generative.replay.json.gz' | sort | head -n 1)"
    "$PY" -m analysis.behavioral.episodes --human-data "$H1" --workers 1 --output "$SMOKE_OUT/h1.csv"
    "$PY" -m analysis.behavioral.episodes --replays "$L1" --workers 1 --output "$SMOKE_OUT/l1.csv"
    echo "Smoke chunks OK: $(wc -l < "$SMOKE_OUT/h1.csv") human lines, $(wc -l < "$SMOKE_OUT/l1.csv") LRM lines"
  else
    echo "No local data/ present; skipping raw-trace smoke chunk (offline CSV/plot check passed)."
  fi
  echo "SMOKE TEST OK"
  exit 0
fi

# ---- Full end-to-end reproduction ----
mkdir -p data out results/rebuilt results/released figures logs logs/review

if [[ ! -f "data/results/behavioral/retained-episode-table.csv" ]] || { [[ "$AUDIT_EXTRAS" == "1" ]] && [[ ! -f "data/results/neural/master_encoding_data.csv" ]]; }; then
  echo "=== 1. Downloading pinned dataset subset (csbotos/reason-to-play@0c674c3) ==="
  if [[ "$AUDIT_EXTRAS" == "1" ]]; then
    "$PY" scripts/00_download.py --audit-extras
  else
    "$PY" scripts/00_download.py
  fi
else
  echo "=== 1. Dataset already present under data/, skipping download ==="
fi

if [[ "$SKIP_REBUILD" != "1" ]]; then
  echo "=== 2. Memory-safe chunked episode rebuild (2-CPU / 3 GB RAM safe) ==="
  # BUDGET_GB (RAM budget for concurrent chunk jobs) and MAX_PROCS (cap on concurrent jobs) can be raised on bigger machines.
  BUDGET_GB="${BUDGET_GB:-2.0}" MAX_PROCS="${MAX_PROCS:-0}" "$PY" scripts/02_chunked_episodes.py
  # Serial retry for any large human chunks that hit the 2.0 GB scheduler limit
  if find out/chunks -name '*.tmp' -o -name '*.fail' | grep -q .; then
    rm -f out/chunks/*.tmp out/chunks/*.fail
    BUDGET_GB=0.1 MAX_PROCS=1 "$PY" scripts/02_chunked_episodes.py
  fi

  echo "=== 3. Baselines (DDQN, EfficientZero, EMPA) & merge ==="
  bash scripts/03_baselines.sh
  "$PY" scripts/04_merge.py
  "$PY" scripts/ez_warmup_rows.py data/behavior/efficientzero out/ez_with_warmup.csv
  "$PY" - <<'PY'
import pandas as pd
r = pd.read_csv("out/episodes_rebuilt.csv")
ez = pd.read_csv("out/ez_with_warmup.csv")
pd.concat([r[r["agent_type"] != "ez"], ez], ignore_index=True).to_csv(
    "out/episodes_rebuilt_ez_warmup.csv", index=False
)
PY
fi

echo "=== 4. Running analysis, bootstrap CIs (B=2000), sensitivity, and controls ==="
"$PY" scripts/analyze.py out/episodes_rebuilt.csv out/analysis_rebuilt --ez-warmup-csv out/ez_with_warmup.csv --boot 2000
"$PY" scripts/analyze.py data/results/behavioral/retained-episode-table.csv out/analysis_released --boot 2000
"$PY" scripts/05_compare_tables.py
"$PY" scripts/06_controls.py
"$PY" scripts/07_compare_lrm.py

cp out/analysis_rebuilt/{bootstrap_diff,bootstrap_emd,discovery_emd,execution,frames_per_step,solve_rates}.csv results/rebuilt/
cp out/analysis_released/{bootstrap_diff,bootstrap_emd,discovery_emd,execution,frames_per_step,solve_rates}.csv results/released/
cp out/controls_emd.csv out/table_diff_summary.csv results/
if [[ -f out/diff_ddqn.csv ]]; then cp out/diff_ddqn.csv results/; fi
if [[ -f out/diff_human.csv ]]; then cp out/diff_human.csv results/; fi

# Scoring step: headline numbers -> results/summary.json (+ results/gate.json from the results gate)
"$PY" scripts/make_summary.py
"$PY" tools/results_gate.py results/gate_records.jsonl --metric emd --better lower --trivial 3.39 --out results/gate.json

echo "=== 5. Generating official plots & V4-Flash falsification figure ==="
"$PY" -m analysis.behavioral.plots discovery_curriculum_combined --csv out/episodes_rebuilt.csv --output-dir out/figures_rebuilt
"$PY" -m analysis.behavioral.plots discovery_curriculum_combined --csv out/episodes_rebuilt_ez_warmup.csv --include-ez-curriculum --output-dir out/figures_rebuilt_ez_warmup
"$PY" -m analysis.behavioral.plots discovery_curriculum_combined --csv data/results/behavioral/retained-episode-table.csv --include-ez-curriculum --output-dir out/figures_released
cp out/figures_rebuilt/behavioural_discovery_curriculum_combined.pdf figures/discovery_curriculum_combined_rebuilt.pdf
cp out/figures_rebuilt_ez_warmup/behavioural_discovery_curriculum_combined.pdf figures/discovery_curriculum_combined_rebuilt_ez_warmup.pdf
cp out/figures_released/behavioural_discovery_curriculum_combined.pdf figures/discovery_curriculum_combined_released.pdf

"$PY" scripts/plot_v4_flash_defect.py --data-dir data --csv results/v4_flash_level_comparison.csv --out figures/v4_flash_released_vs_trace.png

echo "=== 6. Running independent review verification scripts ==="
"$PY" scripts/check_lrm_steps.py > logs/review/check_lrm_steps_output.txt
"$PY" scripts/check_emd.py > logs/review/check_emd_output.txt
"$PY" scripts/check_human_steps.py > logs/review/check_human_steps_output.txt
"$PY" scripts/check_audit_claims.py > logs/review/check_audit_claims_output.txt

echo "REPRODUCTION COMPLETE"
