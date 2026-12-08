#!/bin/sh
# Reproduce everything in reruns/stats (about 25 min wall on 2 CPUs; the A bootstrap dominates).
PY=${PY:-$HOME/work/rtp-repro/run/.venv/bin/python}
cd "$(dirname "$0")"; mkdir -p out cache logs
$PY 01_point_estimates.py            # slots.csv, point_estimates.csv, validation_vs_audit2.csv
$PY 01b_kmimp_roundoff_check.py      # needs audit2 code (read-only)
$PY 04_v4flash_levels.py
$PY 03_leave_one_out.py
# bootstrap: 2 processes for the full grid (scheme A), then the two headline-only sensitivity schemes
nice $PY 02_bootstrap.py --scheme A --B 10000 --start 0 --stop 5000 > logs/boot_A_0.log 2>&1 &
nice $PY 02_bootstrap.py --scheme A --B 10000 --start 5000 --stop 10000 > logs/boot_A_1.log 2>&1 &
wait
nice $PY 02_bootstrap.py --scheme B --B 10000 --headline > logs/boot_B.log 2>&1 &
nice $PY 02_bootstrap.py --scheme A_strat --B 10000 --headline > logs/boot_Astrat.log 2>&1 &
wait
$PY 05_inference.py > logs/inference.log 2>&1
$PY 06_grid_tables.py > logs/grid.log
