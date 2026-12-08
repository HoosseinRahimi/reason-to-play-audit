# reruns/neural — extra neural controls

Reports (read in this order): `PILOT_CALIBRATION.md` (item 1), `FEATURE_INVENTORY.md` (2), `GAP_CLOSURE.md` + `LAYER_SELECTION.md` (3), `NUISANCE_CONTROL.md` + `COST.md` (4), `EQUATIONS.md` (5).
`scripts/`: pilot_calibration.py, gap_closure.py (+ gap_closure_lib.py), nuisance_compare.py (run from this folder with `~/work/rtp-repro/run/.venv/bin/python scripts/...`), modal_null.py (Modal; needs `~/work/rtp-repro/audit2/refit/data/baselines`). `results/` CSVs, `logs/` Modal client logs and billing readings.
Inputs outside this folder (read-only): `~/work/rtp-repro/audit2/refit/{data,results,scripts}`, `~/work/rtp-repro/upstream`.
