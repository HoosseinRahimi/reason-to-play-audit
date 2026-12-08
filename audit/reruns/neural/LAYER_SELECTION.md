# Nested layer selection: what was selected, and at what granularity

Code: `scripts/gap_closure.py` (replicates `audit2/refit/scripts/analyze_refit.py::select_layer_scores`; max |difference| to the released `full_group_summary.csv` over 42 replicated cells: 4.8e-7). Raw selections: `results/layer_selection_per_heldout.csv` (one row per held-out subject/partition × ROI × model × band); summary `results/layer_selection_summary.csv`.

**Granularity (confirmed in code):** selection is done **separately for each band (`main`, `full`) and separately for each of the 23 ROIs** (not per ROI group): for ROI r, the layer maximising the mean-over-training-subjects r (mean over sides and partitions) is chosen.
- *Nested LOSO*: layer chosen on the other 20 subjects, applied to the held-out subject. The Qwen and EZ/DDQN layer is chosen from the released per-layer scores (Qwen 1–32; EZ 0–10; DDQN 0–2).
- *Nested LOPO*: for each subject and ROI, layer chosen on the two other partitions' scores of that subject, scored on the held-out partition, then averaged over partitions. This is the noisiest rule (selected layers range over 1–32).
- Not nested end-to-end: the per-layer scores themselves come from a fit that already used all three partitions' CV (each layer's score is out-of-sample w.r.t. its own fit, but the layer choice is made on summarised scores). It is a layer-selection nesting, not an end-to-end refit.

## Distribution of selected Qwen-9B layers (1-indexed as in the released CSV)

| group | LOSO main: mode (range; distinct) | LOSO full: mode (range; distinct) | LOPO main: median (IQR; distinct) |
|---|---|---|---|
| Early Visual | 15 (15–15; 1) | 15 (12–15; 2) | 15 (12–19; 21) |
| Visual | 15 (15–16; 2) | 15 (15–17; 3) | 15 (12–18; 30) |
| Parietal | 15 (11–19; 4) | 15 (11–19; 5) | 15 (11–19; 30) |
| Motor | 15 (11–15; 3) | 15 (11–15; 3) | 15 (11–19; 31) |
| Frontal | 11 (10–19; 5) | 11 (11–16; 4) | 15 (11–20; 32) |
| Striatal | 11 (11–12; 2) | 12 (11–12; 2) | 15 (11–23; 26) |

Summary: nested LOSO picks mid layers 11–19 (mostly 15; Frontal/Striatal 11–12) with only 1–5 distinct layers per group across the 21 folds — selection is stable across held-out subjects. For Qwen, the layer chosen for `band=main` equals the one chosen for `band=full` in 84.5% of (held-out subject, ROI) pairs (mean |Δlayer| 0.46). For EZ, nested LOSO picks different hooks depending on band (e.g. Early Visual main: hook 3; full: hook 1) and groups (Motor/Frontal/Parietal main: hooks 0–9, mode 6–9), i.e. a broader spread than Qwen; DDQN: mostly layers 1–2. LOPO (within-subject selection) spreads over almost all Qwen layers.

Layers in EZ are 11 numeric hook indices of a 15-hook extraction (the mapping hook→index was verified for three hooks only; `audit2/refit/results/pilot_ez_hook_matching.csv`).
