#!/usr/bin/env python3
"""Gap closure of GameSummary vs (Qwen-9B nested LOSO) - RL, with subject bootstrap CIs; layer-selection audit.
Inputs: released per-layer scores (master_subset.csv, 21 subjects) + our GameSummary re-fit (21 subjects).
Selection replicates audit2/refit/scripts/analyze_refit.py::select_layer_scores (checked against full_group_summary.csv)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path.home() / "work/rtp-repro/audit2/refit"
sys.path.insert(0, str(R / "scripts"))
import analyze_refit as A
GROUPS = A.GROUP_ORDER + ["All 23 ROIs"]
B, rng = 5000, np.random.default_rng(20261208)

master = pd.read_csv(R / "data/master_subset.csv", low_memory=False)
pilot = pd.read_csv(R / "results/pilot_roi.csv")
gs20 = pd.read_csv(R / "results/baseline_gamestate_roi.csv")
gs21 = pd.concat([pilot[pilot.model == "base_gamestate_summary"], gs20], ignore_index=True)
comb = pd.concat([master, gs21], ignore_index=True)
comb = comb[comb.ROI.isin(A.ALL_ROIS)].copy()

def collapse(df, model, band):
    s = df[(df.model == model) & (df.band == band)]
    spl = s.groupby(["subject", "ROI", "partition", "layer_idx"], as_index=False).performance.mean()   # mean over sides
    srl = spl.groupby(["subject", "ROI", "layer_idx"], as_index=False).performance.mean()               # mean over partitions
    return spl, srl

def nested_loso(srl):
    out, sel = [], []
    for h in sorted(srl.subject.unique()):
        tr = srl[srl.subject != h]; mr = tr.groupby(["ROI", "layer_idx"], as_index=False).performance.mean()
        best = mr.loc[mr.groupby("ROI").performance.idxmax()][["ROI", "layer_idx"]]
        t = srl[srl.subject == h].merge(best, on=["ROI", "layer_idx"]); out.append(t[["subject", "ROI", "performance"]])
        sel.append(best.assign(subject=h))
    return pd.concat(out, ignore_index=True), pd.concat(sel, ignore_index=True)

def nested_lopo(spl):
    out, sel = [], []
    for p in sorted(spl.partition.unique()):
        tr = spl[spl.partition != p]; ms = tr.groupby(["subject", "ROI", "layer_idx"], as_index=False).performance.mean()
        best = ms.loc[ms.groupby(["subject", "ROI"]).performance.idxmax()][["subject", "ROI", "layer_idx"]]
        t = spl[spl.partition == p].merge(best, on=["subject", "ROI", "layer_idx"]); out.append(t[["subject", "ROI", "performance"]])
        sel.append(best.assign(heldout_partition=p))
    o = pd.concat(out, ignore_index=True).groupby(["subject", "ROI"], as_index=False).performance.mean()
    return o, pd.concat(sel, ignore_index=True)

def single(srl): return srl[["subject", "ROI", "performance"]]

def subj_group(sr):
    sr = sr.copy(); sr["group"] = sr.ROI.map(A.ROI_TO_GROUP)
    g = sr.groupby(["group", "subject"]).performance.mean().unstack(0)   # subject x group
    g["All 23 ROIs"] = sr.groupby("subject").performance.mean()
    return g[GROUPS]


