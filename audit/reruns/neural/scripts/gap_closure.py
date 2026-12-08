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

scores, sel_rows = {}, []
for band in ("main", "full"):
    for model, key in (("qwen35_9b", "Qwen-9B LOSO"), ("qwen35_9b", "Qwen-9B LOPO"), ("ez", "EZ LOSO"), ("ddqn", "DDQN LOSO"),
                       ("base_gamestate_summary", "GameSummary"), ("hrr", "HRR")):
        spl, srl = collapse(comb, model, band)
        if key.endswith("LOSO"): sr, sel = nested_loso(srl)
        elif key.endswith("LOPO"): sr, sel = nested_lopo(spl)
        else: sr, sel = single(srl), None
        scores[(band, key)] = subj_group(sr)
        if sel is not None:
            sel = sel.assign(band=band, label=key, model=model); sel["group"] = sel.ROI.map(A.ROI_TO_GROUP); sel_rows.append(sel)
sel_all = pd.concat(sel_rows, ignore_index=True)
sel_all.to_csv("results/layer_selection_per_heldout.csv", index=False)

# sanity: replicate full_group_summary.csv
ref = pd.read_csv(R / "results/full_group_summary.csv")
chk = []
for (band, key), lbl in {("main", "Qwen-9B LOSO"): "Qwen-9B (nested LOSO)", ("main", "GameSummary"): "Base: GameSummary",
                         ("main", "EZ LOSO"): "EZ (nested LOSO)", ("main", "DDQN LOSO"): "DDQN (nested LOSO)",
                         ("full", "Qwen-9B LOSO"): "Qwen-9B (nested LOSO)", ("full", "GameSummary"): "Base: GameSummary"}.items():
    for g in GROUPS:
        r = ref[(ref.band == band) & (ref.label == lbl) & (ref.group == g)].mean_r.iloc[0]
        chk.append(abs(r - scores[(band, key)][g].mean()))
print("max |ours - released analysis| over replicated cells:", max(chk))

def boot_idx(n): return rng.integers(0, n, size=(B, n))
def ci(x): return np.percentile(x, [2.5, 97.5])
rows = []
subs = scores[("main", "GameSummary")].index
idx = boot_idx(len(subs))
for g in GROUPS:
    q = scores[("main", "Qwen-9B LOSO")].loc[subs, g].values; gsv = scores[("main", "GameSummary")].loc[subs, g].values
    for rl in ("EZ LOSO", "DDQN LOSO"):
        x = scores[("main", rl)].loc[subs, g].values
        qm, gm, xm = q.mean(), gsv.mean(), x.mean()
        closed = (gm - xm) / (qm - xm)
        qb, gb, xb = q[idx].mean(1), gsv[idx].mean(1), x[idx].mean(1)
        cb = (gb - xb) / (qb - xb); rb = gb / xb
        okc = np.isfinite(cb) & (np.abs(qb - xb) > 1e-9)
        rows.append(dict(group=g, rl=rl.split()[0], n_subjects=len(subs), qwen=qm, gamesummary=gm, rl_mean=xm,
                         gap_qwen_minus_rl=qm - xm, gap_closed_frac=closed, gap_closed_lo=ci(cb[okc])[0], gap_closed_hi=ci(cb[okc])[1],
                         ratio_gs_over_rl=gm / xm, ratio_lo=ci(rb)[0], ratio_hi=ci(rb)[1],
                         rl_mean_ci_lo=ci(xb)[0], rl_mean_ci_hi=ci(xb)[1],
                         frac_boot_samples_rl_mean_le_0=float((xb <= 0).mean())))
gc = pd.DataFrame(rows)
gc.to_csv("results/gap_closure_main.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(gc.round(4).to_string(index=False))

# layer-selection distribution
def summ(d):
    return pd.Series(dict(n=len(d), mode=d.layer_idx.mode().iloc[0], median=d.layer_idx.median(), q25=d.layer_idx.quantile(.25), q75=d.layer_idx.quantile(.75),
                          min=d.layer_idx.min(), max=d.layer_idx.max(), n_distinct=d.layer_idx.nunique()))
ss = sel_all.groupby(["label", "band", "group"]).apply(summ, include_groups=False).reset_index()
ss.to_csv("results/layer_selection_summary.csv", index=False)
print(ss[ss.label.isin(["Qwen-9B LOSO", "Qwen-9B LOPO"])].round(2).to_string(index=False))
print(ss[ss.label.isin(["EZ LOSO", "DDQN LOSO"])].round(2).to_string(index=False))
# how often does the layer chosen for band=main equal the layer chosen for band=full (same subject, ROI)?
m = sel_all[(sel_all.label == "Qwen-9B LOSO")]
j = m[m.band == "main"].merge(m[m.band == "full"], on=["subject", "ROI"], suffixes=("_main", "_full"))
print("Qwen LOSO: share of (heldout subject, ROI) with identical layer for band=main and band=full:", (j.layer_idx_main == j.layer_idx_full).mean(),
      "| mean |diff| layers:", (j.layer_idx_main - j.layer_idx_full).abs().mean())
# selection stability across held-out subjects: for each ROI, number of distinct layers over the 21 LOSO folds
st = m[m.band == "main"].groupby("ROI").layer_idx.nunique(); print("Qwen LOSO band=main distinct layers per ROI across 21 folds: median", st.median(), "max", st.max())
