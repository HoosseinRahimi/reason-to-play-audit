#!/usr/bin/env python3
"""band=full comparison: matched nuisance-only control vs GameSummary/EZ/DDQN/HRR/Qwen-9B (+nuisance), subject bootstrap + paired tests.
Usage: nuisance_compare.py <null_roi_csv> [<null_roi_csv> ...]   (rows from modal_null.py; variants allrows / qwenmask)"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R = Path.home() / "work/rtp-repro/audit2/refit"
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(Path(__file__).parent))
import analyze_refit as A
import gap_closure_lib as G
B, rng = 5000, np.random.default_rng(7)
GROUPS = A.GROUP_ORDER + ["All 23 ROIs"]

null = pd.concat([pd.read_csv(p) for p in sys.argv[1:]], ignore_index=True)
null = null[null.ROI.isin(A.ALL_ROIS)]
subs = sorted(null.subject.unique()); print("subjects with null fit:", len(subs), subs)

def null_scores(variant, band="full"):
    d = null[(null.variant == variant) & (null.band == band)]
    sr = d.groupby(["subject", "ROI", "partition"], as_index=False).performance.mean().groupby(["subject", "ROI"], as_index=False).performance.mean()
    return G.subj_group(sr)

comb = G.comb
S = {}
S["nuisance-only (all rows)"] = null_scores("allrows") if (null.variant == "allrows").any() else None
S["nuisance-only (Qwen rows)"] = null_scores("qwenmask") if (null.variant == "qwenmask").any() else None
for key, model in (("Qwen-9B L16 (fixed)", "qwen35_9b"), ("Qwen-9B nested LOSO", "qwen35_9b"), ("EZ nested LOSO", "ez"), ("DDQN nested LOSO", "ddqn"),
                   ("GameSummary", "base_gamestate_summary"), ("HRR", "hrr"), ("EZ hook3 (fixed)", "ez"), ("DDQN fc1 (fixed)", "ddqn")):
    spl, srl = G.collapse(comb, model, "full")
    if "nested" in key: sr, _ = G.nested_loso(srl)
    elif "L16" in key: sr = srl[srl.layer_idx == 16][["subject", "ROI", "performance"]]
    elif "hook3" in key: sr = srl[srl.layer_idx == 3][["subject", "ROI", "performance"]]
    elif "fc1" in key: sr = srl[srl.layer_idx == 2][["subject", "ROI", "performance"]]
    else: sr = G.single(srl)
    S[key] = G.subj_group(sr)
S = {k: v.loc[subs] for k, v in S.items() if v is not None}

def ci(x): return np.percentile(x, [2.5, 97.5])
idx = rng.integers(0, len(subs), size=(B, len(subs)))
rows = []
for g in GROUPS:
    for k, v in S.items():
        x = v[g].values; b = x[idx].mean(1)
        rows.append(dict(group=g, label=k, n_subjects=len(subs), mean_r_full=x.mean(), ci_lo=ci(b)[0], ci_hi=ci(b)[1]))
pd.DataFrame(rows).to_csv("results/null_full_means.csv", index=False)
MATCH = {"Qwen-9B L16 (fixed)": "nuisance-only (Qwen rows)", "Qwen-9B nested LOSO": "nuisance-only (Qwen rows)"}
def matched(k): return MATCH.get(k, "nuisance-only (all rows)")
prow = []
for g in GROUPS:
    for k in S:
        if k.startswith("nuisance-only"): continue
        for ref in [r for r in S if r.startswith("nuisance-only")]:
            d = S[k][g].values - S[ref][g].values; b = d[idx].mean(1)
            try: w = stats.wilcoxon(d).pvalue
            except ValueError: w = np.nan
            prow.append(dict(group=g, model=k, minus=ref, is_matched=(ref == matched(k)) and k != "HRR", n_subjects=len(subs), mean_diff=d.mean(),
                             ci_lo=ci(b)[0], ci_hi=ci(b)[1], t_p=stats.ttest_rel(S[k][g].values, S[ref][g].values).pvalue, wilcoxon_p=w,
                             n_subj_model_below=int((d < 0).sum())))
P = pd.DataFrame(prow); P.to_csv("results/null_full_paired.csv", index=False)
# gain over the matched nuisance-only control, and differences of gains between models
gain = {k: S[k] - S[matched(k)] for k in S if not k.startswith("nuisance-only") and k != "HRR"}
qrows = []
for g in GROUPS:
    for a, b_ in (("Qwen-9B nested LOSO", "GameSummary"), ("Qwen-9B nested LOSO", "EZ nested LOSO"), ("Qwen-9B nested LOSO", "DDQN nested LOSO"),
                  ("GameSummary", "EZ nested LOSO")):
        d = gain[a][g].values - gain[b_][g].values; bb = d[idx].mean(1)
        qrows.append(dict(group=g, gain_a=a, gain_b=b_, n_subjects=len(subs), mean_gain_a=gain[a][g].mean(), mean_gain_b=gain[b_][g].mean(),
                          diff_of_gains=d.mean(), ci_lo=ci(bb)[0], ci_hi=ci(bb)[1], t_p=stats.ttest_rel(gain[a][g].values, gain[b_][g].values).pvalue))
Q = pd.DataFrame(qrows); Q.to_csv("results/null_gain_over_matched.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 500)
M = pd.DataFrame(rows).pivot(index="label", columns="group", values="mean_r_full")[GROUPS]; print(M.round(4).to_string())
print("\nMODEL+nuisance minus MATCHED nuisance-only (All 23 ROIs and by group):")
print(P[P.is_matched & P.model.isin(["Qwen-9B nested LOSO", "Qwen-9B L16 (fixed)", "GameSummary", "EZ nested LOSO", "DDQN nested LOSO"])].round(5).to_string(index=False))
print("\nDifferences of gains over matched control:"); print(Q.round(5).to_string(index=False))

# ---- per-subject table and naive (uncontrolled) paired contrasts on the same subjects
T = pd.DataFrame({k: v["All 23 ROIs"] for k, v in S.items()}); T.loc["MEAN"] = T.mean()
T.round(5).to_csv("results/null_full_per_subject_all23.csv")
print("\nPer-subject band=full, all 23 ROIs:"); print(T.round(4).T.to_string())
nrows = []
for a, b_ in (("Qwen-9B nested LOSO", "GameSummary"), ("Qwen-9B nested LOSO", "EZ nested LOSO"), ("Qwen-9B nested LOSO", "DDQN nested LOSO"),
              ("Qwen-9B nested LOSO", "nuisance-only (all rows)"), ("Qwen-9B nested LOSO", "nuisance-only (Qwen rows)")):
    for g in GROUPS:
        d = S[a][g].values - S[b_][g].values; bb = d[idx].mean(1)
        nrows.append(dict(group=g, a=a, b=b_, n_subjects=len(subs), mean_diff=d.mean(), ci_lo=ci(bb)[0], ci_hi=ci(bb)[1],
                          t_p=stats.ttest_rel(S[a][g], S[b_][g]).pvalue, n_subj_a_below=int((d < 0).sum())))
N = pd.DataFrame(nrows); N.to_csv("results/null_full_naive_contrasts.csv", index=False)
print("\nUncontrolled Qwen contrasts (band=full):"); print(N[N.group.isin(["Early Visual", "Visual", "All 23 ROIs"])].round(5).to_string(index=False))
