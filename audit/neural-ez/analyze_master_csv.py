#!/usr/bin/env python3
"""Analyze master_encoding_data.csv for Inv 3 (EZ/DDQN layers), Inv 7 (encoding metrics, layer selection, controls), and Inv 8 (missingness)."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
CSV_PATH = DATA_DIR / "results/neural/master_encoding_data.csv"
OUT_DIR = Path(__file__).resolve().parent

# From upstream/analysis/neural/plots.py
ROI_GROUPS = {
    "Frontal": ["IFGtriang", "IFGoperc", "MFG", "SFG", "OFC"],
    "Motor": ["PreCG", "SMA", "PoCG", "ROL"],
    "Parietal": ["IPG", "AG", "SMG", "PCUN"],
    "Visual": ["IOG", "MOG", "SOG", "FFG", "MTG"],
    "Early Visual": ["LING", "CAL", "CUN"],
    "Striatal": ["Caudate", "Putamen"],
}
ROI_TO_GROUP = {roi: g for g, rois in ROI_GROUPS.items() for roi in rois}
ALL_23_ROIS = [r for rs in ROI_GROUPS.values() for r in rs]

HEADLINE_MODELS = [
    ("ddqn", None, None),
    ("ez", None, None),
    ("hrr", None, None),
    ("qwen35_9b", "all", "main"),
    ("qwen35_27b", "all", "main"),
    ("qwen35_35b_a3b", "all", "main"),
    ("qwen35_122b_a10b", "all", "main"),
    ("dsv32", "compressed", "main"),
    ("dsv4_flash", "compressed", "main"),
    ("dsv4_pro", "compressed", "main"),
]

SUBJ_21 = [f"sub-{i:02d}" for i in range(12, 33)]


def load_main_band():
    chunks = []
    for ch in pd.read_csv(CSV_PATH, chunksize=250_000, low_memory=False):
        sub = ch[ch["band"] == "main"]
        if len(sub):
            chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)
    return df


def main():
    df = load_main_band()
    print(f"Loaded band=main rows: {len(df)}")

    # Check ROIs present in CSV vs ROI_GROUPS (23 ROIs)
    all_rois_csv = sorted(df["ROI"].unique())
    extra_rois = sorted(set(all_rois_csv) - set(ALL_23_ROIS))
    print(f"ROIs in CSV ({len(all_rois_csv)}): {all_rois_csv}")
    print(f"Extra ROIs not in plots.py 6 groups: {extra_rois}")

    # 1. Inspect EZ & DDQN layers in detail
    for m in ["ez", "ddqn", "hrr"]:
        sub = df[(df["model"] == m) & (df["ROI"].isin(ALL_23_ROIS))]
        print(f"\n=== {m.upper()} per-layer summary (23 ROIs, mean across subjects/ROIs/partitions) ===")
        grp = (
            sub.groupby(["layer_idx", "layer_depth", "n_layers"])["performance"]
            .agg(["mean", "std", "min", "max", "count"])
            .reset_index()
        )
        print(grp.to_string(index=False))

        # Per region group
        sub2 = sub.copy()
        sub2["group"] = sub2["ROI"].map(ROI_TO_GROUP)
        piv = (
            sub2.groupby(["layer_idx", "group"])["performance"]
            .mean()
            .unstack("group")
        )[list(ROI_GROUPS.keys())]
        print(f"\n{m.upper()} layer x region_group mean r:")
        print(piv.round(6).to_string())

    # 2. Check exact plots.py logic for headline models (band=main, 21 subjects, 23 ROIs)
    # In plots.py:
    # - plot_aggregate: per_subject_best_layer_rois(df, m, ALL_23_ROIS)
    #   -> averages across (ROI, side, partition) per (subject, layer_idx), picks max layer per subject
    # - plot_groups / plot_groups_combined: _group_scores_for_selection(df, m, rois_in_group, sel)
    #   -> for EACH ROI separately, averages across (subject, side, partition) per layer_idx,
    #      picks worst/median/best layer across group, takes per-subject mean across partitions/sides at that layer,
    #      then averages across ROIs in the group per subject!
    # Wait: verify whether plot_aggregate vs plot_groups use DIFFERENT layer selection rules!

    print("\n=== CHECKING PLOTS.PY TWO DIFFERENT LAYER SELECTION RULES ===")
    hl_mask = pd.Series(False, index=df.index)
    for m, v, st in HEADLINE_MODELS:
        cond = df["model"] == m
        if v is None:
            cond &= df["variant"].isna()
        else:
            cond &= df["variant"] == v
        if st is None:
            cond &= df["stream"].isna()
        else:
            cond &= df["stream"] == st
        hl_mask |= cond

    hl = df[hl_mask & df["subject"].isin(SUBJ_21)].copy()
    print(f"Headline filtered rows (all ROIs): {len(hl)}")
    hl23 = hl[hl["ROI"].isin(ALL_23_ROIS)].copy()
    hl23["group"] = hl23["ROI"].map(ROI_TO_GROUP)

    # Rule A (plot_groups / Figure 5A & 5B): per-ROI group-mean best/median/worst layer
    rows_group = []
    for m, _, _ in HEADLINE_MODELS:
        msub = hl23[hl23["model"] == m]
        n_layers_avail = msub["layer_idx"].nunique()
        for gname, grois in ROI_GROUPS.items():
            for sel in ["worst", "median", "best"]:
                per_roi_subj = []
                chosen_layers = []
                for roi in grois:
                    rsub = msub[msub["ROI"] == roi]
                    lrank = rsub.groupby("layer_idx")["performance"].mean().sort_values()
                    if sel == "worst":
                        chosen = lrank.index[0]
                    elif sel == "median":
                        chosen = lrank.index[len(lrank) // 2]
                    else:
                        chosen = lrank.index[-1]
                    chosen_layers.append(int(chosen))
                    s_scores = rsub[rsub["layer_idx"] == chosen].groupby("subject")["performance"].mean()
                    per_roi_subj.append(s_scores)
                comb = pd.concat(per_roi_subj, axis=1).mean(axis=1)
                rows_group.append({
                    "model": m,
                    "n_layers": n_layers_avail,
                    "group": gname,
                    "selection": sel,
                    "mean_r": float(comb.mean()),
                    "sem_r": float(comb.std(ddof=1) / np.sqrt(len(comb))),
                    "chosen_layers": chosen_layers,
                })

    gdf = pd.DataFrame(rows_group)
    gdf.to_csv(OUT_DIR / "headline_group_scores.csv", index=False)

    print("\n--- Figure 5A/B values (best layer per ROI, averaged within group, mean across 21 subjects) ---")
    piv_best = gdf[gdf["selection"] == "best"].pivot(index="model", columns="group", values="mean_r")[list(ROI_GROUPS.keys())]
    piv_best = piv_best.loc[[m for m, _, _ in HEADLINE_MODELS]]
    print(piv_best.round(5).to_string())

    print("\n--- Median layer per ROI (averaged within group) ---")
    piv_med = gdf[gdf["selection"] == "median"].pivot(index="model", columns="group", values="mean_r")[list(ROI_GROUPS.keys())]
    piv_med = piv_med.loc[[m for m, _, _ in HEADLINE_MODELS]]
    print(piv_med.round(5).to_string())

    print("\n--- Worst layer per ROI (averaged within group) ---")
    piv_wor = gdf[gdf["selection"] == "worst"].pivot(index="model", columns="group", values="mean_r")[list(ROI_GROUPS.keys())]
    piv_wor = piv_wor.loc[[m for m, _, _ in HEADLINE_MODELS]]
    print(piv_wor.round(5).to_string())

    # 3. Quantify layer-selection inflation & CV-leakage-free (nested across subjects / partitions)
    # Wait: in plot_groups, the best layer is chosen using ALL 21 subjects AND ALL 3 partitions!
    # Let's compare:
    # (a) plots.py per-ROI group-mean best layer (in-sample across subjects & partitions)
    # (b) plots.py per-subject best layer across group ROIs (used in plot_aggregate/plot_rois/plot_permutation!)
    # (c) Leave-one-subject-out (LOSO) layer selection: choose best layer on N-1 subjects, evaluate on held-out subject
    # (d) Leave-one-partition-out (LOPO) layer selection: choose best layer on 2 training partitions, evaluate on held-out partition
    # (e) Fixed median layer (across all layers) and mean across all layers
    # (f) Equal layer budget (depth-7 layers, or depth-11 matching EZ's 11 layers!)
    print("\n=== LAYER-SELECTION SENSITIVITY (All-23-ROIs & per-group) ===")
    sel_rows = []
    for m, _, _ in HEADLINE_MODELS:
        msub = hl23[hl23["model"] == m]
        n_lay = msub["layer_idx"].nunique()
        # (1) Mean across all layers per subject
        all_mean = msub.groupby("subject")["performance"].mean()
        # (2) Median across layers (per-subject median of layer means)
        per_subj_layer = msub.groupby(["subject", "layer_idx"])["performance"].mean().unstack("layer_idx")
        subj_med = per_subj_layer.median(axis=1)
        subj_max = per_subj_layer.max(axis=1)
        # (3) Group-mean best layer (chosen across all 21 subjects, evaluated on all 21)
        layer_means = per_subj_layer.mean(axis=0)
        fixed_best_layer = layer_means.idxmax()
        fixed_best = per_subj_layer[fixed_best_layer]
        # (4) LOSO best layer across subjects
        loso_scores = []
        for s in per_subj_layer.index:
            others = per_subj_layer.drop(index=s).mean(axis=0)
            best_l = others.idxmax()
            loso_scores.append(per_subj_layer.loc[s, best_l])
        loso_s = pd.Series(loso_scores, index=per_subj_layer.index)
        # (5) LOPO best layer across partitions (per subject: pick best layer on 2 folds, eval on 3rd)
        subj_part_layer = msub.groupby(["subject", "partition", "layer_idx"])["performance"].mean()
        lopo_scores = []
        for s in per_subj_layer.index:
            s_df = subj_part_layer.loc[s].unstack("layer_idx")
            fold_vals = []
            for p in s_df.index:
                train_mean = s_df.drop(index=p).mean(axis=0)
                best_l = train_mean.idxmax()
                fold_vals.append(s_df.loc[p, best_l])
            lopo_scores.append(np.mean(fold_vals))
        lopo_s = pd.Series(lopo_scores, index=per_subj_layer.index)

        sel_rows.append({
            "model": m,
            "k_layers": n_lay,
            "per_subj_best_r": float(subj_max.mean()),
            "group_best_r": float(fixed_best.mean()),
            "loso_best_r": float(loso_s.mean()),
            "lopo_best_r": float(lopo_s.mean()),
            "median_layer_r": float(subj_med.mean()),
            "mean_all_layers_r": float(all_mean.mean()),
            "best_minus_median": float((subj_max - subj_med).mean()),
            "infl_subj_best_vs_loso": float((subj_max - loso_s).mean()),
        })
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(OUT_DIR / "layer_selection_sensitivity.csv", index=False)
    print(sel_df.round(5).to_string(index=False))

    # 4. Check controls (Figure 5C, Figure S27, S25, S26, S24)
    print("\n=== CONTROLS CHECK (9B shuffles, random-init, cohorts) ===")
    ctrl_models = [
        "qwen35_9b", "qwen35_9b_random",
        "qwen35_9b_shuf_plays", "qwen35_9b_shuf_levels", "qwen35_9b_shuf_games",
        "qwen35_27b", "qwen35_27b_random",
        "qwen35_35b_a3b", "qwen35_35b_a3b_random",
    ]
    csub = df[df["model"].isin(ctrl_models) & (df["stream"] == "main") & df["subject"].isin(SUBJ_21) & df["ROI"].isin(ALL_23_ROIS)].copy()
    csub["group"] = csub["ROI"].map(ROI_TO_GROUP)

    # Check plots.py plot_permutation vs explicit layer 16
    perm_rows = []
    for m in ctrl_models:
        msub = csub[csub["model"] == m]
        # As plots.py does (per_subject_best_layer_rois across ALL available layers in msub)
        for gname, grois in ROI_GROUPS.items():
            gsub = msub[msub["ROI"].isin(grois)]
            pl = gsub.groupby(["subject", "layer_idx"])["performance"].mean().reset_index()
            best = pl.loc[pl.groupby("subject")["performance"].idxmax()]
            perm_rows.append({
                "model": m, "mode": "plots.py_best", "group": gname,
                "mean_r": float(best["performance"].mean()),
                "sem_r": float(best["performance"].std(ddof=1) / np.sqrt(len(best))),
                "layers_used": sorted(best["layer_idx"].unique().tolist()),
            })
        # Also layer 16 specifically for 9B / 9B_random
        if m in ("qwen35_9b", "qwen35_9b_random"):
            l16 = msub[msub["layer_idx"] == 16]
            for gname, grois in ROI_GROUPS.items():
                gsub = l16[l16["ROI"].isin(grois)]
                s = gsub.groupby("subject")["performance"].mean()
                perm_rows.append({
                    "model": m, "mode": "layer16_only", "group": gname,
                    "mean_r": float(s.mean()),
                    "sem_r": float(s.std(ddof=1) / np.sqrt(len(s))),
                    "layers_used": [16],
                })
    pdf = pd.DataFrame(perm_rows)
    pdf.to_csv(OUT_DIR / "controls_summary.csv", index=False)
    print(pdf.pivot(index=["model", "mode"], columns="group", values="mean_r")[list(ROI_GROUPS.keys())].round(5).to_string())

    # Check paired t-test values claimed in Abstract/Intro: "6.4-6.9x above same-architecture random-initialization controls (paired t > 14, p < 10^-11; n = 21)"
    from scipy import stats
    print("\n=== PAIRED T-TESTS: Trained vs Random-Init (21 subjects) ===")
    for tr, rnd in [("qwen35_9b", "qwen35_9b_random"), ("qwen35_27b", "qwen35_27b_random"), ("qwen35_35b_a3b", "qwen35_35b_a3b_random")]:
        t_sub = csub[csub["model"] == tr]
        r_sub = csub[csub["model"] == rnd]
        common_layers = sorted(set(t_sub["layer_idx"]).intersection(set(r_sub["layer_idx"])))
        # Both full-layers and common-7-layers
        for label, ts in [("all_avail_layers", t_sub), ("matched_7_layers", t_sub[t_sub["layer_idx"].isin(common_layers)])]:
            t_s = ts.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
            r_s = r_sub.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
            ratio = t_s.mean() / r_s.mean()
            tstat, pval = stats.ttest_rel(t_s, r_s)
            print(f"  {tr:15s} ({label:16s}): trained={t_s.mean():.5f}, rand={r_s.mean():.5f}, ratio={ratio:.2f}x, t={tstat:.2f}, p={pval:.2e}")

    # 5. Check missing cells impact on Qwen3.5-27B and DeepSeek-V3.2 rankings
    print("\n=== MISSING CELLS IMPACT ON RANKINGS (qwen35_27b/sub-20/L23, dsv32/sub-31/L61) ===")
    # Check what layers actually win in qwen35_27b and dsv32!
    for m, miss_sub, miss_layer in [("qwen35_27b", "sub-20", 23), ("dsv32", "sub-31", 61)]:
        msub = hl23[hl23["model"] == m]
        # Which layers are best overall and per group?
        l_means = msub.groupby("layer_idx")["performance"].mean()
        print(f"  {m} overall best layer: {l_means.idxmax()} (r={l_means.max():.5f}); missing layer {miss_layer} mean r={l_means.loc[miss_layer]:.5f}")
        # Compare all 21 subjects vs excluding miss_sub, and excluding miss_layer across all subjects
        s_all = msub.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
        s_excl_sub = s_all.drop(index=miss_sub)
        s_excl_lay = msub[msub["layer_idx"] != miss_layer].groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
        print(f"    All 21 subs best-layer mean={s_all.mean():.6f}; excl {miss_sub}={s_excl_sub.mean():.6f}; excl L{miss_layer}={s_excl_lay.mean():.6f}")


if __name__ == "__main__":
    main()
