#!/usr/bin/env python3
"""Deep checks for Inv 7 & Inv 8 on master_encoding_data.csv and alignment metadata."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
CSV_PATH = DATA_DIR / "results/neural/master_encoding_data.csv"
OUT_DIR = Path(__file__).resolve().parent

ROI_GROUPS = {
    "Frontal": ["IFGtriang", "IFGoperc", "MFG", "SFG", "OFC"],
    "Motor": ["PreCG", "SMA", "PoCG", "ROL"],
    "Parietal": ["IPG", "AG", "SMG", "PCUN"],
    "Visual": ["IOG", "MOG", "SOG", "FFG", "MTG"],
    "Early Visual": ["LING", "CAL", "CUN"],
    "Striatal": ["Caudate", "Putamen"],
}
ROI_TO_GROUP = {roi: g for g, rois in ROI_GROUPS.items() for roi in rois}
ALL_23 = [r for rs in ROI_GROUPS.values() for r in rs]
SUBJ_21 = [f"sub-{i:02d}" for i in range(12, 33)]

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


def main():
    chunks = []
    for ch in pd.read_csv(CSV_PATH, chunksize=250_000, low_memory=False):
        sub = ch[(ch["band"] == "main") & (ch["ROI"].isin(ALL_23))]
        if len(sub):
            chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)

    # Filter headline
    hl_mask = pd.Series(False, index=df.index)
    for m, v, st in HEADLINE_MODELS:
        cond = df["model"] == m
        cond &= df["variant"].isna() if v is None else (df["variant"] == v)
        cond &= df["stream"].isna() if st is None else (df["stream"] == st)
        hl_mask |= cond
    hl = df[hl_mask & df["subject"].isin(SUBJ_21)].copy()
    hl["group"] = hl["ROI"].map(ROI_TO_GROUP)

    # 1. Check sub-14 in dsv4_flash vs other LRMs!
    print("=== 1. SUB-14 CHECK (V4-Flash has 480 missing samples on sub-14) ===")
    subj_best = (
        hl.groupby(["model", "subject", "layer_idx"])["performance"]
        .mean()
        .groupby(["model", "subject"])
        .max()
        .unstack("model")
    )
    print("sub-14 vs mean of other 20 subjects (per-subject best-layer mean across 23 ROIs):")
    for m, _, _ in HEADLINE_MODELS:
        s14 = subj_best.loc["sub-14", m]
        others = subj_best.drop(index="sub-14")[m]
        z = (s14 - others.mean()) / others.std(ddof=1)
        print(f"  {m:18s}: sub-14={s14:.5f}, other20 mean={others.mean():.5f} (min={others.min():.5f}, max={others.max():.5f}), z={z:+.2f}")

    # Check if V4-Flash ranking vs others changes when excluding sub-14, sub-20, sub-31
    print("\nHeadline model ranking (23-ROI best-layer mean across subjects):")
    for tag, drop_subs in [
        ("all_21_subs", []),
        ("excl_sub14", ["sub-14"]),
        ("excl_sub14_20_31", ["sub-14", "sub-20", "sub-31"]),
    ]:
        sub_df = subj_best.drop(index=drop_subs)
        ranked = sub_df.mean(axis=0).sort_values(ascending=False)
        print(f"  [{tag}]: " + " > ".join(f"{m}({v:.4f})" for m, v in ranked.items()))

    # 2. Check missingness association with model / subject / partition
    print("\n=== 2. MISSINGNESS IN ALIGNMENT.JSON BY MODEL & SUBJECT ===")
    cov_df = pd.read_csv(OUT_DIR / "alignment_coverage_summary.csv")
    lrm_hl = cov_df[
        (cov_df["family"] == "lrm")
        & (cov_df["subject"].isin(SUBJ_21))
        & (cov_df["condition"].isin(["elaborate--all--main", "elaborate--compressed--main"]))
    ].copy()
    print("Headline LRMs missing samples across 21 subjects:")
    print(lrm_hl.groupby("model")[["retained_samples", "missing_samples", "missing_plays"]].sum().to_string())

    # Check which subjects have missing plays in the common 105 LRM missing plays
    idf = pd.read_csv(OUT_DIR / "alignment_missing_intervals.csv")
    common_miss = idf[(idf["model"] == "deepseek-v3.2") & (idf["subject"].isin(SUBJ_21))]
    print("\nSubjects with missing plays in common 105-play LRM pattern:")
    print(common_miss.groupby("subject").agg(plays=("play_id", "count"), samples=("n_samples", "sum")).to_string())

    # Check DDQN vgfmri3 missingness by game
    ddqn_miss = idf[idf["model"] == "ddqn"]
    print("\nDDQN missing intervals (vgfmri3 sub-01..11) by game:")
    print(ddqn_miss.groupby("game").agg(subjects=("subject", "nunique"), plays=("play_id", "count"), samples=("n_samples", "sum")).to_string())

    # 3. Check 6.4-6.9x ratio in paper (Abstract & C.7.3)
    print("\n=== 3. SEARCH FOR EXACT 6.4-6.9x RATIO DEFINITION ===")
    # Hypothesis: compare band=full? Or compare on Visual/Early Visual? Or compare mean across 6 groups?
    # Wait: earlier we saw Per-ROI best (23 ROIs): 7.50x, 7.21x, 7.52x!
    # What about band='full' or specific ROIs or matched layers or using ROI-group means of per_subject_best_layer_rois?
    df_allbands = []
    for ch in pd.read_csv(CSV_PATH, chunksize=250_000, low_memory=False):
        sub = ch[ch["model"].isin(["qwen35_9b", "qwen35_9b_random", "qwen35_27b", "qwen35_27b_random", "qwen35_35b_a3b", "qwen35_35b_a3b_random"])]
        if len(sub):
            df_allbands.append(sub)
    dfb = pd.concat(df_allbands, ignore_index=True)
    dfb = dfb[(dfb["stream"] == "main") & (dfb["subject"].isin(SUBJ_21)) & (dfb["ROI"].isin(ALL_23))]
    for band in ["main", "full"]:
        bsub = dfb[dfb["band"] == band]
        print(f"  Band={band}:")
        for tr, rnd in [("qwen35_9b", "qwen35_9b_random"), ("qwen35_27b", "qwen35_27b_random"), ("qwen35_35b_a3b", "qwen35_35b_a3b_random")]:
            t_s = bsub[bsub["model"] == tr].groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
            r_s = bsub[bsub["model"] == rnd].groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
            tstat, pval = stats.ttest_rel(t_s, r_s)
            print(f"    {tr:15s} (all): {t_s.mean():.5f}/{r_s.mean():.5f} = {t_s.mean()/r_s.mean():.2f}x, t={tstat:.2f}, p={pval:.2e}")
            # Also matched 7 layers per ROI best
            common = sorted(set(bsub[bsub["model"] == rnd]["layer_idx"]))
            t_m = bsub[(bsub["model"] == tr) & (bsub["layer_idx"].isin(common))]
            r_m = bsub[bsub["model"] == rnd]
            t_r = t_m.groupby(["ROI", "subject", "layer_idx"])["performance"].mean().groupby(["ROI", "subject"]).max().groupby("subject").mean()
            r_r = r_m.groupby(["ROI", "subject", "layer_idx"])["performance"].mean().groupby(["ROI", "subject"]).max().groupby("subject").mean()
            tstat2, pval2 = stats.ttest_rel(t_r, r_r)
            print(f"    {tr:15s} (7L per-ROI best): {t_r.mean():.5f}/{r_r.mean():.5f} = {t_r.mean()/r_r.mean():.2f}x, t={tstat2:.2f}, p={pval2:.2e}")

    # 4. Hierarchical uncertainty & layer-selection budget parity (k=1, k=3 like DDQN, k=11 like EZ)
    print("\n=== 4. LAYER-SELECTION BUDGET PARITY & HIERARCHICAL UNCERTAINTY ===")
    rng = np.random.default_rng(23)
    # For each model:
    # - best-of-all-k (paper)
    # - best-of-11 evenly spaced layers (matching EZ budget!)
    # - best-of-3 evenly spaced layers (matching DDQN budget!)
    # - single fixed layer (middle layer)
    # - median across all layers
    # - nested LOPO best layer (select best on 2 CV partitions, eval on 3rd)
    budget_rows = []
    for m, _, _ in HEADLINE_MODELS:
        msub = hl[hl["model"] == m]
        layers = sorted(msub["layer_idx"].unique())
        k = len(layers)

        def eval_subset(lay_list):
            sub_l = msub[msub["layer_idx"].isin(lay_list)]
            # per-subject best across the subset (over 23 ROIs)
            s_best = sub_l.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
            return float(s_best.mean()), float(s_best.std(ddof=1) / np.sqrt(len(s_best)))

        def pick_k(lay_list, target_k):
            if len(lay_list) <= target_k:
                return lay_list
            idx = np.round(np.linspace(0, len(lay_list) - 1, target_k)).astype(int)
            return [lay_list[i] for i in idx]

        b_all, sem_all = eval_subset(layers)
        b_11, sem_11 = eval_subset(pick_k(layers, 11))
        b_3, sem_3 = eval_subset(pick_k(layers, 3))
        b_1, sem_1 = eval_subset([layers[len(layers) // 2]])
        # median across all layers per subject
        s_med = msub.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").median()
        # Early visual best-of-all vs median vs best-of-3 vs LOPO
        ev = msub[msub["group"] == "Early Visual"]
        ev_best = ev.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
        ev_med = ev.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").median()
        ev_3, _ = (
            ev[ev["layer_idx"].isin(pick_k(layers, 3))]
            .groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max().mean(),
            0,
        )
        # Partition-level stability: mean r in partition 0, 1, 2 at group-best layer
        best_l = msub.groupby("layer_idx")["performance"].mean().idxmax()
        p_means = msub[msub["layer_idx"] == best_l].groupby("partition")["performance"].mean().to_dict()

        budget_rows.append({
            "model": m,
            "k": k,
            "best_all": b_all,
            "best_k11": b_11,
            "best_k3": b_3,
            "mid_k1": b_1,
            "median_all": float(s_med.mean()),
            "ev_best": float(ev_best.mean()),
            "ev_med": float(ev_med.mean()),
            "ev_k3": float(ev_3),
            "part0": p_means.get(0, np.nan),
            "part1": p_means.get(1, np.nan),
            "part2": p_means.get(2, np.nan),
        })
    bdf = pd.DataFrame(budget_rows)
    bdf.to_csv(OUT_DIR / "budget_parity_and_partitions.csv", index=False)
    print(bdf.round(5).to_string(index=False))

    # 5. Check Figure S23 (behavioural similarity vs fMRI median-layer encoding)
    # Check median-layer per ROI averaged across 23 ROIs for all 10 models
    print("\n=== 5. FIGURE S23 CHECK (median layer per ROI, averaged across 23 ROIs) ===")
    s23_rows = []
    for m, _, _ in HEADLINE_MODELS:
        msub = hl[hl["model"] == m]
        # median layer per ROI
        roi_med = []
        for r in ALL_23:
            rsub = msub[msub["ROI"] == r]
            lrank = rsub.groupby("layer_idx")["performance"].mean().sort_values()
            chosen = lrank.index[len(lrank) // 2]
            roi_med.append(rsub[rsub["layer_idx"] == chosen].groupby("subject")["performance"].mean())
        subj_vals = pd.concat(roi_med, axis=1).mean(axis=1)
        s23_rows.append({"model": m, "s23_all_rois_mean": float(subj_vals.mean()), "sem": float(subj_vals.std(ddof=1)/np.sqrt(21))})
    print(pd.DataFrame(s23_rows).round(5).to_string(index=False))

    # 6. Check non-headline anomalies in master CSV (qwen35_27b_sugorc, sugmin, ds32b_mt, attn/mlp)
    print("\n=== 6. NON-HEADLINE ANOMALIES IN MASTER CSV ===")
    for m, st in [("qwen35_27b_sugmin", "main"), ("qwen35_27b_sugorc", "main"), ("qwen35_9b_sugmin", "main"), ("qwen35_9b_sugorc", "main"), ("qwen35_35b_a3b", "attn"), ("qwen35_35b_a3b", "mlp")]:
        sub = df[(df["model"] == m) & (df["stream"] == st)]
        print(f"  {m} ({st}): subs={sub['subject'].nunique()}, layers={sorted(sub['layer_idx'].unique().tolist())}")


if __name__ == "__main__":
    main()
