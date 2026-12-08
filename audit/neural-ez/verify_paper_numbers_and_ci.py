#!/usr/bin/env python3
"""Verify exact Figure 5 / S19 / S20 / S22 / S27 numbers, hierarchical CIs, and re-fit sizing."""

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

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
ALL_23 = [r for rs in ROI_GROUPS.values() for r in rs]
SUBJ_21 = [f"sub-{i:02d}" for i in range(12, 33)]


def main():
    chunks = []
    for ch in pd.read_csv(CSV_PATH, chunksize=250_000, low_memory=False):
        sub = ch[(ch["band"] == "main") & (ch["ROI"].isin(ALL_23)) & (ch["subject"].isin(SUBJ_21))]
        if len(sub):
            chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)

    # 1. Check EZ per-ROI best layer (Figure S19 claims "r < 0.01")
    ez = df[df["model"] == "ez"]
    print("=== 1. EZ per-ROI best-layer mean r (Figure S19 says r < 0.01) ===")
    ez_roi = []
    for r in ALL_23:
        rsub = ez[ez["ROI"] == r]
        # both plots.py plot_rois (per-subject best) and plot_groups (group best)
        s_best = rsub.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max()
        g_lay = rsub.groupby("layer_idx")["performance"].mean().idxmax()
        g_best = rsub[rsub["layer_idx"] == g_lay].groupby("subject")["performance"].mean()
        ez_roi.append({
            "ROI": r,
            "per_subj_best_r": float(s_best.mean()),
            "group_best_r": float(g_best.mean()),
            "best_layer": int(g_lay),
        })
    ez_df = pd.DataFrame(ez_roi)
    print(ez_df[ez_df["per_subj_best_r"] > 0.008].round(5).to_string(index=False))

    # 2. Hierarchical CIs across subjects (n=21) and partitions (n=3) for headline models
    print("\n=== 2. HIERARCHICAL UNCERTAINTY (Subject 95% CI & Partition range, 23 ROIs) ===")
    models = [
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
    ci_rows = []
    rng = np.random.default_rng(23)
    for m, v, st in models:
        cond = df["model"] == m
        cond &= df["variant"].isna() if v is None else (df["variant"] == v)
        cond &= df["stream"].isna() if st is None else (df["stream"] == st)
        msub = df[cond]
        s_best = msub.groupby(["subject", "layer_idx"])["performance"].mean().groupby("subject").max().values
        # Bootstrap 95% CI across 21 subjects
        boots = rng.choice(s_best, size=(2000, len(s_best)), replace=True).mean(axis=1)
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        # Across partitions at group-best layer
        best_l = msub.groupby("layer_idx")["performance"].mean().idxmax()
        part_means = msub[msub["layer_idx"] == best_l].groupby("partition")["performance"].mean()
        ci_rows.append({
            "model": m,
            "mean_r": float(s_best.mean()),
            "sem": float(s_best.std(ddof=1) / np.sqrt(len(s_best))),
            "ci95_lo": float(ci_lo),
            "ci95_hi": float(ci_hi),
            "subj_min": float(s_best.min()),
            "subj_max": float(s_best.max()),
            "part_min": float(part_means.min()),
            "part_max": float(part_means.max()),
        })
    cidf = pd.DataFrame(ci_rows)
    cidf.to_csv(OUT_DIR / "hierarchical_ci.csv", index=False)
    print(cidf.round(5).to_string(index=False))

    # 3. Check exact data sizes in manifest.jsonl.gz for a full re-fit estimate
    print("\n=== 3. RE-FIT DATA VOLUME ESTIMATE FROM MANIFEST ===")
    bold_b = 0
    samp_b = 0
    nuis_b = 0
    ez_npz_b = 0
    ddqn_npz_b = 0
    hrr_npz_b = 0
    lrm_hl_npz_b = 0
    res_npz_b = 0
    with gzip.open(DATA_DIR / "manifest.jsonl.gz", "rt") as f:
        for line in f:
            rec = json.loads(line)
            p = rec.get("release_path", "")
            sz = (rec.get("payload") or {}).get("size_bytes") or 0
            if p.startswith("neural/sub-"):
                sub = p.split("/")[1]
                in_21 = int(sub.split("-")[1]) >= 12
                if not in_21:
                    continue
                if p.endswith("/bold.npz"):
                    bold_b += sz
                elif p.endswith("/samples.npz"):
                    samp_b += sz
                elif p.endswith("/nuisance.npz"):
                    nuis_b += sz
                elif p.endswith("/efficientzero.npz"):
                    ez_npz_b += sz
                elif p.endswith("/ddqn.npz"):
                    ddqn_npz_b += sz
                elif p.endswith("/empa/hrr.npz"):
                    hrr_npz_b += sz
                elif any(x in p for x in [
                    "qwen3.5-9b/elaborate--all--main.npz",
                    "qwen3.5-27b/elaborate--all--main.npz",
                    "qwen3.5-35b-a3b/elaborate--all--main.npz",
                    "qwen3.5-122b-a10b/elaborate--all--main.npz",
                    "deepseek-v3.2/elaborate--compressed--main.npz",
                    "deepseek-v4-flash/elaborate--compressed--main.npz",
                    "deepseek-v4-pro/elaborate--compressed--main.npz",
                ]) and not p.endswith(".alignment.json"):
                    lrm_hl_npz_b += sz
            elif p.startswith("results/neural/encoding/"):
                res_npz_b += sz

    print(f"21-subject BOLD: {bold_b/1e9:.2f} GB")
    print(f"21-subject samples+nuisance: {(samp_b+nuis_b)/1e6:.2f} MB")
    print(f"21-subject EZ npz: {ez_npz_b/1e9:.2f} GB")
    print(f"21-subject DDQN npz: {ddqn_npz_b/1e9:.2f} GB")
    print(f"21-subject HRR npz: {hrr_npz_b/1e9:.2f} GB")
    print(f"21-subject 7 headline LRM npz: {lrm_hl_npz_b/1e9:.2f} GB")
    print(f"Total 21-subject headline encoding input download: {(bold_b+samp_b+nuis_b+ez_npz_b+ddqn_npz_b+hrr_npz_b+lrm_hl_npz_b)/1e9:.2f} GB")
    print(f"Archived results/neural/encoding/: {res_npz_b/1e9:.2f} GB")


if __name__ == "__main__":
    main()
