#!/usr/bin/env python3
"""
Analyze refit encoding results and released master_encoding_data.csv:
  1. Pilot reproduction check vs released `master_encoding_data.csv` (sub-13).
  2. EZ hook-to-layer-index mapping verification (claim E4).
  3. 21-subject nested layer selection (LOSO, LOPO, fixed-mid, median) vs
     paper's best-on-test and per-subject-best selection across 6 ROI groups & 23 ROIs.
  4. Subject-level bootstrap CIs (B=5,000) and paired differences (n=21):
     Qwen3.5-9B vs EZ, DDQN, HRR, and fresh 21-subject Base: GameSummary.
  5. Joint variance partitioning (n=17, sub-12..28): Qwen-L16 + GameSummary + Nuisance.
  6. Publication figure comparing models & simple baselines per ROI group.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
REFIT_DIR = REPO_ROOT / "audit2" / "refit"

ROI_GROUPS = {
    "Frontal": ["IFGtriang", "IFGoperc", "MFG", "SFG", "OFC"],
    "Motor": ["PreCG", "SMA", "PoCG", "ROL"],
    "Parietal": ["IPG", "AG", "SMG", "PCUN"],
    "Visual": ["IOG", "MOG", "SOG", "FFG", "MTG"],
    "Early Visual": ["LING", "CAL", "CUN"],
    "Striatal": ["Caudate", "Putamen"],
}
GROUP_ORDER = ["Early Visual", "Visual", "Parietal", "Motor", "Frontal", "Striatal"]
ALL_ROIS = [r for rs in ROI_GROUPS.values() for r in rs]
ROI_TO_GROUP = {r: g for g, rs in ROI_GROUPS.items() for r in rs}


def collapse_sides_partitions(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["model", "layer_idx", "band", "subject", "ROI"], as_index=False)[
            "performance"
        ]
        .mean()
    )


def verify_pilot_vs_master(pilot_csv: Path, master_csv: Path, out_dir: Path) -> None:
    pilot = pd.read_csv(pilot_csv)
    master = pd.read_csv(master_csv, low_memory=False)
    master_s13 = master[(master["subject"] == "sub-13") & (master["band"] == "main")].copy()
    pilot_main = pilot[pilot["band"] == "main"].copy()

    p_roi = pilot_main.groupby(["model", "layer_idx", "ROI", "side"], as_index=False)[
        "performance"
    ].mean()
    m_roi = master_s13.groupby(["model", "layer_idx", "ROI", "side"], as_index=False)[
        "performance"
    ].mean()

    rows = []
    for model in ("qwen35_9b", "ddqn", "hrr"):
        pm = p_roi[p_roi["model"] == model]
        mm = m_roi[m_roi["model"] == model]
        merged = pm.merge(
            mm, on=["model", "layer_idx", "ROI", "side"], suffixes=("_refit", "_master")
        )
        for lidx, grp in merged.groupby("layer_idx"):
            r_val, p_val = stats.pearsonr(
                grp["performance_refit"], grp["performance_master"]
            )
            mae = float(np.mean(np.abs(grp["performance_refit"] - grp["performance_master"])))
            rows.append(
                {
                    "model": model,
                    "layer_idx": int(lidx),
                    "n_roi_sides": len(grp),
                    "mean_refit": round(float(grp["performance_refit"].mean()), 6),
                    "mean_master": round(float(grp["performance_master"].mean()), 6),
                    "diff_mean": round(
                        float(grp["performance_refit"].mean() - grp["performance_master"].mean()),
                        6,
                    ),
                    "mae": round(mae, 6),
                    "corr_across_rois": round(float(r_val), 5),
                    "p_val": float(p_val),
                }
            )

    p_ez = p_roi[p_roi["model"] == "ez"]
    m_ez = m_roi[m_roi["model"] == "ez"]
    ez_matrix_rows = []
    for ref_lidx, rgrp in p_ez.groupby("layer_idx"):
        best_match = None
        best_r = -2.0
        for mast_lidx, mgrp in m_ez.groupby("layer_idx"):
            mg = rgrp.merge(mgrp, on=["ROI", "side"], suffixes=("_refit", "_master"))
            r_val = float(stats.pearsonr(mg["performance_refit"], mg["performance_master"])[0])
            mae = float(np.mean(np.abs(mg["performance_refit"] - mg["performance_master"])))
            ez_matrix_rows.append(
                {
                    "refit_hook_idx": int(ref_lidx),
                    "master_layer_idx": int(mast_lidx),
                    "corr": round(r_val, 5),
                    "mae": round(mae, 6),
                    "mean_refit": round(float(mg["performance_refit"].mean()), 6),
                    "mean_master": round(float(mg["performance_master"].mean()), 6),
                }
            )
            if r_val > best_r:
                best_r = r_val
                best_match = (int(mast_lidx), mae)
        rows.append(
            {
                "model": "ez",
                "layer_idx": int(ref_lidx),
                "n_roi_sides": len(rgrp),
                "mean_refit": round(float(rgrp["performance"].mean()), 6),
                "mean_master": round(
                    float(m_ez[m_ez["layer_idx"] == best_match[0]]["performance"].mean()), 6
                ),
                "diff_mean": round(
                    float(
                        rgrp["performance"].mean()
                        - m_ez[m_ez["layer_idx"] == best_match[0]]["performance"].mean()
                    ),
                    6,
                ),
                "mae": round(best_match[1], 6),
                "corr_across_rois": round(best_r, 5),
                "p_val": 0.0,
                "matched_master_layer_idx": best_match[0],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "pilot_vs_master.csv", index=False)
    pd.DataFrame(ez_matrix_rows).to_csv(out_dir / "pilot_ez_hook_matching.csv", index=False)

    p_col = collapse_sides_partitions(pilot_main)
    p_col["group"] = p_col["ROI"].map(ROI_TO_GROUP)
    grp_summary = (
        p_col.groupby(["model", "layer_idx", "group"], as_index=False)["performance"]
        .mean()
        .pivot(index=["model", "layer_idx"], columns="group", values="performance")
        .reset_index()
    )
    grp_summary.to_csv(out_dir / "pilot_group_summary.csv", index=False)


def select_layer_scores(
    df_roi: pd.DataFrame,
    model: str,
    rule: str,
    band: str = "main",
) -> pd.DataFrame:
    sub = df_roi[(df_roi["model"] == model) & (df_roi["band"] == band)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["subject", "ROI", "performance"])

    by_srpl = sub.groupby(
        ["subject", "ROI", "partition", "layer_idx"], as_index=False
    )["performance"].mean()
    by_srl = by_srpl.groupby(["subject", "ROI", "layer_idx"], as_index=False)[
        "performance"
    ].mean()

    layers = sorted(by_srl["layer_idx"].unique())
    if len(layers) == 1 or rule == "single":
        return by_srl[["subject", "ROI", "performance"]].copy()

    if rule == "best_on_test":
        mean_rl = by_srl.groupby(["ROI", "layer_idx"], as_index=False)[
            "performance"
        ].mean()
        best_l = mean_rl.loc[mean_rl.groupby("ROI")["performance"].idxmax()][
            ["ROI", "layer_idx"]
        ]
        return by_srl.merge(best_l, on=["ROI", "layer_idx"])[
            ["subject", "ROI", "performance"]
        ]

    if rule == "per_subj_best":
        idx = by_srl.groupby(["subject", "ROI"])["performance"].idxmax()
        return by_srl.loc[idx, ["subject", "ROI", "performance"]].copy()

    if rule == "nested_loso":
        subjects = sorted(by_srl["subject"].unique())
        out_rows = []
        for s_hold in subjects:
            train = by_srl[by_srl["subject"] != s_hold]
            mean_rl = train.groupby(["ROI", "layer_idx"], as_index=False)[
                "performance"
            ].mean()
            best_l = mean_rl.loc[mean_rl.groupby("ROI")["performance"].idxmax()][
                ["ROI", "layer_idx"]
            ]
            test_s = by_srl[by_srl["subject"] == s_hold].merge(
                best_l, on=["ROI", "layer_idx"]
            )
            out_rows.append(test_s[["subject", "ROI", "performance"]])
        return pd.concat(out_rows, ignore_index=True)

    if rule == "nested_lopo":
        partitions = sorted(by_srpl["partition"].unique())
        out_rows = []
        for p_hold in partitions:
            train = by_srpl[by_srpl["partition"] != p_hold]
            mean_srl = train.groupby(["subject", "ROI", "layer_idx"], as_index=False)[
                "performance"
            ].mean()
            best_srl = mean_srl.loc[
                mean_srl.groupby(["subject", "ROI"])["performance"].idxmax()
            ][["subject", "ROI", "layer_idx"]]
            test_p = by_srpl[by_srpl["partition"] == p_hold].merge(
                best_srl, on=["subject", "ROI", "layer_idx"]
            )
            out_rows.append(test_p[["subject", "ROI", "performance"]])
        return (
            pd.concat(out_rows, ignore_index=True)
            .groupby(["subject", "ROI"], as_index=False)["performance"]
            .mean()
        )

    if rule == "fixed_mid":
        mid_map = {"qwen35_9b": 16, "ez": 3, "ddqn": 1}
        target_l = mid_map.get(model, layers[len(layers) // 2])
        if target_l not in layers:
            target_l = min(layers, key=lambda x: abs(x - target_l))
        return by_srl[by_srl["layer_idx"] == target_l][
            ["subject", "ROI", "performance"]
        ].copy()

    if rule == "median_layer":
        return by_srl.groupby(["subject", "ROI"], as_index=False)[
            "performance"
        ].median()

    raise ValueError(f"Unknown rule: {rule}")


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return (
        float(values.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def analyze_full(
    out_dir: Path,
    fig_path: Path,
    master_csv: Path,
    pilot_csv: Path,
    gamestate_csv: Path,
    joint_csvs: list[Path],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(master_csv, low_memory=False)
    pilot = pd.read_csv(pilot_csv)
    gs20 = pd.read_csv(gamestate_csv)
    gs21 = pd.concat(
        [pilot[pilot["model"] == "base_gamestate_summary"], gs20], ignore_index=True
    )
    combined = pd.concat([master, gs21], ignore_index=True)
    combined = combined[combined["ROI"].isin(ALL_ROIS)].copy()

    specs = [
        ("qwen35_9b", "best_on_test", "Qwen-9B (best-on-test)"),
        ("qwen35_9b", "per_subj_best", "Qwen-9B (per-subj best)"),
        ("qwen35_9b", "nested_loso", "Qwen-9B (nested LOSO)"),
        ("qwen35_9b", "nested_lopo", "Qwen-9B (nested LOPO)"),
        ("qwen35_9b", "fixed_mid", "Qwen-9B (L16 fixed)"),
        ("qwen35_9b", "median_layer", "Qwen-9B (median layer)"),
        ("base_gamestate_summary", "single", "Base: GameSummary"),
        ("ez", "best_on_test", "EZ (best-on-test)"),
        ("ez", "nested_loso", "EZ (nested LOSO)"),
        ("ddqn", "best_on_test", "DDQN (best-on-test)"),
        ("ddqn", "nested_loso", "DDQN (nested LOSO)"),
        ("hrr", "single", "HRR"),
    ]

    subject_group_scores: dict[str, dict[str, dict[str, pd.Series]]] = {"main": {}, "full": {}}
    summary_rows = []
    per_roi_rows = []

    for band in ("main", "full"):
        for model, rule, label in specs:
            sr = select_layer_scores(combined, model, rule, band=band)
            if sr.empty:
                continue
            sr["group"] = sr["ROI"].map(ROI_TO_GROUP)
            grp_subj = sr.groupby(["group", "subject"])["performance"].mean()
            all_subj = sr.groupby("subject")["performance"].mean()

            subject_group_scores[band][label] = {
                g: grp_subj.loc[g] for g in GROUP_ORDER
            }
            subject_group_scores[band][label]["All 23 ROIs"] = all_subj

            for gname in GROUP_ORDER + ["All 23 ROIs"]:
                vals = (
                    all_subj.values
                    if gname == "All 23 ROIs"
                    else grp_subj.loc[gname].values
                )
                mean, lo, hi = bootstrap_ci(vals)
                summary_rows.append(
                    {
                        "band": band,
                        "label": label,
                        "model": model,
                        "rule": rule,
                        "group": gname,
                        "n_subjects": len(vals),
                        "mean_r": round(mean, 6),
                        "ci95_lo": round(lo, 6),
                        "ci95_hi": round(hi, 6),
                    }
                )

            if band == "main" and label in (
                "Qwen-9B (best-on-test)",
                "Qwen-9B (nested LOSO)",
                "Base: GameSummary",
                "EZ (nested LOSO)",
                "DDQN (nested LOSO)",
                "HRR",
            ):
                for roi, rgrp in sr.groupby("ROI"):
                    mean, lo, hi = bootstrap_ci(rgrp["performance"].values)
                    per_roi_rows.append(
                        {
                            "label": label,
                            "group": ROI_TO_GROUP[roi],
                            "ROI": roi,
                            "n_subjects": len(rgrp),
                            "mean_r": round(mean, 6),
                            "ci95_lo": round(lo, 6),
                            "ci95_hi": round(hi, 6),
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "full_group_summary.csv", index=False)
    pd.DataFrame(per_roi_rows).to_csv(out_dir / "full_per_roi_summary.csv", index=False)

    # Pairwise comparisons (n=21)
    pairwise_rows = []
    for band in ("main", "full"):
        pairs = [
            ("Qwen-9B (nested LOSO)", "Base: GameSummary"),
            ("Qwen-9B (best-on-test)", "Base: GameSummary"),
            ("Qwen-9B (nested LOSO)", "EZ (nested LOSO)"),
            ("Qwen-9B (nested LOSO)", "DDQN (nested LOSO)"),
            ("Qwen-9B (nested LOSO)", "HRR"),
            ("Base: GameSummary", "EZ (nested LOSO)"),
            ("Base: GameSummary", "DDQN (nested LOSO)"),
        ]
        for a_lbl, b_lbl in pairs:
            for gname in GROUP_ORDER + ["All 23 ROIs"]:
                sa = subject_group_scores[band][a_lbl][gname]
                sb = subject_group_scores[band][b_lbl][gname]
                idx = sa.index.intersection(sb.index)
                diff = sa.loc[idx].values - sb.loc[idx].values
                md, lo, hi = bootstrap_ci(diff)
                t_st, p_val = stats.ttest_rel(sa.loc[idx].values, sb.loc[idx].values)
                pairwise_rows.append(
                    {
                        "band": band,
                        "group": gname,
                        "model_a": a_lbl,
                        "model_b": b_lbl,
                        "mean_a": round(float(sa.loc[idx].mean()), 6),
                        "mean_b": round(float(sb.loc[idx].mean()), 6),
                        "diff_a_minus_b": round(md, 6),
                        "diff_ci95_lo": round(lo, 6),
                        "diff_ci95_hi": round(hi, 6),
                        "paired_t": round(float(t_st), 4),
                        "paired_p": float(p_val),
                    }
                )
    pd.DataFrame(pairwise_rows).to_csv(out_dir / "full_pairwise_comparisons.csv", index=False)

    # Joint variance partitioning (n=17, sub-12..28)
    jdf = pd.concat([pd.read_csv(p) for p in joint_csvs], ignore_index=True)
    jdf = jdf[jdf["ROI"].isin(ALL_ROIS)].copy()
    subs_j = sorted(jdf["subject"].unique())
    j_sr = jdf.groupby(["band", "subject", "ROI"], as_index=False)["performance"].mean()
    j_sr["group"] = j_sr["ROI"].map(ROI_TO_GROUP)
    j_grp = j_sr.groupby(["band", "group", "subject"])["performance"].mean()
    j_all = j_sr.groupby(["band", "subject"])["performance"].mean()

    # Paired standalone Q16 and GS on the exact same 17 subjects
    q16_s = combined[
        (combined["model"] == "qwen35_9b")
        & (combined["layer_idx"] == 16)
        & (combined["subject"].isin(subs_j))
    ].groupby(["band", "subject", "ROI"], as_index=False)["performance"].mean()
    q16_s["group"] = q16_s["ROI"].map(ROI_TO_GROUP)
    q16_grp = q16_s.groupby(["band", "group", "subject"])["performance"].mean()
    q16_all = q16_s.groupby(["band", "subject"])["performance"].mean()

    gs_s = gs21[gs21["subject"].isin(subs_j)].groupby(
        ["band", "subject", "ROI"], as_index=False
    )["performance"].mean()
    gs_s["group"] = gs_s["ROI"].map(ROI_TO_GROUP)
    gs_grp = gs_s.groupby(["band", "group", "subject"])["performance"].mean()
    gs_all = gs_s.groupby(["band", "subject"])["performance"].mean()

    j_rows = []
    for gname in GROUP_ORDER + ["All 23 ROIs"]:
        def get_series(grp_df, all_df, band_name):
            return all_df.loc[band_name] if gname == "All 23 ROIs" else grp_df.loc[(band_name, gname)]

        jf = get_series(j_grp, j_all, "full")
        jq = get_series(j_grp, j_all, "qwen")
        jgs = get_series(j_grp, j_all, "gamestate")
        jnq = get_series(j_grp, j_all, "no_qwen")
        jngs = get_series(j_grp, j_all, "no_gamestate")
        jnu = get_series(j_grp, j_all, "nuis_only")
        qm = get_series(q16_grp, q16_all, "main")
        qf = get_series(q16_grp, q16_all, "full")
        gsm = get_series(gs_grp, gs_all, "main")
        gsf = get_series(gs_grp, gs_all, "full")

        idx = jf.index
        uq_diff = jf.loc[idx].values - jnq.loc[idx].values
        ugs_diff = jf.loc[idx].values - jngs.loc[idx].values
        _, p_uq = stats.ttest_rel(jf.loc[idx].values, jnq.loc[idx].values)
        _, p_ugs = stats.ttest_rel(jf.loc[idx].values, jngs.loc[idx].values)

        row = {"group": gname, "n_subjects": len(idx)}
        for k, vals in [
            ("joint_full", jf.loc[idx].values),
            ("joint_qwen_band", jq.loc[idx].values),
            ("joint_gamestate_band", jgs.loc[idx].values),
            ("joint_nuisance_band", jnu.loc[idx].values),
            ("joint_no_qwen", jnq.loc[idx].values),
            ("joint_no_gamestate", jngs.loc[idx].values),
            ("unique_qwen_in_joint", uq_diff),
            ("unique_gamestate_in_joint", ugs_diff),
            ("solo_qwenL16_main", qm.loc[idx].values),
            ("solo_qwenL16_full", qf.loc[idx].values),
            ("solo_gamestate_main", gsm.loc[idx].values),
            ("solo_gamestate_full", gsf.loc[idx].values),
        ]:
            m_v, lo_v, hi_v = bootstrap_ci(vals)
            row[f"{k}_mean"] = round(m_v, 6)
            row[f"{k}_ci95_lo"] = round(lo_v, 6)
            row[f"{k}_ci95_hi"] = round(hi_v, 6)
        row["unique_qwen_p"] = float(p_uq)
        row["unique_gamestate_p"] = float(p_ugs)
        j_rows.append(row)

    j_out = pd.DataFrame(j_rows)
    j_out.to_csv(out_dir / "joint_variance_partitioning.csv", index=False)

    # Figure: 2-row comparison across 6 ROI groups
    # Row 0: band=main (paper's metric) comparing Qwen-9B (best-on-test, nested LOSO, nested LOPO),
    #        Base: GameSummary (n=21), EZ (nested LOSO), DDQN (nested LOSO), HRR
    # Row 1: band=full (total model r) comparing Qwen-9B, Base: GameSummary, EZ, and Joint (n=17)
    fig, axes = plt.subplots(2, 6, figsize=(19, 8.2), sharey=False)

    row0_specs = [
        ("Qwen-9B (best-on-test)", "Qwen-9B\n(test-best)", "#807DBA"),
        ("Qwen-9B (nested LOSO)", "Qwen-9B\n(LOSO)", "#54278f"),
        ("Qwen-9B (nested LOPO)", "Qwen-9B\n(LOPO)", "#9E9AC8"),
        ("Base: GameSummary", "GameSum\n(75-d)", "#2b8cbe"),
        ("EZ (nested LOSO)", "EZ\n(LOSO)", "#7A0177"),
        ("DDQN (nested LOSO)", "DDQN\n(LOSO)", "#CB181D"),
        ("HRR", "HRR", "#31A354"),
    ]
    main_df = summary_df[summary_df["band"] == "main"]
    for gi, gname in enumerate(GROUP_ORDER):
        ax = axes[0, gi]
        sub_g = main_df[main_df["group"] == gname].set_index("label")
        xs = np.arange(len(row0_specs))
        means = [sub_g.loc[k, "mean_r"] for k, _, _ in row0_specs]
        elo = [sub_g.loc[k, "mean_r"] - sub_g.loc[k, "ci95_lo"] for k, _, _ in row0_specs]
        ehi = [sub_g.loc[k, "ci95_hi"] - sub_g.loc[k, "mean_r"] for k, _, _ in row0_specs]
        cols = [c for _, _, c in row0_specs]
        ax.bar(xs, means, yerr=[elo, ehi], color=cols, edgecolor="black", linewidth=0.6, capsize=2.5, zorder=3)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title(gname, fontsize=12, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([s for _, s, _ in row0_specs], rotation=45, ha="right", fontsize=7.5)
        ax.grid(axis="y", alpha=0.3)
        if gi == 0:
            ax.set_ylabel("Partial band r\n(band=main, n=21)", fontsize=10, fontweight="bold")

    # Row 1: band=full (n=21 for standalone + n=17 Joint full & Joint Qwen-band)
    full_df = summary_df[summary_df["band"] == "full"]
    j_indexed = j_out.set_index("group")
    for gi, gname in enumerate(GROUP_ORDER):
        ax = axes[1, gi]
        sub_g = full_df[full_df["group"] == gname].set_index("label")
        items = [
            ("GameSum\n+Nuis (n=21)", sub_g.loc["Base: GameSummary", "mean_r"], sub_g.loc["Base: GameSummary", "ci95_lo"], sub_g.loc["Base: GameSummary", "ci95_hi"], "#2b8cbe"),
            ("EZ\n+Nuis (n=21)", sub_g.loc["EZ (best-on-test)", "mean_r"], sub_g.loc["EZ (best-on-test)", "ci95_lo"], sub_g.loc["EZ (best-on-test)", "ci95_hi"], "#7A0177"),
            ("Qwen-9B\n+Nuis (n=21)", sub_g.loc["Qwen-9B (best-on-test)", "mean_r"], sub_g.loc["Qwen-9B (best-on-test)", "ci95_lo"], sub_g.loc["Qwen-9B (best-on-test)", "ci95_hi"], "#54278f"),
            ("Joint Full\n(n=17)", j_indexed.loc[gname, "joint_full_mean"], j_indexed.loc[gname, "joint_full_ci95_lo"], j_indexed.loc[gname, "joint_full_ci95_hi"], "#e6550d"),
            ("Joint Qwen\nBand (n=17)", j_indexed.loc[gname, "joint_qwen_band_mean"], j_indexed.loc[gname, "joint_qwen_band_ci95_lo"], j_indexed.loc[gname, "joint_qwen_band_ci95_hi"], "#9E9AC8"),
            ("Joint GS\nBand (n=17)", j_indexed.loc[gname, "joint_gamestate_band_mean"], j_indexed.loc[gname, "joint_gamestate_band_ci95_lo"], j_indexed.loc[gname, "joint_gamestate_band_ci95_hi"], "#6baed6"),
        ]
        xs = np.arange(len(items))
        means = [x[1] for x in items]
        elo = [x[1] - x[2] for x in items]
        ehi = [x[3] - x[1] for x in items]
        cols = [x[4] for x in items]
        ax.bar(xs, means, yerr=[elo, ehi], color=cols, edgecolor="black", linewidth=0.6, capsize=2.5, zorder=3)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([x[0] for x in items], rotation=45, ha="right", fontsize=7.5)
        ax.grid(axis="y", alpha=0.3)
        if gi == 0:
            ax.set_ylabel("Full model / Joint r\n(band=full & split)", fontsize=10, fontweight="bold")

    fig.suptitle(
        "Reason to Play Neural Audit: Nested Layer Selection, Non-Neural GameSummary Baseline, & Joint Variance Partitioning\n"
        "Top: partial main-band r (n=21); Bottom: full-model r & joint Qwen-L16 + GameSummary decomposition (error bars = 95% subject bootstrap CI)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--roi-csv", type=Path, default=REFIT_DIR / "results" / "pilot_roi.csv")
    parser.add_argument("--master-csv", type=Path, default=REFIT_DIR / "data" / "master_subset.csv")
    parser.add_argument("--gamestate-csv", type=Path, default=REFIT_DIR / "results" / "baseline_gamestate_roi.csv")
    parser.add_argument(
        "--joint-csvs",
        type=Path,
        nargs="+",
        default=[
            REFIT_DIR / "results" / "joint_part1_roi.csv",
            REFIT_DIR / "results" / "joint_part2_roi.csv",
        ],
    )
    parser.add_argument("--out-dir", type=Path, default=REFIT_DIR / "results")
    parser.add_argument("--fig-path", type=Path, default=REFIT_DIR / "figures" / "models_vs_baselines.png")
    args = parser.parse_args()

    if args.mode == "pilot":
        verify_pilot_vs_master(args.roi_csv, args.master_csv, args.out_dir)
    else:
        analyze_full(
            args.out_dir,
            args.fig_path,
            args.master_csv,
            args.roi_csv,
            args.gamestate_csv,
            args.joint_csvs,
        )


if __name__ == "__main__":
    main()
