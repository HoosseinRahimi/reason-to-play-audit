#!/usr/bin/env python3
"""Investigation 6: Statistical robustness, pseudoreplication, LOO, and aggregation sensitivity.

Computes:
- Naive i.i.d. vs cluster bootstrap CIs (quantifying pseudoreplication inflation)
- Capability curve naive trajectory SEM vs cluster-robust SEM (subject/game-cohort)
- Leave-one-game-out (7 games & 12 game-cohorts), leave-one-participant-out (32 humans),
  leave-one-run-out (DDQN 88, EMPA 18), and single-observation influence
- Alternative aggregations: pooled, per-game macro (7), per-game-cohort macro (12),
  per-level macro, Level-0-only (zero survivorship bias), B.1 4-game subset, vgfmri4-only
- Joint game-cohort paired bootstrap + Holm-Bonferroni multiplicity correction for
  LRM vs EMPA, LRM vs DDQN, LRM vs EZ, and pairwise LRM differences.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "upstream").is_dir():
    sys.path.insert(0, str(ROOT / "upstream"))

from analysis.behavioral import plots as P  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", ROOT / "out"))
REBUILT_WARMUP_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"

LRM_MODELS = P.ALL_LLM_MODELS
LRM_SHORT = P.LLM_SHORT
B1_FOUR_GAMES = {"bait", "chase", "helper", "lemmings"}

AGENTS = [
    ("DDQN", "DDQN", False),
    ("EfficientZero", "EfficientZero", False),
    ("EMPA", "EMPA", False),
] + [(LRM_SHORT[m], m, True) for m in LRM_MODELS]


def sel(df: pd.DataFrame, model_key: str, is_llm: bool) -> pd.DataFrame:
    if is_llm:
        return df[(df.model == model_key) & (df.rationale_mode == "copied-reasoning") & (df.suggestion_level == "elaborate")]
    return df[df.model == model_key]


def emd_log1p(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(wasserstein_distance(np.log1p(a), np.log1p(b)))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def main() -> None:
    raw_df = P.load_data(REBUILT_WARMUP_CSV)
    surv = P.derive_survival(raw_df, include_ez_curriculum=True, censor_after_failure=True, consecutive_wins_required=2)
    obs = surv[surv.observed == 1].copy()
    obs["disc"] = obs["discovery_steps"].astype(float)

    # ------------------------------------------------------------------
    # 1. Pseudoreplication check: Naive i.i.d. vs Cluster Bootstrap CIs
    # ------------------------------------------------------------------
    print("=== 1. Naive i.i.d. vs Cluster Bootstrap CIs (B=2000) ===", flush=True)
    rng = np.random.default_rng(123)
    B = 2000
    h_obs = obs[obs.model == "Human"]
    h_vals = h_obs["disc"].values

    # Cluster units for human: subject (32); DDQN: run (88); EMPA: instance (18); LRM/EZ: game|cohort (12/11)
    h_subj_units = {u: g["disc"].values for u, g in h_obs.groupby("instance_id")}
    all_h_subjs = sorted(raw_df[raw_df.model == "Human"]["instance_id"].unique())

    pseudo_rows = []
    for label, mkey, is_llm in AGENTS:
        sub = sel(obs, mkey, is_llm)
        a_vals = sub["disc"].values
        pt = emd_log1p(h_vals, a_vals)

        # Naive i.i.d. bootstrap (resampling individual discovery observations)
        naive_b = np.empty(B)
        for b in range(B):
            hb = rng.choice(h_vals, size=len(h_vals), replace=True)
            ab = rng.choice(a_vals, size=len(a_vals), replace=True)
            naive_b[b] = emd_log1p(hb, ab)
        n_lo, n_hi = np.percentile(naive_b, [2.5, 97.5])

        # Cluster bootstrap
        raw_sub = sel(raw_df[raw_df.level <= 8], mkey, is_llm)
        if label == "DDQN":
            u_col = "instance_id"
            all_u = sorted(raw_sub[u_col].unique())
            u_map = {u: g["disc"].values for u, g in sub.groupby(u_col)}
        elif label == "EMPA":
            all_u = sorted((raw_sub["game"] + "|" + raw_sub["cohort"] + "|" + raw_sub["instance_id"]).unique())
            u_map = {u: g["disc"].values for u, g in sub.groupby(sub["game"] + "|" + sub["cohort"] + "|" + sub["instance_id"])}
        else:
            all_u = sorted((raw_sub["game"] + "|" + raw_sub["cohort"]).unique())
            u_map = {u: g["disc"].values for u, g in sub.groupby(sub["game"] + "|" + sub["cohort"])}

        clust_b = np.full(B, np.nan)
        for b in range(B):
            hs = rng.choice(all_h_subjs, size=len(all_h_subjs), replace=True)
            hb = np.concatenate([h_subj_units[s] for s in hs if s in h_subj_units])
            au = rng.choice(all_u, size=len(all_u), replace=True)
            parts = [u_map[u] for u in au if u in u_map]
            if parts:
                ab = np.concatenate(parts)
                if len(ab) >= 2:
                    clust_b[b] = emd_log1p(hb, ab)
        valid_c = clust_b[~np.isnan(clust_b)]
        c_lo, c_hi = np.percentile(valid_c, [2.5, 97.5])

        pseudo_rows.append({
            "agent": label,
            "n_obs": len(a_vals),
            "n_clusters": len(all_u),
            "EMD_PC": pt,
            "naive_width": n_hi - n_lo,
            "naive_ci": f"[{n_lo:.3f}, {n_hi:.3f}]",
            "cluster_width": c_hi - c_lo,
            "cluster_ci": f"[{c_lo:.3f}, {c_hi:.3f}]",
            "width_ratio": (c_hi - c_lo) / (n_hi - n_lo),
        })
    pseudo_df = pd.DataFrame(pseudo_rows)
    pseudo_df.to_csv(OUT_DIR / "inv6_pseudoreplication_cis.csv", index=False)
    print(pseudo_df.round(3).to_string(index=False))

    # Also check Capability Curve at 1600 steps: naive trajectory SEM vs cluster-aggregated SEM
    print("\n=== 1b. Capability Curve @ 1600 steps: Trajectory-level SEM vs Cluster SEM ===")
    cap_rows = []
    group_keys = ["agent_type", "model", "rationale_mode", "suggestion_level", "instance_id", "game", "cohort"]
    for label, mkey, is_llm in [("Human", "Human", False)] + AGENTS:
        sub_raw = raw_df[raw_df.model == "Human"] if label == "Human" else sel(raw_df, mkey, is_llm)
        traj_recs = []
        for keys, gdf in sub_raw.groupby(group_keys):
            gl = gdf[gdf["level"] <= 8].sort_values("level")
            cum = int(gdf[gdf["level"] > 8]["episode_steps"].apply(sum).sum()) if label == "EfficientZero" else 0
            xs, ys = [0], [0]
            for lvl in range(9):
                lr = gl[gl["level"] == lvl]
                if len(lr) == 0:
                    break
                mast = False
                streak = 0
                for s, o in zip(lr.iloc[0]["episode_steps"], lr.iloc[0]["episode_outcomes"]):
                    cum += s
                    if o == "win":
                        streak += 1
                        if streak >= 2:
                            mast = True
                            xs.append(cum)
                            ys.append(lvl + 1)
                            break
                    else:
                        streak = 0
                if not mast:
                    xs.append(cum)
                    ys.append(lvl)
                    break
            idx = max(0, min(int(np.searchsorted(xs, 1600, side="right")) - 1, len(ys) - 1))
            traj_recs.append({"inst": keys[4], "gc": f"{keys[5]}|{keys[6]}", "game": keys[5], "val": float(ys[idx])})
        tdf = pd.DataFrame(traj_recs)
        naive_sem = tdf["val"].std(ddof=1) / np.sqrt(len(tdf))
        # Cluster by subject (Human), game (DDQN), instance/game (EMPA), game-cohort (LRMs/EZ)
        if label == "Human":
            c_means = tdf.groupby("inst")["val"].mean()
            c_label = "subject (32)"
        elif label == "DDQN":
            c_means = tdf.groupby("game")["val"].mean()
            c_label = "game (6)"
        elif label == "EMPA":
            c_means = tdf.groupby("gc")["val"].mean()
            c_label = "game-cohort (12)"
        else:
            c_means = tdf.groupby("gc")["val"].mean()
            c_label = f"game-cohort ({len(c_means)})"
        clust_sem = c_means.std(ddof=1) / np.sqrt(len(c_means))
        cap_rows.append({
            "agent": label,
            "n_traj": len(tdf),
            "mean_lvl_1600": tdf["val"].mean(),
            "naive_sem": naive_sem,
            "cluster_unit": c_label,
            "cluster_sem": clust_sem,
            "sem_inflation": clust_sem / naive_sem if naive_sem > 0 else np.nan,
        })
    cap_sem_df = pd.DataFrame(cap_rows)
    cap_sem_df.to_csv(OUT_DIR / "inv6_capability_sem.csv", index=False)
    print(cap_sem_df.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Alternative Aggregations & Subsets
    # ------------------------------------------------------------------
    print("\n=== 2. Alternative Aggregations & Subsets (EMD log1p) ===", flush=True)
    agg_rows = []
    for label, mkey, is_llm in AGENTS:
        sub = sel(obs, mkey, is_llm)
        # (a) Pooled (PC)
        e_pool = emd_log1p(h_vals, sub["disc"].values)
        # (b) Per-game-cohort macro (12)
        gc_emds = []
        for (g, c), hg in h_obs.groupby(["game", "cohort"]):
            ag = sub[(sub.game == g) & (sub.cohort == c)]["disc"].values
            e = emd_log1p(hg["disc"].values, ag)
            if not np.isnan(e):
                gc_emds.append(e)
        # (c) Per-game macro (7 distinct games)
        g_emds = []
        for g, hg in h_obs.groupby("game"):
            ag = sub[sub.game == g]["disc"].values
            e = emd_log1p(hg["disc"].values, ag)
            if not np.isnan(e):
                g_emds.append(e)
        # (d) Per-level macro (0..8) & Level-0 only (zero survivorship bias)
        l_emds = []
        for l, hl in h_obs.groupby("level"):
            al = sub[sub.level == l]["disc"].values
            e = emd_log1p(hl["disc"].values, al)
            if not np.isnan(e):
                l_emds.append(e)
        e_l0 = emd_log1p(h_obs[h_obs.level == 0]["disc"].values, sub[sub.level == 0]["disc"].values)
        # (e) B.1 4-game subset (bait, chase, helper, lemmings)
        e_b1 = emd_log1p(
            h_obs[h_obs.game.isin(B1_FOUR_GAMES)]["disc"].values,
            sub[sub.game.isin(B1_FOUR_GAMES)]["disc"].values,
        )
        # (f) vgfmri4 only (where DDQN has data)
        e_v4 = emd_log1p(
            h_obs[h_obs.cohort == "vgfmri4"]["disc"].values,
            sub[sub.cohort == "vgfmri4"]["disc"].values,
        )
        # (g) Common (game, cohort, level) cells
        cells = set(zip(sub.game, sub.cohort, sub.level))
        h_comm = h_obs[[tuple(x) in cells for x in zip(h_obs.game, h_obs.cohort, h_obs.level)]]["disc"].values
        e_comm = emd_log1p(h_comm, sub["disc"].values)

        agg_rows.append({
            "agent": label,
            "is_lrm": is_llm,
            "EMD_pooled_PC": e_pool,
            "EMD_macro_12gc": np.mean(gc_emds) if gc_emds else np.nan,
            "EMD_macro_7games": np.mean(g_emds) if g_emds else np.nan,
            "EMD_macro_levels": np.mean(l_emds) if l_emds else np.nan,
            "EMD_level0_only": e_l0,
            "EMD_B1_4games": e_b1,
            "EMD_vgfmri4_only": e_v4,
            "EMD_common_cells": e_comm,
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(OUT_DIR / "inv6_aggregations.csv", index=False)
    print(agg_df.round(3).to_string(index=False))

    # Print V4-Pro rank and LRMs < EMPA across aggregations
    lrm_agg = agg_df[agg_df.is_lrm]
    empa_agg = agg_df[agg_df.agent == "EMPA"].iloc[0]
    print("\nSummary across aggregations (LRMs < EMPA / V4-Pro LRM rank / Best LRM):")
    for c in ["EMD_pooled_PC", "EMD_macro_12gc", "EMD_macro_7games", "EMD_macro_levels", "EMD_level0_only", "EMD_B1_4games", "EMD_vgfmri4_only", "EMD_common_cells"]:
        n_lt = int((lrm_agg[c] < empa_agg[c]).sum())
        ranks = lrm_agg[c].rank()
        v4p_r = int(ranks[lrm_agg.agent == "DeepSeek V4-Pro"].values[0])
        best_lrm = lrm_agg.loc[lrm_agg[c].idxmin(), "agent"]
        best_val = lrm_agg[c].min()
        print(f"  {c:20s}: LRMs<EMPA = {n_lt}/8 | V4-Pro rank = {v4p_r}/8 | Best = {best_lrm} ({best_val:.3f}) vs EMPA ({empa_agg[c]:.3f})")

    # ------------------------------------------------------------------
    # 3. Leave-One-Out: Game (7), Participant (32), Run (DDQN/EMPA), Single-obs
    # ------------------------------------------------------------------
    print("\n=== 3. Leave-One-Out Sensitivity ===", flush=True)
    # 3a. Leave-one-game-out (7 games)
    logo_rows = []
    all_games = sorted(obs["game"].unique())
    for drop_g in all_games:
        h_sub = h_obs[h_obs.game != drop_g]["disc"].values
        row = {"dropped_game": drop_g}
        for label, mkey, is_llm in AGENTS:
            sub = sel(obs, mkey, is_llm)
            a_sub = sub[sub.game != drop_g]["disc"].values
            row[label] = emd_log1p(h_sub, a_sub)
        logo_rows.append(row)
    logo_df = pd.DataFrame(logo_rows)
    logo_df.to_csv(OUT_DIR / "inv6_leave_one_game_out.csv", index=False)

    print("Leave-One-Game-Out (7 games) min-max EMD & V4-Pro rank / LRMs<EMPA:")
    for _, r in logo_df.iterrows():
        lrm_vals = {l: r[l] for l, _, is_l in AGENTS if is_l}
        empa_v = r["EMPA"]
        n_lt = sum(v < empa_v for v in lrm_vals.values())
        sorted_lrms = sorted(lrm_vals.items(), key=lambda x: x[1])
        v4p_rank = [k for k, _ in sorted_lrms].index("DeepSeek V4-Pro") + 1
        print(f"  drop {r['dropped_game']:13s}: LRMs<EMPA={n_lt}/8, V4-Pro rank={v4p_rank}/8 ({r['DeepSeek V4-Pro']:.3f}), best={sorted_lrms[0][0]} ({sorted_lrms[0][1]:.3f}), EMPA={empa_v:.3f}")

    # 3b. Leave-one-participant-out (32 human subjects)
    lopo_rows = []
    for drop_s in all_h_subjs:
        h_sub = h_obs[h_obs.instance_id != drop_s]["disc"].values
        row = {"dropped_subject": drop_s}
        for label, mkey, is_llm in AGENTS:
            a_sub = sel(obs, mkey, is_llm)["disc"].values
            row[label] = emd_log1p(h_sub, a_sub)
        lopo_rows.append(row)
    lopo_df = pd.DataFrame(lopo_rows)
    lopo_df.to_csv(OUT_DIR / "inv6_leave_one_participant_out.csv", index=False)
    print("\nLeave-One-Participant-Out (32 humans) EMD ranges [min, max]:")
    for label, _, _ in AGENTS:
        print(f"  {label:20s}: [{lopo_df[label].min():.3f}, {lopo_df[label].max():.3f}]")

    # 3c. Leave-one-run-out for DDQN (88) and EMPA (18), and Leave-one-observation-out influence
    infl_rows = []
    for label, mkey, is_llm in AGENTS:
        sub = sel(obs, mkey, is_llm)
        base = emd_log1p(h_vals, sub["disc"].values)
        vals = sub["disc"].values
        # Leave-one-observation-out
        loo_obs = [emd_log1p(h_vals, np.delete(vals, i)) for i in range(len(vals))]
        max_obs_delta = max(abs(x - base) for x in loo_obs)
        # Leave-one-cluster-out (run/game-cohort)
        if label == "DDQN":
            u_col = sub["instance_id"]
        elif label == "EMPA":
            u_col = sub["game"] + "|" + sub["cohort"] + "|" + sub["instance_id"]
        else:
            u_col = sub["game"] + "|" + sub["cohort"]
        loo_clust = []
        most_infl_u = ""
        most_infl_delta = 0.0
        for u in u_col.unique():
            rem = vals[u_col.values != u]
            e = emd_log1p(h_vals, rem)
            if not np.isnan(e):
                loo_clust.append(e)
                if abs(e - base) > most_infl_delta:
                    most_infl_delta = abs(e - base)
                    most_infl_u = str(u)
        infl_rows.append({
            "agent": label,
            "n_obs": len(vals),
            "EMD_PC": base,
            "LOO_obs_min": min(loo_obs),
            "LOO_obs_max": max(loo_obs),
            "max_1obs_shift": max_obs_delta,
            "LOO_cluster_min": min(loo_clust),
            "LOO_cluster_max": max(loo_clust),
            "max_1cluster_shift": most_infl_delta,
            "most_influential_cluster": most_infl_u,
        })
    infl_df = pd.DataFrame(infl_rows)
    infl_df.to_csv(OUT_DIR / "inv6_influence_loo.csv", index=False)
    print("\nSingle-Observation & Single-Cluster Leave-One-Out Influence:")
    print(infl_df.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Joint Game-Cohort Bootstrap + Multiplicity Correction (PC & Cens1125)
    # ------------------------------------------------------------------
    print("\n=== 4. Joint Game-Cohort Bootstrap & Holm-Bonferroni P-values (B=2000) ===", flush=True)
    # Build full 12-game-cohort slot table for PC and Cens_1125
    surv["gc"] = surv["game"] + "|" + surv["cohort"]
    all_gc = sorted(surv["gc"].unique())  # 12 game-cohorts

    # Pre-index per agent per game-cohort
    gc_obs_pc = {}
    gc_cens_1125 = {}
    for label, mkey, is_llm in [("Human", "Human", False)] + AGENTS:
        s_all = surv[surv.model == "Human"] if label == "Human" else sel(surv, mkey, is_llm)
        gc_obs_pc[label] = {}
        gc_cens_1125[label] = {}
        for gc in all_gc:
            g = s_all[s_all.gc == gc]
            if len(g) == 0:
                continue
            if label in ("Human", "DDQN", "EMPA"):
                # List of arrays, one per subject/run/instance in that game-cohort
                gc_obs_pc[label][gc] = [
                    sub_g.loc[sub_g.pc_observed == 1 if "pc_observed" in sub_g else sub_g.observed == 1, "discovery_steps"].astype(float).values
                    for _, sub_g in g.groupby("instance_id")
                ]
                gc_cens_1125[label][gc] = [
                    np.where(sub_g.observed == 1, np.minimum(sub_g.discovery_steps.astype(float).values, 1125.0), 1125.0)
                    for _, sub_g in g.groupby("instance_id")
                ]
            else:
                gc_obs_pc[label][gc] = [g.loc[g.observed == 1, "discovery_steps"].astype(float).values]
                gc_cens_1125[label][gc] = [
                    np.where(g.observed == 1, np.minimum(g.discovery_steps.astype(float).values, 1125.0), 1125.0)
                ]

    rng2 = np.random.default_rng(999)
    b_pc = {l: np.full(B, np.nan) for l, _, _ in AGENTS}
    b_c1125 = {l: np.full(B, np.nan) for l, _, _ in AGENTS}

    for b in range(B):
        drawn_gcs = rng2.choice(all_gc, size=len(all_gc), replace=True)
        # Draw subjects for Human within each drawn gc (keeping subject correlation across games by drawing 32 subjects first!)
        # Actually: draw 32 human subjects AND 12 game-cohorts jointly -> cross-classified hierarchical!
        # Simpler & exact: draw 12 game-cohorts, and within each agent/cohort draw instances with replacement
        h_p_list, h_c_list = [], []
        for gc in drawn_gcs:
            lst_p = gc_obs_pc["Human"][gc]
            lst_c = gc_cens_1125["Human"][gc]
            idx = rng2.integers(0, len(lst_p), len(lst_p))
            for i in idx:
                if len(lst_p[i]):
                    h_p_list.append(lst_p[i])
                h_c_list.append(lst_c[i])
        hv_p = np.concatenate(h_p_list)
        hv_c = np.concatenate(h_c_list)

        for label, _, _ in AGENTS:
            ap_list, ac_list = [], []
            for gc in drawn_gcs:
                if gc not in gc_obs_pc[label]:
                    continue
                lst_p = gc_obs_pc[label][gc]
                lst_c = gc_cens_1125[label][gc]
                idx = rng2.integers(0, len(lst_p), len(lst_p))
                for i in idx:
                    if len(lst_p[i]):
                        ap_list.append(lst_p[i])
                    ac_list.append(lst_c[i])
            if ap_list:
                av_p = np.concatenate(ap_list)
                if len(av_p) >= 2:
                    b_pc[label][b] = emd_log1p(hv_p, av_p)
            if ac_list:
                av_c = np.concatenate(ac_list)
                if len(av_c) >= 2:
                    b_c1125[label][b] = emd_log1p(hv_c, av_c)

    # Point estimates for PC and Cens_1125
    pt_pc = {r["agent"]: r["EMD_pooled_PC"] for _, r in agg_df.iterrows()}
    h_c1125_all = np.where(surv[surv.model == "Human"].observed == 1, np.minimum(surv[surv.model == "Human"].discovery_steps.astype(float).values, 1125.0), 1125.0)
    pt_c1125 = {}
    for label, mkey, is_llm in AGENTS:
        sa = sel(surv, mkey, is_llm)
        ac = np.where(sa.observed == 1, np.minimum(sa.discovery_steps.astype(float).values, 1125.0), 1125.0)
        pt_c1125[label] = emd_log1p(h_c1125_all, ac)

    # Pairwise comparisons: each LRM vs EMPA, DDQN, EZ under joint bootstrap + Holm-Bonferroni
    comp_rows = []
    for metric_name, pt_map, boot_map in [("EMD_PC", pt_pc, b_pc), ("EMD_cens_1125", pt_c1125, b_c1125)]:
        for ref in ["EMPA", "DDQN", "EfficientZero"]:
            raw_ps = []
            tmp_rows = []
            for label, _, is_lrm in AGENTS:
                if not is_lrm:
                    continue
                d = boot_map[label] - boot_map[ref]
                d = d[~np.isnan(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p_two = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
                raw_ps.append(p_two)
                tmp_rows.append({
                    "metric": metric_name,
                    "llm": label,
                    "reference": ref,
                    "diff_point": pt_map[label] - pt_map[ref],
                    "joint_ci_lo": lo,
                    "joint_ci_hi": hi,
                    "excludes_0": (lo > 0) or (hi < 0),
                    "p_boot_two_sided": p_two,
                })
            adj_ps = holm_bonferroni(raw_ps)
            for tr, ap in zip(tmp_rows, adj_ps):
                tr["p_holm_8tests"] = ap
                tr["sig_holm_05"] = ap < 0.05
                comp_rows.append(tr)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "inv6_pairwise_holm.csv", index=False)
    print("\nJoint Game-Cohort Bootstrap: LRMs vs EMPA (with Holm-Bonferroni across 8 models):")
    print(comp_df[comp_df.reference == "EMPA"].round(4).to_string(index=False))

    # Also test pairwise differences among all 28 LRM pairs on EMD_PC
    lrm_names = [l for l, _, is_l in AGENTS if is_l]
    pair_rows = []
    raw_ps_28 = []
    for i in range(len(lrm_names)):
        for j in range(i + 1, len(lrm_names)):
            a, b_name = lrm_names[i], lrm_names[j]
            d = b_pc[a] - b_pc[b_name]
            d = d[~np.isnan(d)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p2 = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
            raw_ps_28.append(p2)
            pair_rows.append({
                "lrm_a": a, "lrm_b": b_name, "diff_pt": pt_pc[a] - pt_pc[b_name],
                "ci_lo": lo, "ci_hi": hi, "excludes_0": (lo > 0) or (hi < 0), "p_two": p2,
            })
    adj_28 = holm_bonferroni(raw_ps_28)
    for pr, ap in zip(pair_rows, adj_28):
        pr["p_holm_28"] = ap
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT_DIR / "inv6_lrm_pairwise_28.csv", index=False)
    print(f"\nAmong 28 LRM-vs-LRM pairs on EMD_PC: unadjusted CI excludes 0 = {int(pair_df.excludes_0.sum())}/28; Holm-Bonferroni p<0.05 = {int((pair_df.p_holm_28 < 0.05).sum())}/28")


if __name__ == "__main__":
    main()
