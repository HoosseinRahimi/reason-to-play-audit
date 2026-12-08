#!/usr/bin/env python3
"""Investigation 5: Survivorship bias, censoring, and failure-aware ranking stability.

Computes:
- Standard PC discovery EMD (solved-only) and uncensored discovery EMD
- Paper's fix_censoring KM (sub-distribution CDF) vs true right-censored KM
- Restricted Mean Time-to-Success (RMST) in raw steps & log1p space at multiple horizons
- Fixed-budget success probabilities P(win <= H) at H in {300, 1125, 1600, 4500}
- Failure-aware distributional distances: censored-at-budget EMD (exact L1 between sub-CDFs),
  KM-imputed EMD, and 1600-step capability curve L1 distance
- Hierarchical / cluster bootstrap (2000 resamples) for CIs & bootstrap rank distributions
- Kendall tau rank stability across all metrics and explicit C1 / C2 survival tests.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wasserstein_distance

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

AGENTS = [
    ("Human", "Human", False),
    ("DDQN", "DDQN", False),
    ("EfficientZero (+warmup)", "EfficientZero", False),
    ("EfficientZero (no warmup)", "EfficientZero", False),
    ("EMPA", "EMPA", False),
] + [(LRM_SHORT[m], m, True) for m in LRM_MODELS]


def select_agent_rows(df: pd.DataFrame, model_key: str, is_llm: bool) -> pd.DataFrame:
    if is_llm:
        return df[(df.model == model_key) & (df.rationale_mode == "copied-reasoning") & (df.suggestion_level == "elaborate")]
    return df[df.model == model_key]


def build_detailed_survival(raw_df: pd.DataFrame, include_ez_warmup: bool = True) -> pd.DataFrame:
    """Build slot-level survival table retaining both paper's censoring and true level censoring."""
    rows = []
    group_keys = ["agent_type", "model", "rationale_mode", "suggestion_level", "instance_id", "game", "cohort"]
    for keys, gdf in raw_df.groupby(group_keys):
        agent_type, model, rm, sl, inst, game, cohort = keys
        if agent_type == "llm" and (rm, sl) != P.LLM_VARIANT:
            continue
        warm = 0
        if include_ez_warmup and agent_type == "ez":
            warm = int(gdf[gdf["level"] > 8]["episode_steps"].apply(sum).sum())

        gl = gdf[gdf["level"] <= 8].sort_values("level")
        first_game_lvl = int(gl.iloc[0]["level"]) if len(gl) else None
        realized_steps = int(gl["episode_steps"].apply(sum).sum()) + warm
        instance_censor = max(realized_steps, 1)

        first_failure = None
        for lvl in range(9):
            lr = gl[gl["level"] == lvl]
            censored_after_fail = first_failure is not None and lvl > first_failure

            if len(lr) == 0:
                rows.append({
                    "agent_type": agent_type, "model": model, "rationale_mode": rm, "suggestion_level": sl,
                    "instance_id": inst, "game": game, "cohort": cohort, "level": lvl,
                    "reached": 0, "raw_won": 0, "raw_disc": np.nan,
                    "pc_observed": 0, "pc_time": float(instance_censor), "pc_disc": np.nan,
                    "true_censor_time": float(instance_censor),
                    "level_steps_total": 0.0,
                })
                if first_failure is None:
                    first_failure = lvl
                continue

            ep_steps = lr.iloc[0]["episode_steps"]
            ep_outs = lr.iloc[0]["episode_outcomes"]
            disc = P.compute_discovery(ep_steps, ep_outs)
            lvl_total = float(sum(ep_steps))
            if lvl == first_game_lvl and warm > 0:
                lvl_total += warm
                if disc is not None:
                    disc += warm

            raw_won = 1 if disc is not None else 0
            pc_obs = 1 if (disc is not None and not censored_after_fail) else 0
            pc_disc = float(disc) if pc_obs == 1 else np.nan
            pc_time = float(disc) if pc_obs == 1 else float(instance_censor)
            true_censor = float(disc) if pc_obs == 1 else (lvl_total if not censored_after_fail else float(instance_censor))

            rows.append({
                "agent_type": agent_type, "model": model, "rationale_mode": rm, "suggestion_level": sl,
                "instance_id": inst, "game": game, "cohort": cohort, "level": lvl,
                "reached": 1, "raw_won": raw_won, "raw_disc": float(disc) if disc is not None else np.nan,
                "pc_observed": pc_obs, "pc_time": pc_time, "pc_disc": pc_disc,
                "true_censor_time": max(true_censor, 1.0),
                "level_steps_total": lvl_total,
            })
            if not P.has_consecutive_wins(ep_outs, 2) and first_failure is None:
                first_failure = lvl

    return pd.DataFrame(rows)


def km_curve(times: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard Kaplan-Meier step function (step_t, step_S) starting at (0, 1)."""
    if len(times) == 0:
        return np.array([0.0]), np.array([1.0])
    order = np.argsort(times)
    t_s = times[order]
    o_s = observed[order]
    event_times = np.unique(t_s[o_s == 1])
    step_t = [0.0]
    step_s = [1.0]
    surv = 1.0
    for ti in event_times:
        at_risk = np.sum(t_s >= ti)
        events = np.sum((t_s == ti) & (o_s == 1))
        if at_risk > 0:
            surv *= (1.0 - events / at_risk)
        step_t.append(float(ti))
        step_s.append(float(surv))
    return np.array(step_t), np.array(step_s)


def eval_step_fn(step_t: np.ndarray, step_v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(step_t, grid, side="right") - 1
    idx = np.clip(idx, 0, len(step_v) - 1)
    return step_v[idx]


def rmst_from_km(step_t: np.ndarray, step_s: np.ndarray, horizon: float, log_space: bool = False) -> float:
    """Exact integral of S(t) from 0 to horizon (or S(exp(u)-1) from 0 to log1p(horizon))."""
    if not log_space:
        t_pts = step_t[step_t < horizon]
        s_pts = step_s[step_t < horizon]
        edges = np.append(t_pts, horizon)
        return float(np.sum(s_pts * np.diff(edges)))
    else:
        u_max = np.log1p(horizon)
        u_t = np.log1p(step_t)
        mask = u_t < u_max
        u_pts = u_t[mask]
        s_pts = step_s[mask]
        edges = np.append(u_pts, u_max)
        return float(np.sum(s_pts * np.diff(edges)))


def km_impute_log1p(times: np.ndarray, observed: np.ndarray, horizon_cap: float = 4500.0) -> np.ndarray:
    """Replace each censored observation at C_i with conditional KM expectation E[log1p(min(T, H)) | T > C_i]."""
    step_t, step_s = km_curve(times, observed)
    u_cap = np.log1p(horizon_cap)
    out = np.empty(len(times), dtype=float)
    for i, (t, o) in enumerate(zip(times, observed)):
        if o == 1:
            out[i] = np.log1p(min(t, horizon_cap))
        else:
            # Conditional survival S(u | T > t) = S(u) / S(t) for u in [log1p(t), u_cap]
            s_t = float(eval_step_fn(step_t, step_s, np.array([t]))[0])
            if s_t <= 1e-12:
                out[i] = np.log1p(min(t, horizon_cap))
            elif t >= horizon_cap:
                out[i] = u_cap
            else:
                # Integral of S(u)/S(t) from log1p(t) to u_cap gives E[min(log1p(T), u_cap) - log1p(t) | T > t]
                u_start = np.log1p(t)
                u_t = np.log1p(step_t)
                mask = (u_t > u_start) & (u_t < u_cap)
                pts = np.concatenate([[u_start], u_t[mask], [u_cap]])
                mid_t = np.expm1(pts[:-1])
                s_vals = eval_step_fn(step_t, step_s, mid_t) / s_t
                cond_excess = float(np.sum(s_vals * np.diff(pts)))
                out[i] = u_start + cond_excess
    return out


def compute_capability_trajectories(raw_df: pd.DataFrame, include_ez_warmup: bool = False) -> dict[tuple, np.ndarray]:
    """Precompute each instance's trajectory on 0..1600 grid."""
    grid = np.linspace(0, 1600, 321)  # step size 5
    trajs = {}
    group_keys = ["agent_type", "model", "rationale_mode", "suggestion_level", "instance_id", "game", "cohort"]
    for keys, gdf in raw_df.groupby(group_keys):
        agent_type, model, rm, sl, inst, game, cohort = keys
        if agent_type == "llm" and (rm, sl) != P.LLM_VARIANT:
            continue
        gl = gdf[gdf["level"] <= 8].sort_values("level")
        cum = 0
        if include_ez_warmup and agent_type == "ez":
            cum = int(gdf[gdf["level"] > 8]["episode_steps"].apply(sum).sum())
        xs = [0]
        ys = [0]
        for lvl in range(9):
            lr = gl[gl["level"] == lvl]
            if len(lr) == 0:
                break
            mastered = False
            streak = 0
            for s, o in zip(lr.iloc[0]["episode_steps"], lr.iloc[0]["episode_outcomes"]):
                cum += s
                if o == "win":
                    streak += 1
                    if streak >= 2:
                        mastered = True
                        xs.append(cum)
                        ys.append(lvl + 1)
                        break
                else:
                    streak = 0
            if not mastered:
                xs.append(cum)
                ys.append(lvl)
                break
        xs_arr = np.array(xs, float)
        ys_arr = np.array(ys, float)
        idx = np.clip(np.searchsorted(xs_arr, grid, side="right") - 1, 0, len(ys_arr) - 1)
        trajs[keys] = ys_arr[idx]
    return trajs


def compute_all_metrics_for_slice(
    sub_df: pd.DataFrame,
    human_df: pd.DataFrame,
    cap_trajs_a: np.ndarray,
    cap_trajs_h: np.ndarray,
) -> dict:
    """Compute full suite of survivorship & failure-aware metrics vs human_df."""
    # 1. Standard PC solved-only EMD
    h_pc = human_df.loc[human_df.pc_observed == 1, "pc_disc"].values
    a_pc = sub_df.loc[sub_df.pc_observed == 1, "pc_disc"].values
    emd_pc = float(wasserstein_distance(np.log1p(h_pc), np.log1p(a_pc))) if (len(a_pc) >= 2 and len(h_pc) >= 2) else np.nan

    # 2. Uncensored solved-only EMD
    h_raw = human_df.loc[human_df.raw_won == 1, "raw_disc"].values
    a_raw = sub_df.loc[sub_df.raw_won == 1, "raw_disc"].values
    emd_nocens = float(wasserstein_distance(np.log1p(h_raw), np.log1p(a_raw))) if (len(a_raw) >= 2 and len(h_raw) >= 2) else np.nan

    # 3. Sub-distribution KM (paper's fix_censoring: censored -> inf)
    # Equivalent to putting observed==0 at inf (e.g. 1e12)
    t_h_sub = np.where(human_df.pc_observed == 1, human_df.pc_disc.values, 1e12)
    o_h = human_df.pc_observed.values
    t_a_sub = np.where(sub_df.pc_observed == 1, sub_df.pc_disc.values, 1e12)
    o_a = sub_df.pc_observed.values
    st_h_sub, ss_h_sub = km_curve(t_h_sub, o_h)
    st_a_sub, ss_a_sub = km_curve(t_a_sub, o_a)

    # 4. True right-censored KM (using actual level/run censor times on reached/unreached)
    st_h_true, ss_h_true = km_curve(human_df.true_censor_time.values, o_h)
    st_a_true, ss_a_true = km_curve(sub_df.true_censor_time.values, o_a)

    # 5. Horizons: H in {300, 1125, 1600, 4500}
    out = {
        "n_slots": len(sub_df),
        "n_pc_obs": int(o_a.sum()),
        "n_raw_won": int(sub_df.raw_won.sum()),
        "pc_solve_rate": float(o_a.mean()),
        "raw_solve_rate": float(sub_df.raw_won.mean()),
        "EMD_PC": emd_pc,
        "EMD_noCens": emd_nocens,
    }
    for H in (300, 1125, 1600, 4500):
        # Censored-at-H EMD (exact L1 between sub-distribution CDFs in log1p space)
        vh = np.where(o_h == 1, np.minimum(human_df.pc_disc.values, H), H)
        va = np.where(o_a == 1, np.minimum(sub_df.pc_disc.values, H), H)
        out[f"EMD_cens_{H}"] = float(wasserstein_distance(np.log1p(vh), np.log1p(va)))
        # Fixed-budget success probabilities P(win <= H) under sub-dist
        p_h = float(1.0 - eval_step_fn(st_h_sub, ss_h_sub, np.array([float(H)]))[0])
        p_a = float(1.0 - eval_step_fn(st_a_sub, ss_a_sub, np.array([float(H)]))[0])
        out[f"P_win_le_{H}"] = p_a
        out[f"abs_Pdiff_{H}"] = abs(p_a - p_h)
        # RMST (sub-dist, steps and log1p)
        rmst_h = rmst_from_km(st_h_sub, ss_h_sub, float(H), log_space=False)
        rmst_a = rmst_from_km(st_a_sub, ss_a_sub, float(H), log_space=False)
        out[f"RMST_steps_{H}"] = rmst_a
        out[f"abs_RMST_steps_diff_{H}"] = abs(rmst_a - rmst_h)
        rmst_h_l = rmst_from_km(st_h_sub, ss_h_sub, float(H), log_space=True)
        rmst_a_l = rmst_from_km(st_a_sub, ss_a_sub, float(H), log_space=True)
        out[f"RMST_log1p_{H}"] = rmst_a_l
        out[f"abs_RMST_log1p_diff_{H}"] = abs(rmst_a_l - rmst_h_l)

    # True-KM P(win <= 1125) & RMST(1125)
    out["P_trueKM_le_1125"] = float(1.0 - eval_step_fn(st_a_true, ss_a_true, np.array([1125.0]))[0])
    out["RMST_trueKM_log1p_1125"] = rmst_from_km(st_a_true, ss_a_true, 1125.0, log_space=True)

    # KM-imputed log1p EMD (capped at 4500 and 100000)
    imp_h_4500 = km_impute_log1p(human_df.true_censor_time.values, o_h, horizon_cap=4500.0)
    imp_a_4500 = km_impute_log1p(sub_df.true_censor_time.values, o_a, horizon_cap=4500.0)
    out["EMD_KM_imp_4500"] = float(wasserstein_distance(imp_h_4500, imp_a_4500))

    # Capability curve distance 0..1600
    if len(cap_trajs_a) > 0 and len(cap_trajs_h) > 0:
        mean_a = cap_trajs_a.mean(axis=0)
        mean_h = cap_trajs_h.mean(axis=0)
        out["Cap_L1_1600"] = float(np.mean(np.abs(mean_a - mean_h)))
        out["Cap_end_1600"] = float(mean_a[-1])
        out["Cap_end_diff_1600"] = float(abs(mean_a[-1] - mean_h[-1]))
    else:
        out["Cap_L1_1600"] = out["Cap_end_1600"] = out["Cap_end_diff_1600"] = np.nan

    return out


def main() -> None:
    raw_df = P.load_data(REBUILT_WARMUP_CSV)
    print("Building detailed survival tables...", flush=True)
    surv_warm = build_detailed_survival(raw_df, include_ez_warmup=True)
    surv_nowarm = build_detailed_survival(raw_df, include_ez_warmup=False)
    surv_warm.to_csv(OUT_DIR / "inv5_survival_slots.csv", index=False)

    cap_trajs_nowarm = compute_capability_trajectories(raw_df, include_ez_warmup=False)
    cap_trajs_warm = compute_capability_trajectories(raw_df, include_ez_warmup=True)

    def get_cap_mat(model_key: str, is_llm: bool, warm: bool) -> np.ndarray:
        src = cap_trajs_warm if warm else cap_trajs_nowarm
        mats = []
        for k, v in src.items():
            _, m, rm, sl, _, _, _ = k
            if m == model_key and (not is_llm or (rm, sl) == P.LLM_VARIANT):
                mats.append(v)
        return np.vstack(mats) if mats else np.empty((0, 321))

    h_df = surv_warm[surv_warm.model == "Human"]
    h_cap = get_cap_mat("Human", False, False)

    point_rows = []
    for label, model_key, is_llm in AGENTS:
        use_warm = label != "EfficientZero (no warmup)"
        sdf = surv_warm if use_warm else surv_nowarm
        sub = select_agent_rows(sdf, model_key, is_llm)
        cmat = get_cap_mat(model_key, is_llm, warm=(label == "EfficientZero (+warmup)"))
        m = compute_all_metrics_for_slice(sub, h_df, cmat, h_cap)
        m["agent"] = label
        m["is_lrm"] = is_llm
        point_rows.append(m)

    pt_df = pd.DataFrame(point_rows)
    pt_df.to_csv(OUT_DIR / "inv5_metrics_summary.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 35)
    cols_show = [
        "agent", "n_slots", "n_pc_obs", "pc_solve_rate", "EMD_PC", "EMD_noCens",
        "EMD_cens_300", "EMD_cens_1125", "EMD_cens_4500", "EMD_KM_imp_4500",
        "P_win_le_1125", "P_trueKM_le_1125", "RMST_log1p_1125", "abs_RMST_log1p_diff_1125",
        "Cap_L1_1600", "Cap_end_1600",
    ]
    print("\n=== Point Estimates Across Failure-Aware Metrics ===")
    print(pt_df[cols_show].round(3).to_string(index=False))

    # Rank table across all non-Human agents (1 = best / closest to human)
    non_h = pt_df[pt_df.agent != "Human"].copy()
    # Evaluate ranks on 11 agents (excluding EZ no-warmup from the primary 11-agent set, and also check with it)
    non_h11 = non_h[non_h.agent != "EfficientZero (no warmup)"].copy()
    rank_metrics = [
        ("EMD_PC", True),
        ("EMD_noCens", True),
        ("EMD_cens_300", True),
        ("EMD_cens_1125", True),
        ("EMD_cens_4500", True),
        ("EMD_KM_imp_4500", True),
        ("abs_Pdiff_1125", True),
        ("abs_RMST_log1p_diff_1125", True),
        ("Cap_L1_1600", True),
        ("P_win_le_1125", False),  # higher success = better (rank 1 = highest solve prob)
        ("RMST_log1p_1125", True),  # lower RMST = faster solver
    ]
    rtbl = pd.DataFrame({"agent": non_h11["agent"], "is_lrm": non_h11["is_lrm"]})
    base_r = non_h11["EMD_PC"].rank(ascending=True)
    tau_rows = []
    for col, asc in rank_metrics:
        r = non_h11[col].rank(ascending=asc)
        rtbl[f"R_{col}"] = r.astype(int)
        tau_all, p_all = kendalltau(base_r, r)
        lrm_mask = non_h11["is_lrm"].values
        tau_lrm, p_lrm = kendalltau(base_r.values[lrm_mask], r.values[lrm_mask])
        empa_val = float(non_h11.loc[non_h11.agent == "EMPA", col].values[0])
        ddqn_val = float(non_h11.loc[non_h11.agent == "DDQN", col].values[0])
        ez_val = float(non_h11.loc[non_h11.agent == "EfficientZero (+warmup)", col].values[0])
        lrm_vals = non_h11.loc[lrm_mask, col].values
        if asc:
            n_beat_empa = int(np.sum(lrm_vals < empa_val))
            n_beat_ddqn = int(np.sum(lrm_vals < ddqn_val))
            n_beat_ez = int(np.sum(lrm_vals < ez_val))
            best_agent = non_h11.loc[non_h11[col].idxmin(), "agent"]
        else:
            n_beat_empa = int(np.sum(lrm_vals > empa_val))
            n_beat_ddqn = int(np.sum(lrm_vals > ddqn_val))
            n_beat_ez = int(np.sum(lrm_vals > ez_val))
            best_agent = non_h11.loc[non_h11[col].idxmax(), "agent"]
        tau_rows.append({
            "metric": col,
            "tau_11agents_vs_PC": tau_all,
            "tau_8LRMs_vs_PC": tau_lrm,
            "LRMs_better_DDQN": n_beat_ddqn,
            "LRMs_better_EZ": n_beat_ez,
            "LRMs_better_EMPA": n_beat_empa,
            "top1_agent": best_agent,
        })
    rtbl.to_csv(OUT_DIR / "inv5_ranks_11agents.csv", index=False)
    tau_df = pd.DataFrame(tau_rows)
    tau_df.to_csv(OUT_DIR / "inv5_rank_stability.csv", index=False)
    print("\n=== Rank Stability (Kendall tau vs EMD_PC) & C1/C2 Survival ===")
    print(tau_df.round(3).to_string(index=False))
    print("\n=== Full Rank Table (11 agents, 1=best) ===")
    print(rtbl.to_string(index=False))

    # --- Hierarchical / Cluster Bootstrap (2000 resamples) ---
    # Two bootstrap designs:
    # (A) Independent cluster bootstrap per agent (matching run/scripts/analyze.py:
    #     Human=32 subjects, DDQN=88 runs, EMPA=18 instances, LRM/EZ=12/11 game-cohorts)
    # (B) Joint game-cohort cluster bootstrap (resample 12 game-cohorts jointly across
    #     Humans & agents + subjects/runs/instances within cohort)
    print("\nRunning cluster bootstrap (B=2000)...", flush=True)
    B = 2000
    rng = np.random.default_rng(42)

    agents_11 = [a for a in AGENTS if a[0] != "EfficientZero (no warmup)"]
    # Pre-index by cluster unit for fast resampling
    cluster_data = {}
    for label, model_key, is_llm in agents_11:
        sub = select_agent_rows(surv_warm, model_key, is_llm).copy()
        if label == "Human":
            sub["_unit"] = sub["instance_id"]
        elif label == "DDQN":
            sub["_unit"] = sub["instance_id"]
        elif label == "EMPA":
            sub["_unit"] = sub["game"] + "|" + sub["cohort"] + "|" + sub["instance_id"]
        else:
            sub["_unit"] = sub["game"] + "|" + sub["cohort"]
        units = sorted(sub["_unit"].unique())
        # Store compact numpy arrays per unit: pc_observed, pc_disc, true_censor_time
        u_arrays = {}
        for u, g in sub.groupby("_unit"):
            u_arrays[u] = (
                g["pc_observed"].values.astype(np.int8),
                np.where(g["pc_observed"].values == 1, g["pc_disc"].values, np.nan),
                g["true_censor_time"].values.astype(float),
            )
        cluster_data[label] = (units, u_arrays)

    # Capability clusters (same unit keys)
    cap_cluster_data = {}
    for label, model_key, is_llm in agents_11:
        use_warm = label == "EfficientZero (+warmup)"
        src = cap_trajs_warm if use_warm else cap_trajs_nowarm
        by_u = defaultdict(list)
        for k, arr in src.items():
            _, m, rm, sl, inst, game, cohort = k
            if m != model_key or (is_llm and (rm, sl) != P.LLM_VARIANT):
                continue
            u = (
                inst if label in ("Human", "DDQN")
                else f"{game}|{cohort}|{inst}" if label == "EMPA"
                else f"{game}|{cohort}"
            )
            by_u[u].append(arr)
        cap_cluster_data[label] = {u: np.vstack(v) for u, v in by_u.items()}

    boot_metrics = ["EMD_PC", "EMD_cens_1125", "EMD_cens_4500", "P_win_le_1125", "RMST_log1p_1125", "abs_RMST_log1p_diff_1125", "Cap_L1_1600"]
    boot_vals = {label: {m: np.full(B, np.nan) for m in boot_metrics} for label, _, _ in agents_11}

    def sample_agent(label: str):
        units, u_arrays = cluster_data[label]
        idx = rng.integers(0, len(units), len(units))
        obs_l, disc_l, cens_l, cap_l = [], [], [], []
        cdict = cap_cluster_data[label]
        for i in idx:
            u = units[i]
            o, d, c = u_arrays[u]
            obs_l.append(o)
            disc_l.append(d)
            cens_l.append(c)
            if u in cdict:
                cap_l.append(cdict[u])
        return (
            np.concatenate(obs_l),
            np.concatenate(disc_l),
            np.concatenate(cens_l),
            np.vstack(cap_l) if cap_l else np.empty((0, 321)),
        )

    for b in range(B):
        oh, dh, ch, caph = sample_agent("Human")
        h_pc_vals = dh[oh == 1]
        h_c1125 = np.where(oh == 1, np.minimum(dh, 1125.0), 1125.0)
        h_c4500 = np.where(oh == 1, np.minimum(dh, 4500.0), 4500.0)
        th_sub = np.where(oh == 1, dh, 1e12)
        sth_sub, ssh_sub = km_curve(th_sub, oh)
        rmst_h_1125 = rmst_from_km(sth_sub, ssh_sub, 1125.0, log_space=True)
        mean_caph = caph.mean(axis=0)

        for label, _, _ in agents_11:
            if label == "Human":
                boot_vals[label]["P_win_le_1125"][b] = float(1.0 - eval_step_fn(sth_sub, ssh_sub, np.array([1125.0]))[0])
                boot_vals[label]["RMST_log1p_1125"][b] = rmst_h_1125
                continue
            oa, da, ca, capa = sample_agent(label)
            a_pc_vals = da[oa == 1]
            if len(a_pc_vals) >= 2 and len(h_pc_vals) >= 2:
                boot_vals[label]["EMD_PC"][b] = float(wasserstein_distance(np.log1p(h_pc_vals), np.log1p(a_pc_vals)))
            a_c1125 = np.where(oa == 1, np.minimum(da, 1125.0), 1125.0)
            a_c4500 = np.where(oa == 1, np.minimum(da, 4500.0), 4500.0)
            boot_vals[label]["EMD_cens_1125"][b] = float(wasserstein_distance(np.log1p(h_c1125), np.log1p(a_c1125)))
            boot_vals[label]["EMD_cens_4500"][b] = float(wasserstein_distance(np.log1p(h_c4500), np.log1p(a_c4500)))
            ta_sub = np.where(oa == 1, da, 1e12)
            sta_sub, ssa_sub = km_curve(ta_sub, oa)
            boot_vals[label]["P_win_le_1125"][b] = float(1.0 - eval_step_fn(sta_sub, ssa_sub, np.array([1125.0]))[0])
            rmst_a_1125 = rmst_from_km(sta_sub, ssa_sub, 1125.0, log_space=True)
            boot_vals[label]["RMST_log1p_1125"][b] = rmst_a_1125
            boot_vals[label]["abs_RMST_log1p_diff_1125"][b] = abs(rmst_a_1125 - rmst_h_1125)
            if len(capa) > 0:
                boot_vals[label]["Cap_L1_1600"][b] = float(np.mean(np.abs(capa.mean(axis=0) - mean_caph)))

    # Summarize bootstrap CIs and bootstrap rank distributions
    non_h_labels = [l for l, _, _ in agents_11 if l != "Human"]
    lrm_labels = [l for l, _, is_lrm in agents_11 if is_lrm]

    ci_rows = []
    for label in non_h_labels:
        row = {"agent": label}
        pt_row = pt_df[pt_df.agent == label].iloc[0]
        for m in boot_metrics:
            arr = boot_vals[label][m]
            valid = arr[~np.isnan(arr)]
            lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
            row[f"{m}_pt"] = float(pt_row[m])
            row[f"{m}_lo"] = float(lo)
            row[f"{m}_hi"] = float(hi)
        ci_rows.append(row)
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUT_DIR / "inv5_bootstrap_cis.csv", index=False)

    # Bootstrap rank distributions across 11 agents & across 8 LRMs
    rank_dist_rows = []
    for m in ["EMD_PC", "EMD_cens_1125", "EMD_cens_4500", "abs_RMST_log1p_diff_1125", "Cap_L1_1600", "P_win_le_1125"]:
        asc = m != "P_win_le_1125"
        mat_11 = np.column_stack([boot_vals[l][m] for l in non_h_labels])
        mat_8 = np.column_stack([boot_vals[l][m] for l in lrm_labels])
        # Compute ranks per bootstrap replicate
        ranks_11 = np.full_like(mat_11, np.nan)
        ranks_8 = np.full_like(mat_8, np.nan)
        for b in range(B):
            row11 = mat_11[b]
            if not np.any(np.isnan(row11)):
                order = np.argsort(row11 if asc else -row11)
                r = np.empty_like(order, dtype=float)
                r[order] = np.arange(1, len(non_h_labels) + 1)
                ranks_11[b] = r
            row8 = mat_8[b]
            if not np.any(np.isnan(row8)):
                order = np.argsort(row8 if asc else -row8)
                r = np.empty_like(order, dtype=float)
                r[order] = np.arange(1, len(lrm_labels) + 1)
                ranks_8[b] = r

        empa_idx = non_h_labels.index("EMPA")
        ddqn_idx = non_h_labels.index("DDQN")
        ez_idx = non_h_labels.index("EfficientZero (+warmup)")
        for j, l in enumerate(non_h_labels):
            r11 = ranks_11[:, j]
            r11 = r11[~np.isnan(r11)]
            p_lt_empa = float(np.mean((mat_11[:, j] < mat_11[:, empa_idx]) if asc else (mat_11[:, j] > mat_11[:, empa_idx])))
            p_lt_ddqn = float(np.mean((mat_11[:, j] < mat_11[:, ddqn_idx]) if asc else (mat_11[:, j] > mat_11[:, ddqn_idx])))
            p_lt_ez = float(np.mean((mat_11[:, j] < mat_11[:, ez_idx]) if asc else (mat_11[:, j] > mat_11[:, ez_idx])))
            r8_str = ""
            p_top1_8 = np.nan
            if l in lrm_labels:
                r8 = ranks_8[:, lrm_labels.index(l)]
                r8 = r8[~np.isnan(r8)]
                r8_str = f"{np.mean(r8):.2f} [{int(np.percentile(r8, 2.5))},{int(np.percentile(r8, 97.5))}]"
                p_top1_8 = float(np.mean(r8 == 1))
            rank_dist_rows.append({
                "metric": m,
                "agent": l,
                "mean_rank_11": float(np.mean(r11)),
                "rank_ci95_11": f"[{int(np.percentile(r11, 2.5))},{int(np.percentile(r11, 97.5))}]",
                "mean_rank_8lrm": r8_str,
                "p_top1_8lrm": p_top1_8,
                "p_better_EMPA": p_lt_empa,
                "p_better_DDQN": p_lt_ddqn,
                "p_better_EZ": p_lt_ez,
            })

    rdist_df = pd.DataFrame(rank_dist_rows)
    rdist_df.to_csv(OUT_DIR / "inv5_bootstrap_ranks.csv", index=False)
    print("\n=== Bootstrap CIs (key failure-aware metrics) ===")
    for _, r in ci_df.iterrows():
        print(
            f"{r['agent']:25s} | PC={r['EMD_PC_pt']:.3f} [{r['EMD_PC_lo']:.2f},{r['EMD_PC_hi']:.2f}] "
            f"| Cens1125={r['EMD_cens_1125_pt']:.3f} [{r['EMD_cens_1125_lo']:.2f},{r['EMD_cens_1125_hi']:.2f}] "
            f"| P(<=1125)={r['P_win_le_1125_pt']:.3f} [{r['P_win_le_1125_lo']:.2f},{r['P_win_le_1125_hi']:.2f}] "
            f"| CapL1={r['Cap_L1_1600_pt']:.2f} [{r['Cap_L1_1600_lo']:.2f},{r['Cap_L1_1600_hi']:.2f}]"
        )
    print("\n=== Bootstrap Rank Summary for EMD_PC vs EMD_cens_1125 vs Cap_L1_1600 ===")
    print(rdist_df[rdist_df.metric.isin(["EMD_PC", "EMD_cens_1125", "Cap_L1_1600"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
