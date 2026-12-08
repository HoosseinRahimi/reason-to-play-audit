#!/usr/bin/env python3
"""Quantify behavioral & token/cost metrics across rationale_mode conditions.

Outputs audit/ablation-claims/ablation_metrics.csv
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

SPACE_ROOT = Path(__file__).resolve().parents[2]
if (SPACE_ROOT / "upstream").is_dir():
    sys.path.insert(0, str(SPACE_ROOT / "upstream"))
from analysis.behavioral.plots import compute_execution, derive_survival, load_data

DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", SPACE_ROOT / "out"))
OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    rebuilt_df = load_data(REBUILT_DIR / "episodes_rebuilt.csv")
    released_df = load_data(DATA_DIR / "results/behavioral/retained-episode-table.csv")
    runs_df = pd.read_csv(OUT_DIR / "lrm_runs_summary.csv")

    # Human reference (rebuilt, blocked curriculum, levels <= 8)
    human_raw = rebuilt_df[rebuilt_df["agent_type"] == "human"].copy()
    human_surv = derive_survival(human_raw, censor_after_failure=True, consecutive_wins_required=2)
    human_disc = human_surv.loc[human_surv["observed"] == 1, "discovery_steps"].to_numpy(dtype=float)

    # Human execution
    human_exec = []
    for _, row in human_raw[human_raw["level"] <= 8].iterrows():
        human_exec.extend(compute_execution(row["episode_steps"], row["episode_outcomes"]))
    human_exec_arr = np.array(human_exec, dtype=float)

    lrm_rebuilt = rebuilt_df[rebuilt_df["agent_type"] == "llm"].copy()
    lrm_surv = derive_survival(lrm_rebuilt, censor_after_failure=True, consecutive_wins_required=2)

    rows = []
    for (mode, sugg, model), g_surv in lrm_surv.groupby(["rationale_mode", "suggestion_level", "model"]):
        if sugg != "elaborate":
            continue
        disc = g_surv.loc[g_surv["observed"] == 1, "discovery_steps"].to_numpy(dtype=float)
        disc_emd = float(wasserstein_distance(np.log1p(human_disc), np.log1p(disc))) if len(disc) else np.nan

        g_raw = lrm_rebuilt[
            (lrm_rebuilt["rationale_mode"] == mode)
            & (lrm_rebuilt["suggestion_level"] == sugg)
            & (lrm_rebuilt["model"] == model)
            & (lrm_rebuilt["level"] <= 8)
        ]
        uncens_solved = int(g_raw["episode_outcomes"].apply(lambda outs: "win" in outs).sum())
        reached_lvls = len(g_raw)
        cens_solved = int(g_surv["observed"].sum())
        avail_lvls = len(g_surv)

        ex = []
        for _, r in g_raw.iterrows():
            ex.extend(compute_execution(r["episode_steps"], r["episode_outcomes"]))
        ex_arr = np.array(ex, dtype=float)
        exec_emd = float(wasserstein_distance(np.log1p(human_exec_arr), np.log1p(ex_arr))) if len(ex_arr) else np.nan

        # Per-run solve fraction variance across 12 game-cohorts (for power calculation)
        per_run_solved = g_surv.groupby(["game", "cohort"])["observed"].sum() / 9.0
        solve_sd_across_games = float(per_run_solved.std(ddof=1))

        # Per-run token/cost stats from lrm_runs_summary
        rsub = runs_df[
            (runs_df["rationale_mode"] == mode)
            & (runs_df["suggestion_level"] == sugg)
            & (runs_df["model"] == model)
        ]
        tot_dec = int(rsub["n_decisions"].sum())
        tot_in = int(rsub["sum_step_input_tokens"].sum())
        tot_out = int(rsub["sum_step_output_tokens"].sum())
        tot_reas = int(rsub["sum_step_reasoning_tokens"].sum())
        tot_cost = float(rsub["sum_step_cost"].sum())

        rows.append(
            {
                "rationale_mode": mode,
                "model": model,
                "n_runs": len(rsub),
                "avail_lvls": avail_lvls,
                "reached_lvls": reached_lvls,
                "uncens_solved": uncens_solved,
                "cens_solved": cens_solved,
                "solve_pct_avail": 100.0 * uncens_solved / avail_lvls,
                "solve_pct_cens_avail": 100.0 * cens_solved / avail_lvls,
                "solve_pct_reached": 100.0 * uncens_solved / reached_lvls if reached_lvls else np.nan,
                "solve_sd_across_games": solve_sd_across_games,
                "n_disc": len(disc),
                "disc_median": float(np.median(disc)) if len(disc) else np.nan,
                "disc_emd_log1p": disc_emd,
                "n_exec": len(ex_arr),
                "exec_median": float(np.median(ex_arr)) if len(ex_arr) else np.nan,
                "exec_emd_log1p": exec_emd,
                "mean_interactions": float(rsub["interactions_discovered"].mean()),
                "sd_interactions": float(rsub["interactions_discovered"].std(ddof=1)),
                "tot_decisions": tot_dec,
                "mean_decisions": float(rsub["n_decisions"].mean()),
                "sd_decisions": float(rsub["n_decisions"].std(ddof=1)),
                "tot_input_tok": tot_in,
                "tot_output_tok": tot_out,
                "tot_reasoning_tok": tot_reas,
                "mean_in_tok_per_step": tot_in / tot_dec if tot_dec else np.nan,
                "mean_out_tok_per_step": tot_out / tot_dec if tot_dec else np.nan,
                "mean_reas_tok_per_step": tot_reas / tot_dec if tot_dec else np.nan,
                "steps_nonzero_reas": int(rsub["n_steps_nonzero_reasoning_tokens"].sum()),
                "tot_cost_usd": tot_cost,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "ablation_metrics.csv", index=False)

    print("=== Rebuilt Ablation Metrics (elaborate) ===")
    show_cols = [
        "rationale_mode",
        "model",
        "cens_solved",
        "solve_pct_cens_avail",
        "solve_pct_reached",
        "solve_sd_across_games",
        "disc_emd_log1p",
        "exec_median",
        "mean_interactions",
        "tot_decisions",
        "mean_in_tok_per_step",
        "mean_reas_tok_per_step",
        "steps_nonzero_reas",
        "tot_cost_usd",
    ]
    print(out_df[show_cols].to_string(index=False))

    # Also compute paired difference (copied-reasoning - action-only) per model across 12 game-cohorts
    print("\n=== Paired difference across 12 game-cohorts (copied-reasoning minus action-only) ===")
    g_pair = (
        lrm_surv[lrm_surv["suggestion_level"] == "elaborate"]
        .groupby(["model", "game", "cohort", "rationale_mode"])["observed"]
        .sum()
        .unstack("rationale_mode")
        / 9.0
    )
    pair_rows = []
    for model, gm in g_pair.groupby(level=0):
        diff = gm["copied-reasoning"] - gm["action-only"]
        mean_d = float(diff.mean())
        sd_d = float(diff.std(ddof=1))
        se_d = sd_d / np.sqrt(len(diff))
        pair_rows.append(
            {
                "model": model,
                "mean_diff_solve": mean_d,
                "sd_diff_solve": sd_d,
                "se_diff_solve": se_d,
                "t_stat": mean_d / se_d if se_d > 0 else np.nan,
            }
        )
    print(pd.DataFrame(pair_rows).to_string(index=False))


if __name__ == "__main__":
    main()
