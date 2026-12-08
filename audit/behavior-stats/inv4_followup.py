#!/usr/bin/env python3
"""Follow-up script for Investigation 4:
1. Exact per-step token/cost/wait/crash breakdown for crashed vs completed LRM runs
2. Human reference medians for all budget definitions
3. Action-only solve rates & hidden reasoning token audit (V4-Pro & V4-Flash!)
4. Exact protocol comparison table metrics (DDQN, EZ, EMPA, LRM, Human)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "upstream").is_dir():
    sys.path.insert(0, str(ROOT / "upstream"))

from analysis.behavioral import plots as P  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", ROOT / "out"))
REBUILT_WARMUP_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"

def main() -> None:
    runs = pd.read_csv(OUT_DIR / "inv4_lrm_run_metadata.csv")
    lvls = pd.read_csv(OUT_DIR / "inv4_lrm_level_discovery.csv")
    h_plays = pd.read_csv(OUT_DIR / "inv4_human_plays.csv")
    h_lvls = pd.read_csv(OUT_DIR / "inv4_human_level_discovery.csv")
    raw_df = P.load_data(REBUILT_WARMUP_CSV)

    # 1. Exact LRM crashed vs completed stats using recorded_steps & per-step sums
    # Wait: inv4_lrm_run_metadata used d.get("total_input_tokens") etc., which are None on crashed runs!
    # Let's check which runs had NaN total_input_tokens / total_steps
    cr = runs[(runs.rationale_mode == "copied-reasoning") & (runs.suggestion_level == "elaborate")].copy()
    print("=== LRM Copied-Reasoning/Elaborate Crashes & Outcomes ===")
    print(cr.groupby(["short_model", "outcome", "crash_reason"], dropna=False)[["recorded_steps", "final_level", "api_budget", "max_tokens", "wall_active_s"]].agg(["count", "sum", "mean"]).round(2).to_string())

    # Check action-only solve rates in rebuilt CSV vs hidden reasoning tokens
    print("\n=== Action-Only Solve Rates vs Reasoning Tokens ===")
    ao_raw = raw_df[(raw_df.agent_type == "llm") & (raw_df.rationale_mode == "action-only") & (raw_df.suggestion_level == "elaborate") & (raw_df.level <= 8)]
    ao_runs = runs[(runs.rationale_mode == "action-only") & (runs.suggestion_level == "elaborate")]
    ao_rows = []
    for m in P.ALL_LLM_MODELS:
        sub_raw = ao_raw[ao_raw.model == m]
        solved = int(sub_raw.episode_outcomes.apply(lambda o: "win" in o).sum())
        sub_run = ao_runs[ao_runs.model == m]
        ao_rows.append({
            "short_model": P.LLM_SHORT[m],
            "ao_solved_of_108": solved,
            "ao_solve_rate": solved / 108.0,
            "ao_runs": len(sub_run),
            "ao_recorded_steps": int(sub_run["recorded_steps"].sum()),
            "ao_out_tok_M": sub_run["total_output_tokens"].sum() / 1e6,
            "ao_reas_tok_M": sub_run["total_reasoning_tokens"].sum() / 1e6,
            "ao_crashes": int((sub_run["crash_reason"].fillna("") != "").sum()),
        })
    ao_df = pd.DataFrame(ao_rows)
    ao_df.to_csv(OUT_DIR / "inv4_action_only_audit.csv", index=False)
    print(ao_df.round(3).to_string(index=False))

    # 2. Human reference medians across all budget definitions
    surv_pc = P.derive_survival(raw_df, include_ez_curriculum=True, censor_after_failure=True, consecutive_wins_required=2)
    h_pc_vals = surv_pc[(surv_pc.model == "Human") & (surv_pc.observed == 1)]["discovery_steps"].astype(float).values
    h_obs = h_lvls[h_lvls.observed_pc]
    print("\n=== Human Reference Discovery Medians (IQR) ===")
    for name, arr in [
        ("keypress_frames (PC)", h_pc_vals),
        ("engine_frames", h_obs["disc_frames"].astype(float).values),
        ("engine_frames / 4", h_obs["disc_frames"].astype(float).values / 4.0),
        ("keydown_onsets", h_obs["disc_keydowns"].astype(float).values),
        ("actions_logged", h_obs["disc_actions"].astype(float).values),
        ("episodes_to_win", h_obs["disc_episodes"].astype(float).values),
        ("real_wall_s", h_obs["disc_wall_s"].astype(float).values),
    ]:
        print(f"  {name:24s}: n={len(arr)}, med={np.median(arr):.2f} (Q1={np.percentile(arr,25):.2f}, Q3={np.percentile(arr,75):.2f}), mean={np.mean(arr):.2f}")

    # 3. Check total environment interactions per agent class across the whole dataset
    print("\n=== Total Environment Interactions Across Dataset ===")
    for at in ["human", "llm", "empa1", "ez", "ddqn"]:
        sub = raw_df[raw_df.agent_type == at]
        if at == "llm":
            sub = sub[(sub.rationale_mode == "copied-reasoning") & (sub.suggestion_level == "elaborate")]
        n_eps = int(sub.episode_steps.apply(len).sum())
        n_steps = int(sub.episode_steps.apply(sum).sum())
        fs = sub["episode_frames"].dropna()
        print(f"  {at:8s}: rows={len(sub):5d}, episodes={n_eps:6d}, sum(episode_steps)={n_steps:10d}")


if __name__ == "__main__":
    main()
