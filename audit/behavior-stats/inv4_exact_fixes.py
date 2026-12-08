#!/usr/bin/env python3
"""Exact fix for human keydown onset counts (sum of dict values excluding 'none')
and exact per-step token/cost/step totals for all 193 LRM runs (including crashed runs).
"""
from __future__ import annotations

import gc
import gzip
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis.behavioral import plots as P  # noqa: E402
from data.game_ids import game_identity  # noqa: E402
from inv4_protocol_and_budgets import stream_json_select, _keep_lrm_step  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", ROOT / "out"))
BEHAVIOR_DIR = DATA_DIR / "behavior"
REBUILT_WARMUP_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"


def main() -> None:
    raw_df = P.load_data(REBUILT_WARMUP_CSV)
    surv_pc = P.derive_survival(raw_df, include_ez_curriculum=True, censor_after_failure=True, consecutive_wins_required=2)

    # 1. Exact LRM per-step token/cost sums across all 193 files (fixing None on crashed runs)
    files = sorted((BEHAVIOR_DIR / "lrm").rglob("*.generative.replay.json.gz"))
    lrm_rows = []
    for i, path in enumerate(files):
        d = stream_json_select(
            path,
            skip_keys={"states", "system_prompt", "discovery_order"},
            step_keep_fn=_keep_lrm_step,
        )
        meta = d.get("meta", {})
        game, cohort = game_identity(d["game"])
        model = meta.get("model", d.get("model"))
        steps = d.get("steps", [])
        lrm_rows.append({
            "file": path.name,
            "model": model,
            "short_model": P.LLM_SHORT.get(model, model),
            "rationale_mode": meta.get("rationale_mode"),
            "suggestion_level": meta.get("suggestion_level"),
            "game": game,
            "cohort": cohort,
            "outcome": d.get("outcome"),
            "recorded_steps": len(steps),
            "step_input_tokens": sum(s.get("input_tokens") or 0 for s in steps),
            "step_output_tokens": sum(s.get("output_tokens") or 0 for s in steps),
            "step_reasoning_tokens": sum(s.get("reasoning_tokens") or 0 for s in steps),
            "step_call_cost": sum(s.get("call_cost") or 0.0 for s in steps),
            "wait_count": sum(1 for s in steps if s.get("action") == "wait"),
            "reasoning_chars": sum(s["rationale_chars"] for s in steps),
            "n_parse_retries": sum(s["n_parse_retries"] for s in steps),
            "n_llm_calls": sum(s.get("num_llm_calls") or 1 for s in steps),
        })
        del d, steps
        if (i + 1) % 50 == 0:
            gc.collect()

    ldf = pd.DataFrame(lrm_rows)
    ldf.to_csv(OUT_DIR / "inv4_lrm_exact_step_totals.csv", index=False)
    for mode in ("copied-reasoning", "action-only"):
        sub = ldf[(ldf.rationale_mode == mode) & (ldf.suggestion_level == "elaborate")]
        sm = sub.groupby("short_model", as_index=False).agg(
            runs=("file", "count"),
            completed=("outcome", lambda s: int((s == "completed").sum())),
            incomplete=("outcome", lambda s: int((s == "incomplete").sum())),
            running_crashed=("outcome", lambda s: int((s == "running").sum())),
            recorded_steps=("recorded_steps", "sum"),
            in_tok_M=("step_input_tokens", lambda s: s.sum() / 1e6),
            out_tok_M=("step_output_tokens", lambda s: s.sum() / 1e6),
            reas_tok_M=("step_reasoning_tokens", lambda s: s.sum() / 1e6),
            cost_usd=("step_call_cost", "sum"),
            wait_pct=("wait_count", lambda s: 0.0),
            reas_chars_per_step=("reasoning_chars", lambda s: 0.0),
        )
        sm["wait_pct"] = 100.0 * sub.groupby("short_model")["wait_count"].sum().values / sm["recorded_steps"].values
        sm["reas_chars_per_step"] = sub.groupby("short_model")["reasoning_chars"].sum().values / sm["recorded_steps"].values
        sm.to_csv(OUT_DIR / f"inv4_lrm_exact_{mode}.csv", index=False)
        print(f"\n=== Exact Step-Summed LRM Totals ({mode}/elaborate) ===")
        print(sm.round(2).to_string(index=False))

    # 2. Exact human keydown onsets (sum of non-'none' keydown events)
    h_files = sorted((BEHAVIOR_DIR / "human").rglob("elaborate.human.replay.json.gz"))
    h_kd_map = {}
    for i, path in enumerate(h_files):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        game, cohort = game_identity(d["game"])
        subject = d["subject"]
        by_lvl = defaultdict(list)
        for p in d.get("plays", []):
            if int(p["run_id"]) == 0:
                continue
            lvl = int(p["level_id"])
            if 0 <= lvl <= 8:
                kd = p.get("keydowns") or {}
                if isinstance(kd, dict):
                    n_kd = sum(len(v) for k, v in kd.items() if k != "none" and isinstance(v, list))
                else:
                    n_kd = len(kd)
                by_lvl[lvl].append((n_kd, p.get("win") is True))
        for lvl, lst in by_lvl.items():
            if any(w for _, w in lst):
                tot_kd = 0
                for n_kd, w in lst:
                    tot_kd += n_kd
                    if w:
                        break
                h_kd_map[(subject, game, cohort, lvl)] = tot_kd
        del d
        if (i + 1) % 50 == 0:
            gc.collect()

    h_obs = surv_pc[(surv_pc.model == "Human") & (surv_pc.observed == 1)].copy()
    h_kds = np.array([h_kd_map[(r.instance_id, r.game, r.cohort, int(r.level))] for r in h_obs.itertuples()], float)
    print(f"\n=== Human Exact Keydown Onsets (PC n={len(h_kds)}) ===")
    print(f"  keydown_onsets: med={np.median(h_kds):.2f} (Q1={np.percentile(h_kds,25):.2f}, Q3={np.percentile(h_kds,75):.2f}), mean={np.mean(h_kds):.2f}, zeros={int((h_kds==0).sum())}")

    # Recompute EMD_keydown_vs_nonwait with exact human keydown onsets
    lrm_lvls = pd.read_csv(OUT_DIR / "inv4_lrm_level_discovery.csv")
    lrm_obs = lrm_lvls[(lrm_lvls.rationale_mode == "copied-reasoning") & (lrm_lvls.suggestion_level == "elaborate") & (lrm_lvls.observed_pc)]
    print("\n=== Updated EMD_keydown_onsets vs LRM non-wait decisions ===")
    kd_rows = []
    for m in P.ALL_LLM_MODELS:
        sub = lrm_obs[lrm_obs.model == m]
        nw = sub["disc_nonwait"].astype(float).values
        kd_rows.append({
            "agent": P.LLM_SHORT[m],
            "med_nonwait": float(np.median(nw)),
            "EMD_keydown_vs_nonwait": float(wasserstein_distance(np.log1p(h_kds), np.log1p(nw))),
            "EMD_keydown_vs_decisions": float(wasserstein_distance(np.log1p(h_kds), np.log1p(sub["disc_decisions"].astype(float).values))),
        })
    kd_df = pd.DataFrame(kd_rows)
    kd_df.to_csv(OUT_DIR / "inv4_keydown_emd.csv", index=False)
    print(kd_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
