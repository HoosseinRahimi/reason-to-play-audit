#!/usr/bin/env python3
"""Audit all 193 LRM generative replay files in data/behavior/lrm/.

Processes one .replay.json.gz at a time and calls gc.collect() to stay <400 MB RAM.
Outputs (under audit/ablation-claims/):
  - lrm_runs_summary.csv
  - lrm_condition_comparison.csv
  - lrm_metadata_audit.json
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
LRM_DIR = DATA_DIR / "behavior/lrm"
OUT_DIR = Path(__file__).resolve().parent


def compute_discovery_for_levels(steps: list[dict], state_times: list) -> dict:
    """Compute uncensored and blocked-curriculum censored level stats."""
    episodes_by_level: dict[int, list[dict]] = defaultdict(list)
    curr_key = None
    prev_time = None
    curr_steps = 0
    curr_won = False
    curr_lose = False
    curr_timeout = False
    for s in steps:
        act = s.get("action", "")
        if act == "_level_advance" or s.get("crash_reason"):
            continue
        lvl = int(s["level"])
        att = int(s["attempt"])
        st_idx = s.get("state_index")
        t = state_times[st_idx] if (st_idx is not None and st_idx < len(state_times)) else 0
        key = (lvl, att)
        if curr_key is not None and (key != curr_key or (prev_time is not None and t < prev_time)):
            if 0 <= curr_key[0] <= 8:
                episodes_by_level[curr_key[0]].append(
                    {
                        "steps": curr_steps,
                        "won": curr_won,
                        "lose": curr_lose,
                        "timeout": curr_timeout,
                    }
                )
            curr_steps = 0
            curr_won = False
            curr_lose = False
            curr_timeout = False
        curr_key = key
        prev_time = t
        curr_steps += 1
        if s.get("won"):
            curr_won = True
        if s.get("lose"):
            curr_lose = True
        if s.get("timeout"):
            curr_timeout = True
    if curr_key is not None and 0 <= curr_key[0] <= 8:
        episodes_by_level[curr_key[0]].append(
            {
                "steps": curr_steps,
                "won": curr_won,
                "lose": curr_lose,
                "timeout": curr_timeout,
            }
        )

    reached_levels = sorted(episodes_by_level.keys())
    uncensored_solved = 0
    uncensored_discovery = []
    censored_solved = 0
    censored_discovery = []
    exec_steps_all = []
    blocked = False
    for lvl in range(9):
        eps = episodes_by_level.get(lvl, [])
        if not eps:
            blocked = True
            continue
        cum = 0
        first_win_idx = None
        for idx, ep in enumerate(eps):
            cum += ep["steps"]
            if ep["won"]:
                first_win_idx = idx
                break
        if first_win_idx is not None:
            uncensored_solved += 1
            uncensored_discovery.append(cum)
            for ep in eps[first_win_idx + 1 :]:
                if ep["won"]:
                    exec_steps_all.append(ep["steps"])
        if not blocked:
            if first_win_idx is not None:
                censored_solved += 1
                censored_discovery.append(cum)
            consec = 0
            mastered = False
            for ep in eps:
                if ep["won"]:
                    consec += 1
                    if consec >= 2:
                        mastered = True
                        break
                else:
                    consec = 0
            if not mastered:
                blocked = True

    return {
        "n_reached_levels": len(reached_levels),
        "uncensored_solved": uncensored_solved,
        "censored_solved": censored_solved,
        "uncensored_discovery": uncensored_discovery,
        "censored_discovery": censored_discovery,
        "exec_steps": exec_steps_all,
    }


def main() -> None:
    files = sorted(LRM_DIR.rglob("*.replay.json.gz"))
    print(f"Found {len(files)} LRM replay files", flush=True)

    run_rows = []
    system_prompts: dict[str, dict] = {}
    meta_values: dict[str, set] = defaultdict(set)
    commands_sample: dict[str, list[str]] = defaultdict(list)

    for idx, fp in enumerate(files, 1):
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            data = json.load(f)

        state_times = [st.get("time", 0) for st in data.get("states", [])]
        data.pop("states", None)

        meta = data.get("meta", {})
        steps = data.get("steps", [])
        sys_prompt = data.get("system_prompt", "")
        sp_hash = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:12]
        mode = meta.get("rationale_mode", "")
        sugg = meta.get("suggestion_level", "")
        model = meta.get("model", data.get("model", ""))
        game = meta.get("game", data.get("game", ""))

        sp_key = f"{mode}|{sugg}|{meta.get('max_tokens')}|{sp_hash}"
        if sp_key not in system_prompts:
            system_prompts[sp_key] = {
                "rationale_mode": mode,
                "suggestion_level": sugg,
                "max_tokens": meta.get("max_tokens"),
                "sha256_12": sp_hash,
                "len_chars": len(sys_prompt),
                "preview": sys_prompt[:300],
            }

        for k in (
            "backend",
            "rationale_mode",
            "suggestion_level",
            "advancement_strategy",
            "temperature",
            "top_p",
            "max_tokens",
            "run_token_budget",
            "api_budget",
            "seed",
            "max_levels",
            "start_level",
        ):
            meta_values[f"{mode}|{k}"].add(repr(meta.get(k)))

        cmd = re.sub(r"/" + r"home/[^/\s]+", "<HOME>", meta.get("command", ""))
        if len(commands_sample[mode]) < 5:
            commands_sample[mode].append(f"{model}/{game}: {cmd}")

        real_steps = [
            s
            for s in steps
            if s.get("action") != "_level_advance" and not s.get("crash_reason")
        ]
        crash_steps = [s for s in steps if s.get("crash_reason")]

        n_decisions = len(real_steps)
        in_toks = [s.get("input_tokens") for s in real_steps if s.get("input_tokens") is not None]
        out_toks = [s.get("output_tokens") for s in real_steps if s.get("output_tokens") is not None]
        reas_toks = [s.get("reasoning_tokens") for s in real_steps if s.get("reasoning_tokens") is not None]
        costs = [s.get("call_cost") for s in real_steps if s.get("call_cost") is not None]

        reas_chars = [
            len(s.get("rationale") or (s.get("response") or {}).get("rationale") or "")
            for s in real_steps
        ]
        raw_chars = [len(s.get("raw_response") or "") for s in real_steps]
        obs_chars = [len(s.get("formatted_obs") or "") for s in real_steps]
        conv_lens = [s.get("conversation_length") for s in real_steps if s.get("conversation_length") is not None]
        truncations = 0
        for i in range(1, len(conv_lens)):
            if conv_lens[i] < conv_lens[i - 1]:
                truncations += 1

        parse_retries_total = sum(len(s.get("parse_retries", [])) for s in steps)
        steps_with_retries = sum(1 for s in steps if s.get("parse_retries"))
        wait_actions = sum(1 for s in real_steps if s.get("action") == "wait")
        reset_actions = sum(1 for s in real_steps if s.get("action") == "reset")
        n_calls = sum(int(s.get("num_llm_calls") or 1) for s in real_steps)

        lvl_stats = compute_discovery_for_levels(steps, state_times)

        resp_keys = set()
        for s in real_steps[:20]:
            resp_keys.update((s.get("response") or {}).keys())

        run_rows.append(
            {
                "file": str(fp.relative_to(LRM_DIR)),
                "model": model,
                "game": game,
                "rationale_mode": mode,
                "suggestion_level": sugg,
                "seed": meta.get("seed"),
                "temperature": meta.get("temperature"),
                "top_p": meta.get("top_p"),
                "max_tokens": meta.get("max_tokens"),
                "run_token_budget": meta.get("run_token_budget"),
                "api_budget": meta.get("api_budget"),
                "started_at": meta.get("started_at"),
                "finished_at": data.get("finished_at"),
                "git_hash": meta.get("git_hash"),
                "resumed_at_level": meta.get("resumed_at_level"),
                "resumed_from_steps": meta.get("resumed_from_steps"),
                "outcome": data.get("outcome"),
                "final_level": data.get("final_level"),
                "crash_reason": crash_steps[-1].get("crash_reason") if crash_steps else "",
                "n_decisions": n_decisions,
                "n_llm_calls": n_calls,
                "parse_retries_total": parse_retries_total,
                "steps_with_retries": steps_with_retries,
                "wait_actions": wait_actions,
                "reset_actions": reset_actions,
                "n_reached_levels": lvl_stats["n_reached_levels"],
                "uncensored_solved": lvl_stats["uncensored_solved"],
                "censored_solved": lvl_stats["censored_solved"],
                "discovery_steps_json": json.dumps(lvl_stats["censored_discovery"]),
                "exec_steps_json": json.dumps(lvl_stats["exec_steps"]),
                "interactions_discovered": data.get("interactions_discovered"),
                "interaction_coverage": data.get("interaction_coverage"),
                "total_input_tokens_meta": data.get("total_input_tokens"),
                "total_output_tokens_meta": data.get("total_output_tokens"),
                "total_reasoning_tokens_meta": data.get("total_reasoning_tokens"),
                "total_cost_meta": data.get("total_cost"),
                "sum_step_input_tokens": sum(in_toks),
                "sum_step_output_tokens": sum(out_toks),
                "sum_step_reasoning_tokens": sum(reas_toks),
                "sum_step_cost": sum(costs),
                "mean_input_tokens": float(np.mean(in_toks)) if in_toks else np.nan,
                "mean_output_tokens": float(np.mean(out_toks)) if out_toks else np.nan,
                "median_output_tokens": float(np.median(out_toks)) if out_toks else np.nan,
                "mean_reasoning_tokens": float(np.mean(reas_toks)) if reas_toks else np.nan,
                "median_reasoning_tokens": float(np.median(reas_toks)) if reas_toks else np.nan,
                "p95_reasoning_tokens": float(np.percentile(reas_toks, 95)) if reas_toks else np.nan,
                "max_reasoning_tokens": int(max(reas_toks)) if reas_toks else 0,
                "n_steps_nonzero_reasoning_tokens": sum(1 for x in reas_toks if x > 0),
                "n_steps_nonzero_rationale_str": sum(1 for x in reas_chars if x > 0),
                "mean_rationale_chars": float(np.mean(reas_chars)) if reas_chars else 0.0,
                "mean_raw_response_chars": float(np.mean(raw_chars)) if raw_chars else 0.0,
                "mean_obs_chars": float(np.mean(obs_chars)) if obs_chars else 0.0,
                "max_conv_len": max(conv_lens) if conv_lens else 0,
                "n_truncations": truncations,
                "sys_prompt_sha256_12": sp_hash,
                "resp_keys_sample": ",".join(sorted(resp_keys)),
                "command": cmd,
            }
        )

        del data, steps, state_times, real_steps
        gc.collect()
        if idx % 40 == 0:
            print(f"  processed {idx}/{len(files)}", flush=True)

    df = pd.DataFrame(run_rows)
    df.to_csv(OUT_DIR / "lrm_runs_summary.csv", index=False)

    agg_rows = []
    for (mode, sugg, model), g in df.groupby(["rationale_mode", "suggestion_level", "model"]):
        disc_all = []
        for s in g["discovery_steps_json"]:
            disc_all.extend(json.loads(s))
        exec_all = []
        for s in g["exec_steps_json"]:
            exec_all.extend(json.loads(s))

        agg_rows.append(
            {
                "rationale_mode": mode,
                "suggestion_level": sugg,
                "model": model,
                "n_runs": len(g),
                "n_completed": int((g["outcome"] == "completed").sum()),
                "n_resumed": int(g["resumed_at_level"].notna().sum()),
                "n_crashed": int((g["crash_reason"] != "").sum()),
                "total_decisions": int(g["n_decisions"].sum()),
                "mean_decisions_per_run": float(g["n_decisions"].mean()),
                "total_llm_calls": int(g["n_llm_calls"].sum()),
                "total_parse_retries": int(g["parse_retries_total"].sum()),
                "total_truncations": int(g["n_truncations"].sum()),
                "reached_levels": int(g["n_reached_levels"].sum()),
                "uncensored_solved": int(g["uncensored_solved"].sum()),
                "uncensored_solve_pct": 100.0 * g["uncensored_solved"].sum() / (9 * len(g)),
                "censored_solved": int(g["censored_solved"].sum()),
                "censored_solve_pct": 100.0 * g["censored_solved"].sum() / (9 * len(g)),
                "n_disc": len(disc_all),
                "median_discovery_steps": float(np.median(disc_all)) if disc_all else np.nan,
                "n_exec_wins": len(exec_all),
                "median_exec_steps": float(np.median(exec_all)) if exec_all else np.nan,
                "mean_interactions_discovered": float(g["interactions_discovered"].mean()),
                "mean_interaction_coverage": float(g["interaction_coverage"].mean()),
                "total_input_tokens": int(g["sum_step_input_tokens"].sum()),
                "total_output_tokens": int(g["sum_step_output_tokens"].sum()),
                "total_reasoning_tokens": int(g["sum_step_reasoning_tokens"].sum()),
                "total_cost_usd": float(g["total_cost_meta"].fillna(0).sum()),
                "mean_input_tok_per_step": float(g["sum_step_input_tokens"].sum() / g["n_decisions"].sum()),
                "mean_output_tok_per_step": float(g["sum_step_output_tokens"].sum() / g["n_decisions"].sum()),
                "mean_reasoning_tok_per_step": float(g["sum_step_reasoning_tokens"].sum() / g["n_decisions"].sum()),
                "steps_with_nonzero_reasoning": int(g["n_steps_nonzero_reasoning_tokens"].sum()),
                "steps_with_nonzero_rationale_str": int(g["n_steps_nonzero_rationale_str"].sum()),
                "mean_rationale_chars": float(g["mean_rationale_chars"].mean()),
                "mean_raw_response_chars": float(g["mean_raw_response_chars"].mean()),
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(OUT_DIR / "lrm_condition_comparison.csv", index=False)

    meta_audit = {
        "total_files": len(files),
        "counts_by_condition": {
            f"{k[0]}|{k[1]}": int(v)
            for k, v in df.groupby(["rationale_mode", "suggestion_level"]).size().items()
        },
        "meta_values": {k: sorted(v) for k, v in meta_values.items()},
        "system_prompts": system_prompts,
        "commands_sample": dict(commands_sample),
        "git_hashes_by_mode": {
            m: sorted(df[df["rationale_mode"] == m]["git_hash"].dropna().unique().tolist())
            for m in df["rationale_mode"].unique()
        },
        "crash_summary": df[df["crash_reason"] != ""][
            ["model", "game", "rationale_mode", "suggestion_level", "crash_reason", "n_decisions", "total_cost_meta"]
        ].to_dict(orient="records"),
    }
    with open(OUT_DIR / "lrm_metadata_audit.json", "w") as f:
        json.dump(meta_audit, f, indent=2)

    print("\n=== Condition counts ===")
    print(df.groupby(["rationale_mode", "suggestion_level", "model"]).size().to_string())
    print("\n=== Aggregated comparison ===")
    cols = [
        "rationale_mode",
        "suggestion_level",
        "model",
        "n_runs",
        "total_decisions",
        "uncensored_solved",
        "uncensored_solve_pct",
        "mean_interactions_discovered",
        "mean_output_tok_per_step",
        "mean_reasoning_tok_per_step",
        "steps_with_nonzero_reasoning",
        "total_cost_usd",
    ]
    print(agg_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
