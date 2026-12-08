#!/usr/bin/env python3
"""Independent Check 2: Recompute discovery EMD to humans (scipy wasserstein_distance
on log1p steps, blocked-curriculum censoring matching upstream/analysis/behavioral/plots.py)
for every agent from:
  (a) run/data/results/behavioral/retained-episode-table.csv
  (b) rebuilt episode tables (run/out/episodes_rebuilt.csv and
      run/out/episodes_rebuilt_ez_warmup.csv), compared against run/results/rebuilt/discovery_emd.csv
      and run/RESULTS.md.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

RELEASED_CSV = Path("data/results/behavioral/retained-episode-table.csv")
REBUILT_CSV = Path("out/episodes_rebuilt.csv")
REBUILT_WARMUP_CSV = Path("out/episodes_rebuilt_ez_warmup.csv")
REBUILT_RESULTS_EMD = Path("results/rebuilt/discovery_emd.csv")
RELEASED_RESULTS_EMD = Path("results/released/discovery_emd.csv")

AGENTS = [
    ("DDQN", "DDQN", False),
    ("EfficientZero", "EfficientZero", False),
    ("EMPA", "EMPA", False),
    ("DeepSeek V4-Pro", "deepseek/deepseek-v4-pro", True),
    ("DeepSeek V4-Flash", "deepseek/deepseek-v4-flash", True),
    ("DeepSeek-V3.2", "deepseek/deepseek-v3.2", True),
    ("Qwen3.5-9B", "qwen/qwen3.5-9b", True),
    ("Qwen3.5-27B", "qwen/qwen3.5-27b", True),
    ("Qwen3.5-35B", "qwen/qwen3.5-35b-a3b", True),
    ("Qwen3.5-122B", "qwen/qwen3.5-122b-a10b", True),
    ("Qwen3.5-397B", "qwen/qwen3.5-397b-a17b", True),
]


def load_episodes_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["agent_type"] == "empa2":
                continue
            r["level"] = int(r["level"])
            r["steps_list"] = json.loads(r["episode_steps"])
            r["outcomes_list"] = json.loads(r["episode_outcomes"])
            rows.append(r)
    return rows


def first_win_steps(steps: list[int], outcomes: list[str]) -> int | None:
    cum = 0
    for s, o in zip(steps, outcomes):
        cum += s
        if o == "win":
            return cum
    return None


def mastered(outcomes: list[str], req: int = 2) -> bool:
    streak = 0
    for o in outcomes:
        if o == "win":
            streak += 1
            if streak >= req:
                return True
        else:
            streak = 0
    return False


def compute_observed_discovery(
    rows: list[dict], *, include_ez_warmup: bool, consecutive_wins: int = 2
) -> dict[tuple, list[float]]:
    grouped = defaultdict(list)
    for r in rows:
        key = (
            r["agent_type"],
            r["model"],
            r["rationale_mode"],
            r["suggestion_level"],
            r["instance_id"],
            r["game"],
            r["cohort"],
        )
        grouped[key].append(r)

    discoveries: dict[tuple, list[float]] = defaultdict(list)

    for key, inst_rows in grouped.items():
        agent_type, model, rm, sl, _, _, _ = key
        warmup_overhead = 0
        if include_ez_warmup and agent_type == "ez":
            for r in inst_rows:
                if r["level"] > 8:
                    warmup_overhead += sum(r["steps_list"])

        game_rows = sorted((r for r in inst_rows if r["level"] <= 8), key=lambda r: r["level"])
        by_level = {r["level"]: r for r in game_rows}
        first_game_level = game_rows[0]["level"] if game_rows else None

        first_failure = None
        for lvl in range(9):
            if first_failure is not None and lvl > first_failure:
                continue
            r = by_level.get(lvl)
            if r is None:
                first_failure = lvl
                continue
            disc = first_win_steps(r["steps_list"], r["outcomes_list"])
            if disc is not None:
                if first_game_level is not None and lvl == first_game_level and warmup_overhead > 0:
                    disc += warmup_overhead
                discoveries[(model, rm, sl)].append(float(disc))
            if not mastered(r["outcomes_list"], consecutive_wins):
                first_failure = lvl

    return discoveries


def emds_for_table(rows: list[dict], include_ez_warmup: bool) -> dict[str, tuple[float, int, int]]:
    disc = compute_observed_discovery(rows, include_ez_warmup=include_ez_warmup)
    human_vals = np.log1p(np.array(disc[("Human", "none", "none")], dtype=float))
    out = {}
    for label, model_key, is_llm in AGENTS:
        if is_llm:
            vals = disc.get((model_key, "copied-reasoning", "elaborate"), [])
        else:
            vals = disc.get((model_key, "none", "none"), [])
        agent_vals = np.log1p(np.array(vals, dtype=float))
        emd = float(wasserstein_distance(human_vals, agent_vals))
        out[label] = (emd, len(agent_vals), len(human_vals))
    return out


def load_summary_emd(path: Path) -> dict[str, dict]:
    res = {}
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            res[r["agent"]] = r
    return res


def main() -> None:
    rel_rows = load_episodes_csv(RELEASED_CSV)
    reb_rows = load_episodes_csv(REBUILT_CSV)
    reb_warm_rows = load_episodes_csv(REBUILT_WARMUP_CSV)

    rel_no_warm = emds_for_table(rel_rows, include_ez_warmup=False)
    rel_warm = emds_for_table(rel_rows, include_ez_warmup=True)
    reb_no_warm = emds_for_table(reb_rows, include_ez_warmup=False)
    reb_warm = emds_for_table(reb_warm_rows, include_ez_warmup=True)

    ref_reb = load_summary_emd(REBUILT_RESULTS_EMD)
    ref_rel = load_summary_emd(RELEASED_RESULTS_EMD)

    print("=== DISCOVERY EMD COMPARISON (independent log1p W1, blocked censoring) ===")
    header = (
        f"{'Agent':20s} | {'Rel(nowarm)':11s} {'Rel(warm)':11s} {'RESULTS.md(rel)':15s} "
        f"| {'Reb(nowarm)':11s} {'Reb(warm)':11s} {'rebuilt/csv':11s} {'n_ag(rel/reb)':13s}"
    )
    print(header)
    print("-" * len(header))

    results_md_rel = {
        "DDQN": "3.065",
        "EfficientZero": "3.223 (w) / 2.365 (nw)",
        "EMPA": "0.487",
        "DeepSeek V4-Pro": "0.281",
        "DeepSeek V4-Flash": "0.647",
        "DeepSeek-V3.2": "0.349",
        "Qwen3.5-9B": "0.286",
        "Qwen3.5-27B": "0.392",
        "Qwen3.5-35B": "0.377",
        "Qwen3.5-122B": "0.319",
        "Qwen3.5-397B": "0.356",
    }

    for label, _, _ in AGENTS:
        e_rnw, n_rel, nh_rel = rel_no_warm[label]
        e_rw, _, _ = rel_warm[label]
        e_bnw, n_reb, nh_reb = reb_no_warm[label]
        e_bw, n_bw, _ = reb_warm[label]
        csv_bw = float(ref_reb[label]["EMD_PC_warm"])
        csv_bnw = float(ref_reb[label]["EMD_PC_nowarm"])
        csv_rw = float(ref_rel[label]["EMD_PC_warm"])
        print(
            f"{label:20s} | {e_rnw:11.6f} {e_rw:11.6f} ({csv_rw:.6f}) {results_md_rel[label]:15s} "
            f"| {e_bnw:11.6f} ({csv_bnw:.6f}) {e_bw:11.6f} ({csv_bw:.6f}) "
            f"| n={n_rel}/{n_bw} (H={nh_rel}/{nh_reb})"
        )

    # Check exact max absolute difference vs run/results/rebuilt/discovery_emd.csv and released
    max_diff_reb_warm = max(
        abs(reb_warm[label][0] - float(ref_reb[label]["EMD_PC_warm"]))
        for label, _, _ in AGENTS
    )
    max_diff_reb_nowarm = max(
        abs(reb_no_warm[label][0] - float(ref_reb[label]["EMD_PC_nowarm"]))
        for label, _, _ in AGENTS
    )
    max_diff_rel_warm = max(
        abs(rel_warm[label][0] - float(ref_rel[label]["EMD_PC_warm"]))
        for label, _, _ in AGENTS
    )
    max_diff_rel_nowarm = max(
        abs(rel_no_warm[label][0] - float(ref_rel[label]["EMD_PC_nowarm"]))
        for label, _, _ in AGENTS
    )
    print(
        f"\nMax |diff| vs run/results/rebuilt/discovery_emd.csv: "
        f"warm={max_diff_reb_warm:.2e}, nowarm={max_diff_reb_nowarm:.2e}"
    )
    print(
        f"Max |diff| vs run/results/released/discovery_emd.csv: "
        f"warm={max_diff_rel_warm:.2e}, nowarm={max_diff_rel_nowarm:.2e}"
    )


if __name__ == "__main__":
    main()
