#!/usr/bin/env python3
"""Independent Check 1: Compare LRM per-level discovery steps in retained-episode-table.csv
against values computed directly from raw replay files under run/data/behavior/lrm.

Processes one replay file at a time to stay within memory limits.
"""

from __future__ import annotations

import csv
import gc
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import statistics

REPLAY_ROOT = Path("data/behavior/lrm")
RELEASED_CSV = Path("data/results/behavioral/retained-episode-table.csv")


def parse_game_cohort(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"(vgfmri[34])_(.+)|(.+)_(vgfmri[34])", name, re.I)
    if m is None:
        raise ValueError(f"Unrecognized game name: {name!r}")
    cohort, game = (m[1], m[2]) if m[1] else (m[4], m[3])
    return game.lower(), cohort.lower()


def compute_discovery(ep_steps: list[int], ep_outcomes: list[str]) -> int | None:
    cum = 0
    for st, out in zip(ep_steps, ep_outcomes):
        cum += st
        if out == "win":
            return cum
    return None


def has_two_consecutive_wins(ep_outcomes: list[str]) -> bool:
    streak = 0
    for out in ep_outcomes:
        if out == "win":
            streak += 1
            if streak >= 2:
                return True
        else:
            streak = 0
    return False


def extract_replay_summary(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        replay = json.load(f)

    meta = replay["meta"]
    game, cohort = parse_game_cohort(replay["game"])
    states = replay["states"]
    actions = [s for s in replay["steps"] if not s["action"].startswith("_")]

    # Group actions into episodes via state timeline (level, attempt, time monotonicity)
    episodes_by_level: dict[int, list[tuple[int, str]]] = defaultdict(list)
    cur_ep_lvl = None
    cur_ep_steps = 0
    cur_ep_won = False
    cur_ep_lose = False
    prev_key = None
    prev_time = None

    for act in actions:
        lvl = int(act["level"])
        att = int(act["attempt"])
        st = states[act["state_index"]]
        t = st["time"]

        if prev_key is None or (lvl, att) != prev_key or t < prev_time:
            if cur_ep_lvl is not None and 0 <= cur_ep_lvl <= 8:
                out = "win" if cur_ep_won else ("loss" if cur_ep_lose else "incomplete")
                episodes_by_level[cur_ep_lvl].append((cur_ep_steps, out))
            cur_ep_lvl = lvl
            cur_ep_steps = 0
            cur_ep_won = False
            cur_ep_lose = False

        cur_ep_steps += 1
        if act.get("won") is True:
            cur_ep_won = True
        if act.get("lose") is True:
            cur_ep_lose = True
        prev_key = (lvl, att)
        prev_time = t

    if cur_ep_lvl is not None and 0 <= cur_ep_lvl <= 8:
        out = "win" if cur_ep_won else ("loss" if cur_ep_lose else "incomplete")
        episodes_by_level[cur_ep_lvl].append((cur_ep_steps, out))

    levels_info = {}
    for lvl, eps in sorted(episodes_by_level.items()):
        steps = [e[0] for e in eps]
        outcomes = [e[1] for e in eps]
        levels_info[lvl] = {
            "steps": steps,
            "outcomes": outcomes,
            "discovery": compute_discovery(steps, outcomes),
            "total": sum(steps),
            "mastered": has_two_consecutive_wins(outcomes),
        }

    summary = {
        "path": str(path),
        "model": meta["model"],
        "rationale_mode": meta["rationale_mode"],
        "suggestion_level": meta["suggestion_level"],
        "game": game,
        "cohort": cohort,
        "seed": str(meta["seed"]),
        "resumed_at_level": meta.get("resumed_at_level"),
        "resumed_from_steps": meta.get("resumed_from_steps"),
        "start_level": replay.get("start_level"),
        "wandb_run_url": meta.get("wandb_run_url"),
        "total_actions": len(actions),
        "levels": levels_info,
    }
    del replay
    gc.collect()
    return summary


def quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def main() -> None:
    # 1. Load released CSV LRM rows
    rel_rows = []
    with RELEASED_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["agent_type"] == "llm":
                r["level"] = int(r["level"])
                r["episode_steps_list"] = json.loads(r["episode_steps"])
                r["episode_outcomes_list"] = json.loads(r["episode_outcomes"])
                r["discovery"] = compute_discovery(
                    r["episode_steps_list"], r["episode_outcomes_list"]
                )
                r["total"] = sum(r["episode_steps_list"])
                r["mastered"] = has_two_consecutive_wins(r["episode_outcomes_list"])
                rel_rows.append(r)

    print("=== 1. DUPLICATE RUN CHECK IN RELEASED CSV (all LRM conditions) ===")
    by_cond_run = defaultdict(set)
    by_cond_run_lvl = defaultdict(list)
    for r in rel_rows:
        ckey = (r["model"], r["rationale_mode"], r["suggestion_level"], r["game"], r["cohort"])
        by_cond_run[ckey].add(r["instance_id"])
        by_cond_run_lvl[(*ckey, r["level"])].append(r)

    dup_found = False
    for ckey, inst_ids in sorted(by_cond_run.items()):
        if len(inst_ids) > 1:
            dup_found = True
            print(f"DUPLICATE RUN: {ckey} -> instance_ids={sorted(inst_ids)}")
            for iid in sorted(inst_ids):
                sub = [
                    r for r in rel_rows
                    if (r["model"], r["rationale_mode"], r["suggestion_level"], r["game"], r["cohort"]) == ckey
                    and r["instance_id"] == iid
                ]
                sub.sort(key=lambda x: x["level"])
                sources = sorted({r["data_source"] for r in sub})
                lvls = [(r["level"], r["episode_steps_list"], r["episode_outcomes_list"]) for r in sub]
                print(f"  instance_id={iid}, n_levels={len(sub)}, data_source={sources}")
                print(f"    levels={lvls}")
    if not dup_found:
        print("No duplicate runs found.")

    # Index released rows by (model, rationale_mode, suggestion_level, game, cohort, instance_id, level)
    rel_by_cond_gc = defaultdict(lambda: defaultdict(dict))
    for r in rel_rows:
        cond = (r["model"], r["rationale_mode"], r["suggestion_level"])
        gc_key = (r["game"], r["cohort"])
        rel_by_cond_gc[cond][gc_key].setdefault(r["instance_id"], {})[r["level"]] = r

    # 2. Stream raw LRM replay files one by one
    replay_files = sorted(REPLAY_ROOT.rglob("*.generative.replay.json.gz"))
    print(f"\n=== 2. STREAMING {len(replay_files)} RAW LRM REPLAY FILES ===")
    traces_by_cond = defaultdict(dict)
    for idx, path in enumerate(replay_files, 1):
        s = extract_replay_summary(path)
        cond = (s["model"], s["rationale_mode"], s["suggestion_level"])
        gc_key = (s["game"], s["cohort"])
        if gc_key in traces_by_cond[cond]:
            raise RuntimeError(f"Duplicate raw trace for {cond} {gc_key}: {path}")
        traces_by_cond[cond][gc_key] = s

    # 3. Compare per condition (starting with copied-reasoning/elaborate, then action-only/elaborate, etc.)
    for cond_name, target_rm, target_sl in [
        ("copied-reasoning / elaborate (HEADLINE)", "copied-reasoning", "elaborate"),
        ("action-only / elaborate", "action-only", "elaborate"),
        ("copied-reasoning / minimal", "copied-reasoning", "minimal"),
    ]:
        print(f"\n======================================================================")
        print(f"CONDITION: {cond_name}")
        print(f"======================================================================")
        models = sorted({m for (m, rm, sl) in traces_by_cond if rm == target_rm and sl == target_sl})
        for model in models:
            cond = (model, target_rm, target_sl)
            tr_runs = traces_by_cond[cond]
            rel_runs = rel_by_cond_gc.get(cond, {})

            # Compare across unique game-cohorts; if duplicate instance_ids in released, inspect all
            n_trace_solved = 0
            n_rel_solved = 0
            n_both_solved = 0
            n_disc_exact = 0
            n_levels_compared = 0
            n_all_exact_steps_outcomes = 0
            ratios = []
            disagreements = []

            for gc_key in sorted(set(tr_runs) | set(rel_runs)):
                tr = tr_runs.get(gc_key)
                rel_insts = rel_runs.get(gc_key, {})
                if tr is None:
                    print(f"  [WARN] {model} {gc_key}: present in released, missing in traces")
                    continue
                if not rel_insts:
                    print(f"  [WARN] {model} {gc_key}: present in traces, missing in released")
                    continue

                # Pick unique instance(s); if duplicated, check whether identical and compare once per unique run
                inst_ids = sorted(rel_insts.keys())
                if len(inst_ids) > 1:
                    # Check if all instances have identical levels/steps/outcomes
                    sigs = []
                    for iid in inst_ids:
                        sig = tuple(
                            (lvl, tuple(r["episode_steps_list"]), tuple(r["episode_outcomes_list"]))
                            for lvl, r in sorted(rel_insts[iid].items())
                        )
                        sigs.append(sig)
                    identical = len(set(sigs)) == 1
                    print(f"  [DUP] {model} {gc_key}: {len(inst_ids)} instances {inst_ids}, identical_rows={identical}")

                # Compare against first instance (and if non-identical duplicates existed, loop all)
                rel_lvls = rel_insts[inst_ids[0]]
                all_lvls = sorted(set(tr["levels"]) | set(rel_lvls))
                for lvl in all_lvls:
                    n_levels_compared += 1
                    t_info = tr["levels"].get(lvl)
                    r_info = rel_lvls.get(lvl)

                    t_disc = t_info["discovery"] if t_info else None
                    r_disc = r_info["discovery"] if r_info else None
                    t_tot = t_info["total"] if t_info else None
                    r_tot = r_info["total"] if r_info else None

                    if t_disc is not None:
                        n_trace_solved += 1
                    if r_disc is not None:
                        n_rel_solved += 1
                    if t_disc is not None and r_disc is not None:
                        n_both_solved += 1
                        ratio = r_disc / t_disc
                        ratios.append(ratio)
                        if r_disc == t_disc:
                            n_disc_exact += 1

                    exact_row = (
                        t_info is not None
                        and r_info is not None
                        and t_info["steps"] == r_info["episode_steps_list"]
                        and t_info["outcomes"] == r_info["episode_outcomes_list"]
                    )
                    if exact_row:
                        n_all_exact_steps_outcomes += 1
                    else:
                        disagreements.append(
                            {
                                "game": gc_key[0],
                                "cohort": gc_key[1],
                                "level": lvl,
                                "resumed_at_level": tr["resumed_at_level"],
                                "resumed_from_steps": tr["resumed_from_steps"],
                                "t_disc": t_disc,
                                "r_disc": r_disc,
                                "disc_ratio": (r_disc / t_disc) if (t_disc and r_disc is not None) else None,
                                "t_tot": t_tot,
                                "r_tot": r_tot,
                                "tot_ratio": (r_tot / t_tot) if (t_tot and r_tot is not None) else None,
                                "t_steps": t_info["steps"] if t_info else None,
                                "r_steps": r_info["episode_steps_list"] if r_info else None,
                                "t_out": t_info["outcomes"] if t_info else None,
                                "r_out": r_info["episode_outcomes_list"] if r_info else None,
                            }
                        )

            ratios_sorted = sorted(ratios)
            frac_disc = f"{n_disc_exact}/{n_both_solved}" if n_both_solved else "0/0"
            pct_disc = (100.0 * n_disc_exact / n_both_solved) if n_both_solved else 0.0
            print(
                f"Model: {model:28s} | runs: tr={len(tr_runs)} rel={len(rel_runs)} "
                f"| solved_lvls: tr={n_trace_solved} rel={n_rel_solved} both={n_both_solved} "
                f"| disc exact match: {frac_disc} ({pct_disc:.1f}%) "
                f"| raw-row exact: {n_all_exact_steps_outcomes}/{n_levels_compared}"
            )
            if ratios_sorted:
                ratio_counts = Counter(round(x, 6) for x in ratios_sorted)
                print(
                    f"  released/trace discovery ratios (n={len(ratios_sorted)}): "
                    f"min={ratios_sorted[0]:.4f}, Q1={quantile(ratios_sorted, 0.25):.4f}, "
                    f"med={statistics.median(ratios_sorted):.4f}, Q3={quantile(ratios_sorted, 0.75):.4f}, "
                    f"max={ratios_sorted[-1]:.4f}"
                )
                print(f"  ratio counts (rounded 6dp): {dict(sorted(ratio_counts.items()))}")

            if disagreements:
                print(f"  Disagreements ({len(disagreements)} levels):")
                for d in disagreements:
                    dr = f"{d['disc_ratio']:.4f}" if d["disc_ratio"] is not None else "n/a"
                    tr_ = f"{d['tot_ratio']:.4f}" if d["tot_ratio"] is not None else "n/a"
                    print(
                        f"    {d['game']}_{d['cohort']} L{d['level']} "
                        f"(resumed_at={d['resumed_at_level']}, from_steps={d['resumed_from_steps']}): "
                        f"disc tr={d['t_disc']} rel={d['r_disc']} (ratio={dr}) | "
                        f"tot tr={d['t_tot']} rel={d['r_tot']} (ratio={tr_})"
                    )
                    if d["t_out"] != d["r_out"] or d["t_steps"] != d["r_steps"]:
                        print(f"      tr_steps={d['t_steps']} tr_out={d['t_out']}")
                        print(f"      rel_steps={d['r_steps']} rel_out={d['r_out']}")

    # 4. Also check resumption metadata across ALL 8 models (copied-reasoning/elaborate)
    print("\n=== 4. RESUMPTION METADATA SUMMARY (copied-reasoning/elaborate) ===")
    for (model, rm, sl), runs in sorted(traces_by_cond.items()):
        if (rm, sl) != ("copied-reasoning", "elaborate"):
            continue
        resumed = [(gc, s["resumed_at_level"], s["resumed_from_steps"]) for gc, s in sorted(runs.items()) if s["resumed_at_level"] is not None or s["resumed_from_steps"] is not None]
        print(f"  {model:28s}: {len(resumed)}/{len(runs)} resumed: {resumed}")


if __name__ == "__main__":
    main()
