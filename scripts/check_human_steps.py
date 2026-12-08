#!/usr/bin/env python3
"""Independent Check 3: Inspect human episode step counts from raw human replay files
(run/data/behavior/human/**/elaborate.human.replay.json.gz) and compare with
run/data/results/behavioral/retained-episode-table.csv.

Reads one human replay file at a time without expanding delta-encoded sprite dicts
so memory stays minimal.
"""

from __future__ import annotations

import csv
import gc
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HUMAN_ROOT = Path("data/behavior/human")
RELEASED_CSV = Path("data/results/behavioral/retained-episode-table.csv")

GAMES = {"bait", "chase", "helper", "lemmings", "zelda", "plaqueattack", "avoidgeorge"}


def parse_game_cohort(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"(vgfmri[34])_(.+)|(.+)_(vgfmri[34])", name, re.I)
    if m is None:
        raise ValueError(f"Unrecognized game name: {name!r}")
    cohort, game = (m[1], m[2]) if m[1] else (m[4], m[3])
    return game.lower(), cohort.lower()


def main() -> None:
    files = sorted(HUMAN_ROOT.glob("sub-*/*/elaborate.human.replay.json.gz"))
    print(f"Found {len(files)} elaborate human replay files.")

    # Scope matching episodes.py: run_id != 0, game in GAMES, 0 <= level <= 8
    # Also track any plays outside 0 <= level <= 8 separately.
    total_plays_all = 0
    total_plays_nonpractice_all_lvls = 0
    zero_step_all_lvls = 0
    zero_step_win_all_lvls = 0

    total_plays = 0
    zero_step_plays = []
    zero_step_by_outcome = Counter()
    zero_step_by_game = Counter()
    zero_step_win_by_game = Counter()
    zero_step_by_subj = Counter()
    zero_step_has_nonwait = 0
    zero_step_has_keystate = 0
    zero_step_win_has_nonwait = 0
    zero_step_win_has_keystate = 0
    raw_by_cell = defaultdict(list)  # (subj, game, cohort, level) -> list of (steps, outcome, frames)

    for p in files:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rec = json.load(f)
        states = rec["states"]
        plays = sorted(
            rec["plays"],
            key=lambda pl: (int(pl["subj_id"]), int(pl["run_id"]), int(pl["source_document_index"])),
        )
        for pl in plays:
            total_plays_all += 1
            if int(pl["run_id"]) == 0:
                continue
            game, cohort = parse_game_cohort(pl["game_name"])
            lvl = int(pl["level_id"])
            start = pl["state_start"]
            count = pl["state_count"]
            frames = states[start : start + count]
            kp_steps = sum(1 for s in frames if s.get("keyPressType") is not None)
            outcome = pl["outcome"]
            win_flag = pl["win"]

            total_plays_nonpractice_all_lvls += 1
            if kp_steps == 0:
                zero_step_all_lvls += 1
                if win_flag is True:
                    zero_step_win_all_lvls += 1

            if game not in GAMES or not (0 <= lvl <= 8):
                continue

            total_plays += 1
            subj = f"sub-{int(pl['subj_id']):02d}"
            raw_by_cell[(subj, game, cohort, lvl)].append((kp_steps, outcome, count - 1))

            if kp_steps == 0:
                nonwait_cnt = sum(
                    1
                    for s in frames
                    if s.get("action_log") and "-> " in s["action_log"] and "] WAIT " not in s["action_log"]
                )
                keystate_cnt = sum(1 for s in frames if any(s.get("keystate") or ()))
                if nonwait_cnt > 0:
                    zero_step_has_nonwait += 1
                    if win_flag is True:
                        zero_step_win_has_nonwait += 1
                if keystate_cnt > 0:
                    zero_step_has_keystate += 1
                    if win_flag is True:
                        zero_step_win_has_keystate += 1
                zero_step_by_subj[subj] += 1
                zero_step_by_outcome[outcome] += 1
                zero_step_by_game[(game, cohort)] += 1
                if win_flag is True:
                    zero_step_win_by_game[(game, cohort)] += 1
                zero_step_plays.append(
                    {
                        "subj": subj,
                        "game": game,
                        "cohort": cohort,
                        "level": lvl,
                        "run_id": pl["run_id"],
                        "outcome": outcome,
                        "win": win_flag,
                        "n_frames": count - 1,
                        "score": pl.get("score"),
                        "nonwait_cnt": nonwait_cnt,
                        "keystate_cnt": keystate_cnt,
                    }
                )
        del rec
        gc.collect()

    print("\n=== 1. RAW HUMAN PLAYS SUMMARY ===")
    print(f"Total plays across files (incl. run_id=0 and levels>8): {total_plays_all}")
    print(f"Non-practice plays (all levels): {total_plays_nonpractice_all_lvls}, 0-step: {zero_step_all_lvls}, 0-step wins: {zero_step_win_all_lvls}")
    print(f"Non-practice plays (levels 0..8, analysis scope): {total_plays}")
    print(f"0-keypress-step episodes (levels 0..8): {len(zero_step_plays)}")
    print(f"  by outcome: {dict(zero_step_by_outcome)}")
    print(f"  0-step wins (win=True): {sum(zero_step_win_by_game.values())}")
    print("  0-step (total / wins) by game_cohort:")
    for gc_key in sorted(zero_step_by_game):
        print(f"    {gc_key[0]}_{gc_key[1]}: total={zero_step_by_game[gc_key]}, wins={zero_step_win_by_game[gc_key]}")

    # Check frame lengths & recorded actions/keydowns on 0-step plays
    win_frames = sorted(x["n_frames"] for x in zero_step_plays if x["win"] is True)
    nonwin_frames = sorted(x["n_frames"] for x in zero_step_plays if x["win"] is not True)
    print(f"  0-step wins frame count: min={win_frames[0]}, median={win_frames[len(win_frames)//2]}, max={win_frames[-1]}")
    print(f"  0-step non-wins frame count: min={nonwin_frames[0]}, median={nonwin_frames[len(nonwin_frames)//2]}, max={nonwin_frames[-1]}")
    print(f"  0-step plays with non-WAIT action_log: {zero_step_has_nonwait}/{len(zero_step_plays)} (wins: {zero_step_win_has_nonwait}/{sum(zero_step_win_by_game.values())})")
    print(f"  0-step plays with nonzero keystate:    {zero_step_has_keystate}/{len(zero_step_plays)} (wins: {zero_step_win_has_keystate}/{sum(zero_step_win_by_game.values())})")
    print(f"  0-step subjects ({len(zero_step_by_subj)}): {dict(sorted(zero_step_by_subj.items()))}")

    # 2. Compare with released retained-episode-table.csv
    rel_human = {}
    rel_all_ep_counts = 0
    rel_zero_eps = 0
    rel_one_eps = 0
    rel_one_win_eps = 0
    rel_min_step = None

    with RELEASED_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["agent_type"] != "human":
                continue
            lvl = int(r["level"])
            steps = json.loads(r["episode_steps"])
            outs = json.loads(r["episode_outcomes"])
            key = (r["instance_id"], r["game"], r["cohort"], lvl)
            rel_human[key] = (steps, outs)
            if lvl <= 8:
                for s, o in zip(steps, outs):
                    rel_all_ep_counts += 1
                    if rel_min_step is None or s < rel_min_step:
                        rel_min_step = s
                    if s == 0:
                        rel_zero_eps += 1
                    if s == 1:
                        rel_one_eps += 1
                        if o == "win":
                            rel_one_win_eps += 1

    print("\n=== 2. COMPARISON WITH RELEASED CSV (levels 0..8) ===")
    rel_rows_0_8 = {k: v for k, v in rel_human.items() if k[3] <= 8}
    print(f"Released human rows (lvl 0..8): {len(rel_rows_0_8)} (plus {len(rel_human) - len(rel_rows_0_8)} lvl > 8 rows)")
    print(f"Released human episodes (lvl 0..8): {rel_all_ep_counts} (raw={total_plays})")
    print(f"Released min episode step (lvl 0..8): {rel_min_step}")
    print(f"Released episodes with steps == 0: {rel_zero_eps}")
    print(f"Released episodes with steps == 1: {rel_one_eps} (wins: {rel_one_win_eps})")

    # Episode-by-episode comparison for matching cells
    raw_keys = set(raw_by_cell.keys())
    rel_keys = set(rel_rows_0_8.keys())
    print(f"Cell key match: raw={len(raw_keys)}, rel={len(rel_keys)}, sym_diff={len(raw_keys ^ rel_keys)}")

    ep_diffs = Counter()
    zero_step_rel_values = Counter()
    zero_step_win_rel_values = Counter()
    nonzero_step_diffs = []

    for k in sorted(raw_keys & rel_keys):
        raw_eps = raw_by_cell[k]
        rel_steps, rel_outs = rel_rows_0_8[k]
        if len(raw_eps) != len(rel_steps):
            print(f"  LEN MISMATCH at {k}: raw={len(raw_eps)} rel={len(rel_steps)}")
            continue
        for (rs, ro, _), ts, to in zip(raw_eps, rel_steps, rel_outs):
            ep_diffs[(rs, ts)] += 1 if rs != ts else 0
            if rs == 0:
                zero_step_rel_values[ts] += 1
                if ro == "win":
                    zero_step_win_rel_values[ts] += 1
            elif rs != ts:
                nonzero_step_diffs.append((k, rs, ts, ro, to))

    print(f"For raw 0-step episodes (n={len(zero_step_plays)}), released CSV step counts: {dict(zero_step_rel_values)}")
    print(f"For raw 0-step WIN episodes (n={sum(zero_step_win_by_game.values())}), released CSV step counts: {dict(zero_step_win_rel_values)}")
    print(f"Episodes with raw > 0 where released != raw: {len(nonzero_step_diffs)}")
    if nonzero_step_diffs:
        print(f"  Examples: {nonzero_step_diffs[:5]}")


if __name__ == "__main__":
    main()
