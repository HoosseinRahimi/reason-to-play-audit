#!/usr/bin/env python3
"""Audit A & E (Success rates, Table S0a, Action-only C.4, Fig S4/S5/S16):
Reconstruct every solve rate and Table S0a cell under all candidate definitions:
- Dataset: released (retained-episode-table.csv), released_dedup (dropping V4-Flash dup 93n9qn3u),
  rebuilt (episodes_rebuilt.csv), rebuilt_warmup (episodes_rebuilt_ez_warmup.csv)
- Level filter: all levels in CSV vs 0 <= level <= 8
- Censoring: uncensored (>=1 win in level) vs blocked-censored (observed==1, 2 consecutive wins)
- Denominator: available (instances * 9) vs reached (present rows)
- Aggregation: micro (pooled) vs macro across 7 games vs macro across 12 game-cohorts
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", SPACE_ROOT / "out"))
RELEASED_CSV = DATA_DIR / "results/behavioral/retained-episode-table.csv"
REBUILT_WARMUP_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"
REBUILT_CSV = REBUILT_DIR / "episodes_rebuilt.csv"
OUT_DIR = Path(__file__).resolve().parent

GAMES_7 = ["bait", "chase", "helper", "lemmings", "zelda", "plaqueattack", "avoidgeorge"]
LLM_MODELS = [
    "qwen/qwen3.5-9b",
    "qwen/qwen3.5-27b",
    "qwen/qwen3.5-35b-a3b",
    "qwen/qwen3.5-122b-a10b",
    "qwen/qwen3.5-397b-a17b",
    "deepseek/deepseek-v3.2",
    "deepseek/deepseek-v4-flash",
    "deepseek/deepseek-v4-pro",
]

# Transcribed Table S0a (p. 31) solve_rate% / med_disc (q1-q3)
PAPER_S0A = {
    "Human": {
        "bait": (78, 75, 50, 112), "chase": (54, 124, 80, 188), "helper": (79, 71, 32, 106),
        "lemmings": (78, 46, 26, 80), "zelda": (93, 62, 44, 86), "plaqueattack": (86, 47, 25, 78),
        "avoidgeorge": (63, 86, 68, 110), "AVG": (76, 73, None, None),
    },
    "EMPA 2.0": {
        "bait": (6, 127, None, None), "chase": (77, 455, 142, 586), "helper": (72, 360, 221, 947),
        "lemmings": (22, 298, 275, 310), "zelda": (13, 197, 197, 284), "plaqueattack": (100, 351, 210, 384),
        "avoidgeorge": (89, 400, 400, 406), "AVG": (54, 312, None, None),
    },
    "EfficientZero": {
        "bait": (50, 108, 16, 1608), "chase": (100, 145, 65, 221), "helper": (75, 66, 32, 232),
        "lemmings": (50, 31, 25, 397), "zelda": (82, 386, 71, 24648), "plaqueattack": (100, 68, 38, 114),
        "avoidgeorge": (100, 408, 100, 722), "AVG": (80, 173, None, None),
    },
    "DDQN": {
        "bait": (44, 1474, 1473, 5596), "chase": (35, 1580, 1477, 8748), "helper": (48, 261, 237, 5835),
        "lemmings": (54, 215, 127, 2904), "zelda": (38, 23940, 11403, 38240), "plaqueattack": None,
        "avoidgeorge": (63, 471, 398, 2188), "AVG": (47, 4657, None, None),
    },
    "qwen/qwen3.5-9b": {
        "bait": (80, 42, 34, 49), "chase": (67, 46, 29, 90), "helper": (50, 51, None, None),
        "lemmings": (50, 67, 64, 70), "zelda": (0, None, None, None), "plaqueattack": (0, None, None, None),
        "avoidgeorge": (100, 100, None, None), "AVG": (50, 61, None, None),
    },
    "qwen/qwen3.5-27b": {
        "bait": (93, 56, 36, 119), "chase": (60, 35, 29, 50), "helper": (92, 60, 55, 117),
        "lemmings": (67, 78, 70, 94), "zelda": (89, 54, 40, 81), "plaqueattack": (67, 84, 84, 84),
        "avoidgeorge": (67, 100, 100, 100), "AVG": (76, 67, None, None),
    },
    "qwen/qwen3.5-35b-a3b": {
        "bait": (82, 55, 38, 68), "chase": (78, 68, 39, 86), "helper": (80, 72, 66, 80),
        "lemmings": (83, 79, 72, 84), "zelda": (86, 39, 36, 48), "plaqueattack": (67, 104, 96, 112),
        "avoidgeorge": (50, 100, None, None), "AVG": (75, 74, None, None),
    },
    "qwen/qwen3.5-122b-a10b": {
        "bait": (75, 34, 28, 46), "chase": (83, 62, 19, 73), "helper": (71, 51, 51, 78),
        "lemmings": (71, 79, 72, 84), "zelda": (92, 51, 31, 62), "plaqueattack": (80, 108, 92, 194),
        "avoidgeorge": (50, 100, None, None), "AVG": (75, 69, None, None),
    },
    "qwen/qwen3.5-397b-a17b": {
        "bait": (94, 70, 36, 98), "chase": (90, 82, 37, 116), "helper": (91, 62, 54, 73),
        "lemmings": (78, 84, 76, 120), "zelda": (93, 52, 48, 68), "plaqueattack": (67, 100, 94, 106),
        "avoidgeorge": (50, 100, None, None), "AVG": (80, 78, None, None),
    },
    "deepseek/deepseek-v3.2": {
        "bait": (94, 44, 31, 58), "chase": (89, 68, 29, 153), "helper": (93, 63, 54, 108),
        "lemmings": (91, 90, 80, 226), "zelda": (100, 49, 38, 54), "plaqueattack": (75, 79, 75, 94),
        "avoidgeorge": (67, 102, 101, 102), "AVG": (87, 71, None, None),
    },
    "deepseek/deepseek-v4-flash": {
        "bait": (94, 76, 61, 106), "chase": (80, 86, 46, 124), "helper": (91, 120, 99, 149),
        "lemmings": (82, 168, 158, 185), "zelda": (91, 54, 49, 68), "plaqueattack": (83, 142, 121, 170),
        "avoidgeorge": (50, 200, None, None), "AVG": (82, 121, None, None),
    },
    "deepseek/deepseek-v4-pro": {
        "bait": (94, 48, 33, 59), "chase": (100, 40, 30, 124), "helper": (91, 52, 46, 54),
        "lemmings": (67, 70, 66, 75), "zelda": (80, 54, 46, 55), "plaqueattack": (100, 85, None, None),
        "avoidgeorge": (67, 108, 104, 111), "AVG": (85, 65, None, None),
    },
}


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["agent_type"] == "empa2":
                continue
            r["level"] = int(r["level"])
            r["steps"] = json.loads(r["episode_steps"])
            r["outs"] = json.loads(r["episode_outcomes"])
            rows.append(r)
    return rows


def compute_disc(steps: list[int], outs: list[str]) -> int | None:
    c = 0
    for s, o in zip(steps, outs):
        c += s
        if o == "win":
            return c
    return None


def has_consec_wins(outs: list[str], req: int = 2) -> bool:
    st = 0
    for o in outs:
        if o == "win":
            st += 1
            if st >= req:
                return True
        else:
            st = 0
    return False


def agent_label(r: dict) -> str:
    if r["agent_type"] == "llm":
        return f"{r['model']}|{r['rationale_mode']}|{r['suggestion_level']}"
    return r["model"]


def compute_table(rows: list[dict], level_max: int | None, censor: bool, include_ez_warmup: bool = False):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"])].append(r)

    records = []
    for key, inst_rows in grouped.items():
        agent_type, model, rm, sl, iid, game, cohort = key
        warmup = 0
        if include_ez_warmup and agent_type == "ez":
            warmup = sum(sum(r["steps"]) for r in inst_rows if r["level"] > 8)

        filtered = [r for r in inst_rows if (level_max is None or r["level"] <= level_max)]
        by_lvl = {r["level"]: r for r in filtered}

        if censor:
            first_fail = None
            first_game_lvl = True
            for lvl in range(9):
                if first_fail is not None and lvl > first_fail:
                    records.append({
                        "agent_type": agent_type, "model": model, "rm": rm, "sl": sl,
                        "iid": iid, "game": game, "cohort": cohort, "level": lvl,
                        "reached": (lvl in by_lvl), "solved": False, "disc": None,
                    })
                    continue
                r = by_lvl.get(lvl)
                if r is None:
                    first_fail = lvl
                    records.append({
                        "agent_type": agent_type, "model": model, "rm": rm, "sl": sl,
                        "iid": iid, "game": game, "cohort": cohort, "level": lvl,
                        "reached": False, "solved": False, "disc": None,
                    })
                    continue
                d = compute_disc(r["steps"], r["outs"])
                if d is not None and first_game_lvl and include_ez_warmup and agent_type == "ez":
                    d += warmup
                first_game_lvl = False
                records.append({
                    "agent_type": agent_type, "model": model, "rm": rm, "sl": sl,
                    "iid": iid, "game": game, "cohort": cohort, "level": lvl,
                    "reached": True, "solved": (d is not None), "disc": d,
                })
                if not has_consec_wins(r["outs"], 2):
                    first_fail = lvl
        else:
            # Uncensored: track both reached rows (including >8 if level_max is None) and 0..8 available slots
            for r in filtered:
                d = compute_disc(r["steps"], r["outs"])
                records.append({
                    "agent_type": agent_type, "model": model, "rm": rm, "sl": sl,
                    "iid": iid, "game": game, "cohort": cohort, "level": r["level"],
                    "reached": True, "solved": (d is not None), "disc": d,
                })
            # Also add unreached 0..8 slots for available denominator
            for lvl in range(9):
                if lvl not in by_lvl:
                    records.append({
                        "agent_type": agent_type, "model": model, "rm": rm, "sl": sl,
                        "iid": iid, "game": game, "cohort": cohort, "level": lvl,
                        "reached": False, "solved": False, "disc": None,
                    })
    return records


def main() -> None:
    rel = load_rows(RELEASED_CSV)
    rel_dedup = [r for r in rel if not (r["model"] == "deepseek/deepseek-v4-flash" and r["instance_id"] == "93n9qn3u")]
    reb = load_rows(REBUILT_CSV)
    reb_warm = load_rows(REBUILT_WARMUP_CSV)

    # 1. Verify exact reproduction of Table S0a from released CSV (all levels, uncensored, reached)
    recs_s0a = compute_table(rel, level_max=None, censor=False)
    print("=== 1. VERIFYING TABLE S0a (released CSV, all levels, uncensored, reached denominator) ===")
    mismatches = 0
    for paper_name in ["Human", "EMPA", "EfficientZero", "DDQN"] + LLM_MODELS:
        p_key = "EMPA 2.0" if paper_name == "EMPA" else paper_name
        p_dict = PAPER_S0A[p_key]
        sub = [
            x for x in recs_s0a
            if x["reached"] and (
                (x["agent_type"] == "llm" and x["model"] == paper_name and x["rm"] == "copied-reasoning" and x["sl"] == "elaborate")
                or (x["agent_type"] != "llm" and x["model"] == paper_name)
            )
        ]
        rates, meds = [], []
        for g in GAMES_7:
            gsub = [x for x in sub if x["game"] == g]
            wins = [x["disc"] for x in gsub if x["solved"]]
            rate = 100.0 * len(wins) / len(gsub) if gsub else None
            med = float(np.median(wins)) if wins else None
            q1 = float(np.percentile(wins, 25)) if wins else None
            q3 = float(np.percentile(wins, 75)) if wins else None
            if rate is not None:
                rates.append(rate)
            if med is not None:
                meds.append(med)
            p_cell = p_dict[g]
            if p_cell is not None and rate is not None:
                match_r = round(rate) == p_cell[0]
                match_m = (med is None and p_cell[1] is None) or (med is not None and p_cell[1] is not None and round(med) == p_cell[1])
                if not (match_r and match_m) and paper_name != "EMPA":
                    mismatches += 1
                    print(f"  [DIFF] {paper_name} {g}: calc=({round(rate)}%, {round(med) if med else None}, {round(q1) if q1 else None}-{round(q3) if q3 else None}) vs paper={p_cell}")
        avg_r = float(np.mean(rates))
        avg_m = float(np.mean(meds))
        p_avg = p_dict["AVG"]
        print(f"  {p_key:26s}: calc_AVG=({avg_r:5.2f}% -> {round(avg_r)}%, {avg_m:7.2f} -> {round(avg_m)}) | paper_AVG={p_avg[:2]}")
    print(f"Non-EMPA cell mismatches in Table S0a vs released CSV (all levels, uncensored, reached): {mismatches}")

    # 2. Build comprehensive rate comparison table across all definitions (rebuilt_warm vs released)
    summary_rows = []
    configs = [
        ("released_all_uncens", rel, None, False),
        ("released_08_uncens", rel, 8, False),
        ("released_08_cens", rel, 8, True),
        ("released_dedup_08_uncens", rel_dedup, 8, False),
        ("rebuilt_08_uncens", reb_warm, 8, False),
        ("rebuilt_08_cens", reb_warm, 8, True),
    ]

    agent_specs = [
        ("Human", lambda x: x["model"] == "Human"),
        ("DDQN", lambda x: x["model"] == "DDQN"),
        ("EfficientZero", lambda x: x["model"] == "EfficientZero"),
        ("EMPA", lambda x: x["model"] == "EMPA"),
    ] + [
        (f"{m} (CR-elab)", lambda x, mod=m: x["model"] == mod and x["rm"] == "copied-reasoning" and x["sl"] == "elaborate")
        for m in LLM_MODELS
    ] + [
        (f"{m} (AO-elab)", lambda x, mod=m: x["model"] == mod and x["rm"] == "action-only" and x["sl"] == "elaborate")
        for m in LLM_MODELS
    ]

    for cfg_name, src, lmax, cens in configs:
        recs = compute_table(src, level_max=lmax, censor=cens)
        for aname, pred in agent_specs:
            sub = [x for x in recs if pred(x)]
            if not sub:
                continue
            # Nominal available slots = instances * 9 (for <=8)
            # Note: for EZ with lmax=8, avoidGeorge_vgfmri4 has no <=8 rows so grouped excluded it unless we count 12 instances!
            sub_08 = [x for x in sub if x["level"] <= 8]
            n_inst = len({(x["iid"], x["game"], x["cohort"]) for x in sub_08})
            n_avail = len(sub_08)  # 9 * n_inst
            n_reached = sum(1 for x in sub if x["reached"])
            n_solved_all = sum(1 for x in sub if x["solved"])
            n_solved_08 = sum(1 for x in sub_08 if x["solved"])

            # Macro-average across 7 games (using reached denominator, as in Table S0a)
            game_rates_reached = []
            game_rates_avail = []
            for g in GAMES_7:
                gr = [x for x in sub if x["game"] == g and x["reached"]]
                ga = [x for x in sub_08 if x["game"] == g]
                if gr:
                    game_rates_reached.append(sum(1 for x in gr if x["solved"]) / len(gr))
                if ga:
                    game_rates_avail.append(sum(1 for x in ga if x["solved"]) / len(ga))

            # Macro-average across 12 game-cohorts (available)
            gc_rates_avail = []
            for (g, c) in sorted({(x["game"], x["cohort"]) for x in sub_08}):
                gca = [x for x in sub_08 if x["game"] == g and x["cohort"] == c]
                gc_rates_avail.append(sum(1 for x in gca if x["solved"]) / len(gca))

            summary_rows.append({
                "config": cfg_name,
                "agent": aname,
                "n_instances_08": n_inst,
                "n_avail_08": n_avail,
                "n_reached": n_reached,
                "solved_all": n_solved_all,
                "solved_08": n_solved_08,
                "micro_avail_pct": round(100.0 * n_solved_08 / n_avail, 2) if n_avail else None,
                "micro_reached_pct": round(100.0 * n_solved_all / n_reached, 2) if n_reached else None,
                "macro7_reached_pct": round(100.0 * float(np.mean(game_rates_reached)), 2) if game_rates_reached else None,
                "macro7_avail_pct": round(100.0 * float(np.mean(game_rates_avail)), 2) if game_rates_avail else None,
                "macro_gc_avail_pct": round(100.0 * float(np.mean(gc_rates_avail)), 2) if gc_rates_avail else None,
            })

    out_csv = OUT_DIR / "solve_rates_all_definitions.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nWrote {out_csv} ({len(summary_rows)} rows)")

    # Print key comparisons for main text vs S0a vs Action-Only
    print("\n=== 2. HEADLINE LRM & BASELINE SOLVE RATES (Rebuilt vs Released) ===")
    for r in summary_rows:
        if r["config"] in ("released_all_uncens", "rebuilt_08_uncens", "rebuilt_08_cens") and "(AO-elab)" not in r["agent"]:
            print(f"  {r['config']:22s} | {r['agent']:35s} | avail={r['solved_08']:4d}/{r['n_avail_08']:4d} ({r['micro_avail_pct']:5.1f}%) | reached={r['solved_all']:4d}/{r['n_reached']:4d} ({r['micro_reached_pct']:5.1f}%) | macro7_reach={r['macro7_reached_pct']:5.1f}%")

    print("\n=== 3. ACTION-ONLY SOLVE RATES (C.4 p.29 & Fig S16) ===")
    for r in summary_rows:
        if "(AO-elab)" in r["agent"] and r["config"] in ("rebuilt_08_uncens", "rebuilt_08_cens"):
            print(f"  {r['config']:22s} | {r['agent']:35s} | avail={r['solved_08']:4d}/{r['n_avail_08']:4d} ({r['micro_avail_pct']:5.1f}%) | reached={r['solved_all']:4d}/{r['n_reached']:4d} ({r['micro_reached_pct']:5.1f}%)")

    # 4. Recompute corrected Table S0a from REBUILT traces (levels 0-8, uncensored AND censored)
    s0a_corr_rows = []
    recs_reb = compute_table(reb_warm, level_max=8, censor=False)
    for aname, pred in agent_specs:
        if "(AO-elab)" in aname:
            continue
        sub = [x for x in recs_reb if pred(x)]
        row_out = {"agent": aname}
        r_reach_list, r_avail_list, med_list = [], [], []
        for g in GAMES_7:
            g_reach = [x for x in sub if x["game"] == g and x["reached"]]
            g_avail = [x for x in sub if x["game"] == g and x["level"] <= 8]
            wins = [x["disc"] for x in g_reach if x["solved"]]
            rr = 100.0 * len(wins) / len(g_reach) if g_reach else None
            ra = 100.0 * len(wins) / len(g_avail) if g_avail else None
            med = float(np.median(wins)) if wins else None
            q1 = float(np.percentile(wins, 25)) if wins else None
            q3 = float(np.percentile(wins, 75)) if wins else None
            if rr is not None:
                r_reach_list.append(rr)
            if ra is not None:
                r_avail_list.append(ra)
            if med is not None:
                med_list.append(med)
            row_out[f"{g}_reach"] = f"{len(wins)}/{len(g_reach)} ({round(rr)}%)" if g_reach else "-"
            row_out[f"{g}_avail"] = f"{len(wins)}/{len(g_avail)} ({round(ra)}%)" if g_avail else "-"
            row_out[f"{g}_med_iqr"] = f"{round(med)} ({round(q1)}-{round(q3)})" if med is not None else "-"
        row_out["AVG_reach_pct"] = round(float(np.mean(r_reach_list)), 1)
        row_out["AVG_avail_pct"] = round(float(np.mean(r_avail_list)), 1)
        row_out["AVG_med"] = round(float(np.mean(med_list)), 1)
        s0a_corr_rows.append(row_out)

    s0a_corr_path = OUT_DIR / "table_s0a_rebuilt_08_uncensored.csv"
    with s0a_corr_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s0a_corr_rows[0].keys()))
        w.writeheader()
        w.writerows(s0a_corr_rows)
    print(f"\nWrote {s0a_corr_path}")


if __name__ == "__main__":
    main()
