#!/usr/bin/env python3
"""Audit B & C: Complete inventory of retained-episode-table.csv vs raw traces across all
agent types, models, rationale modes, suggestion levels, data sources, instance IDs,
duplicates, and resumed-run / (level, attempt) merging defects.
"""

from __future__ import annotations

import csv
import gc
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", SPACE_ROOT / "out"))
RELEASED_CSV = DATA_DIR / "results/behavioral/retained-episode-table.csv"
REBUILT_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"
LRM_ROOT = DATA_DIR / "behavior/lrm"
OUT_DIR = Path(__file__).resolve().parent


def parse_game_cohort(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"(vgfmri[34])_(.+)|(.+)_(vgfmri[34])", name, re.I)
    if m is None:
        raise ValueError(f"Unrecognized game name: {name!r}")
    cohort, game = (m[1], m[2]) if m[1] else (m[4], m[3])
    return game.lower(), cohort.lower()


def compute_discovery(steps: list[int], outs: list[str]) -> int | None:
    c = 0
    for s, o in zip(steps, outs):
        c += s
        if o == "win":
            return c
    return None


def inspect_lrm_trace(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        replay = json.load(f)
    meta = replay["meta"]
    game, cohort = parse_game_cohort(replay["game"])
    states = replay.get("states", [])
    actions = [s for s in replay.get("steps", []) if not s["action"].startswith("_")]

    # Check (level, attempt) restarts in states and actions
    seen_lvl_att = set()
    restarted_lvl_att = set()
    prev_la = None
    prev_t = None
    episodes_by_level = defaultdict(list)
    cur_lvl = None
    cur_steps = 0
    cur_won = False
    cur_lose = False

    # Also simulate buggy merging by (level, attempt)
    buggy_by_la = defaultdict(lambda: [0, False, False])  # (lvl, att) -> [steps, won, lose]

    for act in actions:
        lvl = int(act["level"])
        att = int(act["attempt"])
        st = states[act["state_index"]]
        t = st["time"]
        la = (lvl, att)
        if prev_la is not None and (la != prev_la or t < prev_t):
            if cur_lvl is not None and 0 <= cur_lvl <= 8:
                out = "win" if cur_won else ("loss" if cur_lose else "incomplete")
                episodes_by_level[cur_lvl].append((cur_steps, out))
            if la in seen_lvl_att:
                restarted_lvl_att.add(la)
            cur_lvl = lvl
            cur_steps = 0
            cur_won = False
            cur_lose = False
        elif prev_la is None:
            cur_lvl = lvl
        seen_lvl_att.add(la)
        cur_steps += 1
        if act.get("won") is True:
            cur_won = True
        if act.get("lose") is True:
            cur_lose = True
        prev_la = la
        prev_t = t

        if 0 <= lvl <= 8:
            buggy_by_la[la][0] += 1
            if act.get("won") is True:
                buggy_by_la[la][1] = True
            if act.get("lose") is True:
                buggy_by_la[la][2] = True

    if cur_lvl is not None and 0 <= cur_lvl <= 8:
        out = "win" if cur_won else ("loss" if cur_lose else "incomplete")
        episodes_by_level[cur_lvl].append((cur_steps, out))

    out_dict = {
        "path": str(path),
        "model": meta["model"],
        "rationale_mode": meta["rationale_mode"],
        "suggestion_level": meta["suggestion_level"],
        "seed": str(meta["seed"]),
        "game": game,
        "cohort": cohort,
        "started_at": replay.get("started_at"),
        "start_level": replay.get("start_level"),
        "resumed_at_level": meta.get("resumed_at_level"),
        "resumed_from_steps": meta.get("resumed_from_steps"),
        "wandb_run_url": meta.get("wandb_run_url"),
        "n_actions": len(actions),
        "restarted_lvl_att": sorted(restarted_lvl_att),
        "levels": {
            lvl: {
                "steps": [x[0] for x in eps],
                "outcomes": [x[1] for x in eps],
                "disc": compute_discovery([x[0] for x in eps], [x[1] for x in eps]),
            }
            for lvl, eps in sorted(episodes_by_level.items())
        },
        "buggy_la_levels": {},
    }
    for (lvl, att), (st, w, l) in sorted(buggy_by_la.items()):
        out_dict["buggy_la_levels"].setdefault(lvl, ([], []))
        out_dict["buggy_la_levels"][lvl][0].append(st)
        out_dict["buggy_la_levels"][lvl][1].append("win" if w else ("loss" if l else "incomplete"))

    del replay
    gc.collect()
    return out_dict


def main() -> None:
    rel_rows = list(csv.DictReader(RELEASED_CSV.open("r", encoding="utf-8")))
    reb_rows = list(csv.DictReader(REBUILT_CSV.open("r", encoding="utf-8")))

    print(f"Loaded released={len(rel_rows)} rows, rebuilt={len(reb_rows)} rows")

    # 1. Complete summary of released CSV by agent_type, model, rationale_mode, suggestion_level, data_source
    rel_groups = defaultdict(list)
    for r in rel_rows:
        rel_groups[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"])].append(r)

    reb_groups = defaultdict(list)
    for r in reb_rows:
        reb_groups[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"])].append(r)

    inv_rows = []
    for key in sorted(set(rel_groups) | set(reb_groups)):
        rr = rel_groups.get(key, [])
        br = reb_groups.get(key, [])
        rel_inst = len({(r["instance_id"], r["game"], r["cohort"]) for r in rr})
        reb_inst = len({(r["instance_id"], r["game"], r["cohort"]) for r in br})
        rel_gc = len({(r["game"], r["cohort"]) for r in rr})
        reb_gc = len({(r["game"], r["cohort"]) for r in br})
        rel_sources = sorted({r["data_source"].split("/")[0] if r["data_source"].startswith("wandb:") else r["data_source"].rstrip("/") for r in rr})
        if key[0] == "ddqn":
            rel_sources = sorted({r["data_source"] for r in rr})
        elif key[0] == "llm":
            rel_sources = sorted({r["data_source"] for r in rr})
        inv_rows.append({
            "agent_type": key[0],
            "model": key[1],
            "rationale_mode": key[2],
            "suggestion_level": key[3],
            "rel_rows": len(rr),
            "reb_rows": len(br),
            "rel_instances": rel_inst,
            "reb_instances": reb_inst,
            "rel_game_cohorts": rel_gc,
            "reb_game_cohorts": reb_gc,
            "rel_min_lvl": min((int(r["level"]) for r in rr), default=""),
            "rel_max_lvl": max((int(r["level"]) for r in rr), default=""),
            "reb_min_lvl": min((int(r["level"]) for r in br), default=""),
            "reb_max_lvl": max((int(r["level"]) for r in br), default=""),
            "rel_data_sources": "; ".join(rel_sources[:5]) + ("..." if len(rel_sources) > 5 else ""),
        })

    inv_path = OUT_DIR / "csv_condition_inventory.csv"
    with inv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys()))
        w.writeheader()
        w.writerows(inv_rows)
    print(f"Wrote {inv_path}")

    # 2. Check duplicates in released CSV across ALL agent types
    print("\n=== DUPLICATE INSTANCE CHECK IN RELEASED CSV ===")
    by_unit_lvl = defaultdict(list)
    for r in rel_rows:
        u_key = (r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["game"], r["cohort"], int(r["level"]))
        by_unit_lvl[u_key].append(r)

    # For human/ddqn/empa1 multiple instances are expected (subjects, sweep runs, trials).
    # For llm and ez, check >1 instance per (game, cohort, level)
    for u_key, rows in sorted(by_unit_lvl.items()):
        if u_key[0] in ("llm", "ez") and len(rows) > 1:
            print(f"  DUP {u_key}: {[(r['instance_id'], r['data_source']) for r in rows]}")

    # Also check exact duplicate (instance_id, game, cohort, level) across ALL agent types
    by_exact = defaultdict(list)
    for r in rel_rows:
        by_exact[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"], int(r["level"]))].append(r)
    exact_dups = {k: v for k, v in by_exact.items() if len(v) > 1}
    print(f"Exact duplicate (agent, model, rm, sl, instance_id, game, cohort, level) keys in released CSV: {len(exact_dups)}")

    # 3. Inspect all 193 LRM raw traces
    trace_files = sorted(LRM_ROOT.rglob("*.generative.replay.json.gz"))
    print(f"\n=== STREAMING ALL {len(trace_files)} LRM TRACE FILES ===")
    traces = {}
    resumed_list = []
    restarted_list = []
    for p in trace_files:
        info = inspect_lrm_trace(p)
        ckey = (info["model"], info["rationale_mode"], info["suggestion_level"], info["game"], info["cohort"])
        if ckey in traces:
            print(f"  [DUP TRACE FILE] {ckey}: {p}")
        traces[ckey] = info
        if info["resumed_at_level"] is not None or info["resumed_from_steps"] is not None:
            resumed_list.append(info)
        if info["restarted_lvl_att"]:
            restarted_list.append(info)

    print(f"Resumed LRM trace files: {len(resumed_list)} / {len(trace_files)}")
    for info in resumed_list:
        print(f"  RESUMED: {info['model']} {info['rationale_mode']}/{info['suggestion_level']} {info['game']}_{info['cohort']} resumed_at={info['resumed_at_level']} from_steps={info['resumed_from_steps']} restarted_la={info['restarted_lvl_att']}")
    print(f"LRM trace files with restarted (level, attempt): {len(restarted_list)}")
    for info in restarted_list:
        if info not in resumed_list:
            print(f"  RESTARTED (not marked resumed): {info['model']} {info['rationale_mode']}/{info['suggestion_level']} {info['game']}_{info['cohort']} restarted_la={info['restarted_lvl_att']}")

    # 4. Compare ALL LRM rows in released CSV against traces (including minimal, prompted-rationale, action-only, copied-reasoning)
    print("\n=== COMPARING ALL RELEASED LRM ROWS AGAINST RAW TRACES ===")
    rel_lrm_by_run = defaultdict(dict)
    for r in rel_rows:
        if r["agent_type"] == "llm":
            ckey = (r["model"], r["rationale_mode"], r["suggestion_level"], r["game"], r["cohort"])
            rel_lrm_by_run[ckey].setdefault(r["instance_id"], {})[int(r["level"])] = r

    comp_rows = []
    for ckey in sorted(set(rel_lrm_by_run) | set(traces)):
        tr = traces.get(ckey)
        rel_insts = rel_lrm_by_run.get(ckey, {})
        if tr is None:
            for iid, lvls in rel_insts.items():
                comp_rows.append({
                    "model": ckey[0], "rationale_mode": ckey[1], "suggestion_level": ckey[2],
                    "game": ckey[3], "cohort": ckey[4], "instance_id": iid,
                    "status": "only_in_released", "n_rel_lvls": len(lvls), "n_tr_lvls": 0,
                    "n_exact": 0, "n_step_mismatch": 0, "n_outcome_mismatch": 0,
                    "data_source": next(iter(lvls.values()))["data_source"],
                })
            continue
        if not rel_insts:
            comp_rows.append({
                "model": ckey[0], "rationale_mode": ckey[1], "suggestion_level": ckey[2],
                "game": ckey[3], "cohort": ckey[4], "instance_id": "",
                "status": "only_in_traces", "n_rel_lvls": 0, "n_tr_lvls": len(tr["levels"]),
                "n_exact": 0, "n_step_mismatch": 0, "n_outcome_mismatch": 0,
                "data_source": "",
            })
            continue
        for iid, lvls in sorted(rel_insts.items()):
            all_lvls = sorted(set(lvls) | set(tr["levels"]))
            n_exact = 0
            n_step_mis = 0
            n_out_mis = 0
            for lvl in all_lvls:
                r = lvls.get(lvl)
                t = tr["levels"].get(lvl)
                if r and t:
                    rs = json.loads(r["episode_steps"])
                    ro = json.loads(r["episode_outcomes"])
                    if rs == t["steps"] and ro == t["outcomes"]:
                        n_exact += 1
                    else:
                        if rs != t["steps"]:
                            n_step_mis += 1
                        if ro != t["outcomes"]:
                            n_out_mis += 1
                else:
                    n_step_mis += 1
            comp_rows.append({
                "model": ckey[0], "rationale_mode": ckey[1], "suggestion_level": ckey[2],
                "game": ckey[3], "cohort": ckey[4], "instance_id": iid,
                "status": "exact" if (n_step_mis == 0 and n_out_mis == 0) else "mismatch",
                "n_rel_lvls": len(lvls), "n_tr_lvls": len(tr["levels"]),
                "n_exact": n_exact, "n_step_mismatch": n_step_mis, "n_outcome_mismatch": n_out_mis,
                "data_source": next(iter(lvls.values()))["data_source"],
            })

    comp_path = OUT_DIR / "lrm_all_conditions_compare.csv"
    with comp_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)
    print(f"Wrote {comp_path} ({len(comp_rows)} run entries)")

    status_counts = Counter((r["rationale_mode"], r["suggestion_level"], r["model"], r["status"]) for r in comp_rows)
    for k, v in sorted(status_counts.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
